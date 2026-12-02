from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


COMPLIANT_CLASSES = {"helmet", "vest", "gloves", "boots", "goggles"}
VIOLATION_CLASSES = {"no_helmet", "no_vest", "no_gloves", "no_boots", "no_goggle"}
WORKER_CLASS = "Person"


def compute_ioa(inner_box, outer_box):
    """Intersection-over-Area: fraction of inner_box (PPE) inside outer_box (Person)."""
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    inner_area = max(0.0, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    if inner_area <= 0:
        return 0.0
    return inter_area / inner_area


def compute_iou(box_a, box_b):
    """Standard Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class SafeSiteDetector:
    def __init__(self, model_path="models/best.pt", confidence=0.40, iou=0.45):
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou = iou

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {self.model_path}. "
                "Please add your trained YOLO weights."
            )

        self.model = YOLO(str(self.model_path))
        self.class_names = self.model.names

    def _categorize(self, class_name):
        if class_name in COMPLIANT_CLASSES:
            return "Compliant PPE"
        if class_name in VIOLATION_CLASSES:
            return "Violation"
        if class_name == WORKER_CLASS:
            return "Worker"
        return "Auxiliary"

    def _compute_metrics(self, detections):
        n_comp = sum(1 for d in detections if d["category"] == "Compliant PPE")
        n_viol = sum(1 for d in detections if d["category"] == "Violation")
        n_person = sum(1 for d in detections if d["category"] == "Worker")

        total_ppe = n_comp + n_viol
        compliance_ratio = round((n_comp / total_ppe) * 100.0, 2) if total_ppe > 0 else None
        violation_density = round(n_viol / max(n_person, 1), 2)

        return {
            "workers": n_person,
            "compliant_count": n_comp,
            "violation_count": n_viol,
            "compliance_ratio": compliance_ratio,
            "violation_density": violation_density,
        }

    def _associate_ppe_to_workers(self, detections, ioa_thresh=0.50):
        """Bind each PPE/violation box to the enclosing Person detection (or track_id)."""
        workers = [d for d in detections if d["class"] == WORKER_CLASS]
        for det in detections:
            det["worker_id"] = det.get("track_id") if det["class"] == WORKER_CLASS else None
            if det["class"] == WORKER_CLASS or det["category"] == "Auxiliary":
                continue

            best_ioa = 0.0
            matched_worker = None
            for idx, w in enumerate(workers):
                score = compute_ioa(det["box"], w["box"])
                if score >= ioa_thresh and score > best_ioa:
                    best_ioa = score
                    matched_worker = w.get("track_id") if w.get("track_id") is not None else (idx + 1)
            det["worker_id"] = matched_worker

    def _run_ocular_zoom_pass(self, frame_bgr, base_detections, conf, iou):
        """Crop upper 38% of each Person box to recover tiny goggles / no_goggle targets."""
        h_img, w_img = frame_bgr.shape[:2]
        ocular_classes = {"goggles", "no_goggle", "helmet", "no_helmet"}
        extra_detections = []

        for det in base_detections:
            if det["class"] != WORKER_CLASS:
                continue

            x1, y1, x2, y2 = det["box"]
            box_h = y2 - y1
            if box_h < 40:
                continue

            crop_x1 = max(0, int(x1))
            crop_y1 = max(0, int(y1))
            crop_x2 = min(w_img, int(x2))
            crop_y2 = min(h_img, int(y1 + 0.38 * box_h))

            if (crop_x2 - crop_x1) < 20 or (crop_y2 - crop_y1) < 20:
                continue

            head_crop = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
            sub_results = self.model.predict(
                source=head_crop,
                conf=max(0.25, conf - 0.10),
                iou=iou,
                imgsz=320,
                verbose=False,
            )

            for box in sub_results[0].boxes:
                cls_name = self.class_names[int(box.cls[0])]
                if cls_name not in ocular_classes:
                    continue

                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                mapped_box = [
                    round(bx1 + crop_x1, 2),
                    round(by1 + crop_y1, 2),
                    round(bx2 + crop_x1, 2),
                    round(by2 + crop_y1, 2),
                ]

                # Skip if already detected by full-frame pass
                is_duplicate = any(
                    d["class"] == cls_name and compute_iou(d["box"], mapped_box) > 0.45
                    for d in base_detections + extra_detections
                )
                if not is_duplicate:
                    extra_detections.append({
                        "class": cls_name,
                        "category": self._categorize(cls_name),
                        "confidence": round(float(box.conf[0]), 3),
                        "box": mapped_box,
                        "track_id": None,
                        "source": "ocular_zoom",
                    })

        return extra_detections

    def _draw_annotations(self, frame_bgr, detections):
        """Draw resolution-adaptive, high-contrast bounding boxes and filled label pills."""
        annotated = frame_bgr.copy()
        h, w = annotated.shape[:2]

        box_thickness = max(3, int(round(max(h, w) / 320)))
        font_scale = max(0.65, max(h, w) / 1400.0)
        text_thickness = max(2, int(round(font_scale * 2.2)))
        pad_x = max(6, int(round(font_scale * 8)))
        pad_y = max(5, int(round(font_scale * 7)))

        color_map = {
            "Worker": (235, 99, 37),         # Bright Electric Blue (BGR)
            "Compliant PPE": (74, 163, 22),  # Vivid Emerald Green (BGR)
            "Violation": (38, 38, 220),      # Vivid Crimson Red (BGR)
            "Equipment": (6, 119, 217),      # Warm Amber (BGR)
            "Auxiliary": (6, 119, 217),      # Warm Amber (BGR) for forklift
        }

        person_counter = 0
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if det["class"] == "forklift":
                color = color_map["Equipment"]
            else:
                color = color_map.get(det["category"], (200, 200, 200))

            if det["class"] == WORKER_CLASS:
                person_counter += 1
                w_num = (
                    det.get("track_id")
                    if det.get("track_id") is not None
                    else (det.get("worker_id") if det.get("worker_id") is not None else person_counter)
                )
                label = f"Worker #{w_num} ({det['confidence']:.2f})"
            elif det.get("worker_id") is not None:
                label = f"{det['class']} [W#{det['worker_id']}] {det['confidence']:.2f}"
            else:
                label = f"{det['class']} {det['confidence']:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
            )
            pill_h = th + baseline + (2 * pad_y)
            pill_w = tw + (2 * pad_x)

            # Place pill above box; fall back to inside top-left if near y=0
            if y1 - pill_h >= 0:
                pill_y1 = y1 - pill_h
                pill_y2 = y1
            else:
                pill_y1 = y1
                pill_y2 = min(h, y1 + pill_h)

            pill_x1 = max(0, min(x1, max(0, w - pill_w)))
            pill_x2 = min(w, pill_x1 + pill_w)

            cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
            cv2.putText(
                annotated,
                label,
                (pill_x1 + pad_x, pill_y1 + pad_y + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

        return annotated

    def detect_image(
        self,
        image_input=None,
        image_path=None,
        output_path=None,
        conf=None,
        iou=None,
        enable_ocular_zoom=True,
        ocular_zoom=None,
    ):
        """Accepts file path (str/Path) or BGR numpy array; returns (annotated_image, detections)."""
        source = image_input if image_input is not None else image_path
        if source is None:
            raise ValueError("Either image_input or image_path must be provided.")

        zoom = ocular_zoom if ocular_zoom is not None else enable_ocular_zoom
        active_conf = self.confidence if conf is None else conf
        active_iou = self.iou if iou is None else iou

        if isinstance(source, np.ndarray):
            frame_bgr = source.copy()
        elif isinstance(source, (str, Path)):
            frame_bgr = cv2.imread(str(source))
            if frame_bgr is None:
                raise ValueError(f"Could not read image: {source}")
        else:
            raise TypeError(f"Unsupported image input type: {type(source).__name__}")

        results = self.model.predict(
            source=frame_bgr,
            conf=active_conf,
            iou=active_iou,
            verbose=False,
        )

        detections = []
        for box in results[0].boxes:
            cls_name = self.class_names[int(box.cls[0])]
            detections.append({
                "class": cls_name,
                "category": self._categorize(cls_name),
                "confidence": round(float(box.conf[0]), 3),
                "box": [round(float(x), 2) for x in box.xyxy[0].tolist()],
                "track_id": None,
                "source": "full_frame",
            })

        if zoom:
            detections.extend(
                self._run_ocular_zoom_pass(frame_bgr, detections, active_conf, active_iou)
            )

        self._associate_ppe_to_workers(detections)
        annotated_image = self._draw_annotations(frame_bgr, detections)

        if output_path:
            cv2.imwrite(str(output_path), annotated_image)

        return annotated_image, detections

    def detect_video(
        self,
        video_path,
        output_path,
        conf=None,
        iou=None,
        frame_stride=2,
        stride=None,
        enable_ocular_zoom=False,
        ocular_zoom=None,
        progress_callback=None,
    ):
        """
        Runs ByteTrack persistent worker tracking across video frames, binds PPE/violations
        to unique worker IDs, and returns structured video telemetry.
        """
        active_conf = self.confidence if conf is None else conf
        active_iou = self.iou if iou is None else iou
        active_stride = max(1, stride if stride is not None else frame_stride)
        zoom = ocular_zoom if ocular_zoom is not None else enable_ocular_zoom

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open the input video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        effective_fps = max(1.0, fps / active_stride)
        output = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            effective_fps,
            (width, height),
        )
        if not output.isOpened():
            cap.release()
            raise ValueError("Could not create the output video.")

        # Reset tracker state for a clean video run
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            self.model.predictor = None

        unique_worker_ids = set()
        worker_profiles = defaultdict(lambda: {"compliant": set(), "violations": set(), "frames_seen": 0})
        recorded_evidence = set()
        evidence_cards = []
        timeline = []
        class_totals = defaultdict(int)

        raw_frame_idx = 0
        processed_frames = 0

        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                raw_frame_idx += 1
                if (raw_frame_idx - 1) % active_stride != 0:
                    continue

                results = self.model.track(
                    source=frame,
                    conf=active_conf,
                    iou=active_iou,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )

                boxes = results[0].boxes
                track_ids = (
                    boxes.id.int().cpu().tolist()
                    if boxes is not None and boxes.id is not None
                    else [None] * (len(boxes) if boxes is not None else 0)
                )

                detections = []
                if boxes is not None:
                    for box, tid in zip(boxes, track_ids):
                        cls_name = self.class_names[int(box.cls[0])]
                        detections.append({
                            "class": cls_name,
                            "category": self._categorize(cls_name),
                            "confidence": round(float(box.conf[0]), 3),
                            "box": [round(float(x), 2) for x in box.xyxy[0].tolist()],
                            "track_id": tid if cls_name == WORKER_CLASS else None,
                            "source": "bytetrack",
                        })

                if zoom:
                    detections.extend(
                        self._run_ocular_zoom_pass(frame, detections, active_conf, active_iou)
                    )

                self._associate_ppe_to_workers(detections)

                for det in detections:
                    class_totals[det["class"]] += 1
                    if det["class"] == WORKER_CLASS and det.get("track_id") is not None:
                        wid = det["track_id"]
                        unique_worker_ids.add(wid)
                        worker_profiles[wid]["frames_seen"] += 1

                    wid = det.get("worker_id")
                    if wid is not None:
                        if det["category"] == "Compliant PPE":
                            worker_profiles[wid]["compliant"].add(det["class"])
                        elif det["category"] == "Violation":
                            worker_profiles[wid]["violations"].add(det["class"])
                            evidence_key = (wid, det["class"])
                            if evidence_key not in recorded_evidence and len(evidence_cards) < 12:
                                recorded_evidence.add(evidence_key)
                                timestamp_sec = round((raw_frame_idx - 1) / fps, 2)
                                evidence_cards.append({
                                    "worker_id": wid,
                                    "violation": det["class"],
                                    "confidence": det["confidence"],
                                    "frame": raw_frame_idx,
                                    "timestamp_sec": timestamp_sec,
                                    "crop_rgb": cv2.cvtColor(
                                        self._draw_annotations(frame, [det]),
                                        cv2.COLOR_BGR2RGB,
                                    ),
                                })

                frame_metrics = self._compute_metrics(detections)
                timeline.append({
                    "frame": raw_frame_idx,
                    "timestamp_sec": round((raw_frame_idx - 1) / fps, 2),
                    **frame_metrics,
                })

                annotated_frame = self._draw_annotations(frame, detections)
                output.write(annotated_frame)
                processed_frames += 1

                if progress_callback and total_source_frames > 0:
                    progress_callback(min(1.0, raw_frame_idx / total_source_frames))

        finally:
            cap.release()
            output.release()

        formatted_workers = [
            {
                "worker_id": wid,
                "frames_seen": info["frames_seen"],
                "compliant_ppe": sorted(info["compliant"]),
                "violations": sorted(info["violations"]),
                "status": "Non-Compliant" if info["violations"] else "Compliant",
            }
            for wid, info in sorted(worker_profiles.items())
        ]

        return {
            "processed_frames": processed_frames,
            "unique_workers": len(unique_worker_ids),
            "unique_violators": sum(1 for w in formatted_workers if w["violations"]),
            "worker_profiles": formatted_workers,
            "evidence_cards": evidence_cards,
            "timeline": timeline,
            "class_totals": dict(class_totals),
        }