import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from src.detector import SafeSiteDetector

# ---------------- PATHS & CONSTANTS ----------------
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"
DEMO_IMAGE_PATH = SAMPLES_DIR / "demo_site.jpg"
OUTPUTS_DIR.mkdir(exist_ok=True)
SAMPLES_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}

COMPLIANT_CLASSES = {"helmet", "vest", "gloves", "boots", "goggles"}
VIOLATION_CLASSES = {"no_helmet", "no_vest", "no_gloves", "no_boots", "no_goggle"}
WORKER_CLASSES = {"Person"}
EQUIPMENT_CLASSES = {"forklift"}

COLOR_COMPLIANT = "#16A34A"
COLOR_VIOLATION = "#DC2626"
COLOR_WORKER = "#2563EB"
COLOR_EQUIPMENT = "#D97706"
COLOR_NEUTRAL = "#64748B"

# Validation benchmark metrics (evaluated on 200 validation images)
BENCHMARK_DATA = [
    {"class": "goggles", "category": "Compliant PPE", "instances": 139, "precision": 0.941, "recall": 0.885, "map50": 0.9440, "map50_95": 0.5821},
    {"class": "Person", "category": "Worker", "instances": 481, "precision": 0.923, "recall": 0.884, "map50": 0.9393, "map50_95": 0.7807},
    {"class": "vest", "category": "Compliant PPE", "instances": 340, "precision": 0.912, "recall": 0.841, "map50": 0.8928, "map50_95": 0.6886},
    {"class": "forklift", "category": "Equipment", "instances": 73, "precision": 0.865, "recall": 0.767, "map50": 0.8279, "map50_95": 0.6127},
    {"class": "helmet", "category": "Compliant PPE", "instances": 294, "precision": 0.871, "recall": 0.772, "map50": 0.8258, "map50_95": 0.6324},
    {"class": "gloves", "category": "Compliant PPE", "instances": 381, "precision": 0.852, "recall": 0.751, "map50": 0.8036, "map50_95": 0.5904},
    {"class": "boots", "category": "Compliant PPE", "instances": 481, "precision": 0.814, "recall": 0.701, "map50": 0.7538, "map50_95": 0.5647},
    {"class": "no_boots", "category": "Violation", "instances": 178, "precision": 0.782, "recall": 0.680, "map50": 0.7305, "map50_95": 0.5608},
    {"class": "no_vest", "category": "Violation", "instances": 130, "precision": 0.751, "recall": 0.623, "map50": 0.6758, "map50_95": 0.4549},
    {"class": "no_helmet", "category": "Violation", "instances": 179, "precision": 0.742, "recall": 0.587, "map50": 0.6167, "map50_95": 0.3743},
    {"class": "no_gloves", "category": "Violation", "instances": 203, "precision": 0.724, "recall": 0.576, "map50": 0.6145, "map50_95": 0.3724},
    {"class": "no_goggle", "category": "Violation", "instances": 82, "precision": 0.589, "recall": 0.163, "map50": 0.1871, "map50_95": 0.0494},
]

# ---------------- STREAMLIT PAGE CONFIG ----------------
st.set_page_config(
    page_title="SafeSite AI — Safety Monitoring & Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- RESTRAINED TECHNICAL CSS ----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    #MainMenu, footer, header, .stDeployButton {
        visibility: hidden;
        display: none;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background-color: #0F172A;
        color: #F8FAFC;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0 0 0.9rem 0;
        line-height: 1.45;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.65rem;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .pill-emerald {
        background-color: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.32);
    }
    .pill-amber {
        background-color: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.32);
    }
    .pill-slate {
        background-color: rgba(148, 163, 184, 0.14);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.5rem;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #94A3B8;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }
    .worker-badge-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-bottom: 0.85rem;
    }
    .worker-status-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.55rem 0.8rem;
        min-width: 210px;
        flex: 1 1 220px;
        transition: border-color 0.15s ease;
    }
    .worker-status-card:hover {
        border-color: #94A3B8;
    }
    .worker-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }
    .worker-card-id {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        font-weight: 700;
        color: #0F172A;
    }
    .status-badge {
        display: inline-block;
        padding: 0.12rem 0.5rem;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
    }
    .badge-compliant {
        background-color: #DCFCE7;
        color: #16A34A;
        border: 1px solid #BBF7D0;
    }
    .badge-violation {
        background-color: #FEE2E2;
        color: #DC2626;
        border: 1px solid #FECACA;
    }
    .badge-neutral {
        background-color: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
    }
    .worker-card-gear {
        font-size: 0.76rem;
        color: #475569;
        line-height: 1.4;
    }
    .spec-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem;
    }
    .spec-table td {
        padding: 0.35rem 0.2rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .spec-table td.label {
        color: #64748B;
        font-weight: 500;
    }
    .spec-table td.val {
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        color: #0F172A;
        font-weight: 600;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.75rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    button[data-baseweb="tab"] {
        padding: 0.55rem 0.9rem;
        font-weight: 600;
        font-size: 0.88rem;
        color: #475569;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0F172A;
    }
    .stDownloadButton > button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        font-weight: 500 !important;
    }
    .stDownloadButton > button:hover {
        background-color: #F8FAFC !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL INITIALIZATION ----------------
@st.cache_resource
def load_detector_model(model_path_str: str):
    path = Path(model_path_str)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {path}")
    return SafeSiteDetector(model_path=str(path))


# ---------------- HELPER FUNCTIONS ----------------
def get_class_category(class_name: str) -> str:
    if class_name in WORKER_CLASSES:
        return "Worker"
    if class_name in COMPLIANT_CLASSES:
        return "Compliant PPE"
    if class_name in VIOLATION_CLASSES:
        return "Violation"
    return "Equipment"


def get_category_color(category: str) -> str:
    if category == "Worker":
        return COLOR_WORKER
    if category == "Compliant PPE":
        return COLOR_COMPLIANT
    if category == "Violation":
        return COLOR_VIOLATION
    return COLOR_EQUIPMENT


def render_kpi(label: str, value: str, subtext: str = "", border_color: str = "#E2E8F0"):
    st.markdown(f"""
    <div class="kpi-card" style="border-left: 3px solid {border_color};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {f'<div class="kpi-sub">{subtext}</div>' if subtext else ''}
    </div>
    """, unsafe_allow_html=True)


def get_or_create_demo_image() -> Path:
    """Return bundled sample image or generate a fallback synthetic frame if absent."""
    if DEMO_IMAGE_PATH.exists():
        return DEMO_IMAGE_PATH

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # Fallback synthetic construction scene if samples/demo_site.jpg was not bundled
    canvas = np.full((640, 960, 3), (226, 232, 240), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 480), (960, 640), (148, 163, 184), -1)
    cv2.putText(
        canvas,
        "SafeSite AI Synthetic Fallback Frame",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (15, 23, 42),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(DEMO_IMAGE_PATH), canvas)
    return DEMO_IMAGE_PATH


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("<h3 style='font-size: 0.95rem; font-weight: 600; color: #0F172A; margin-bottom: 0.5rem;'>Model Specification</h3>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.75rem; margin-bottom: 1.25rem;">
        <table class="spec-table">
            <tr><td class="label">Architecture</td><td class="val">YOLO26n</td></tr>
            <tr><td class="label">Weights</td><td class="val">models/best.pt</td></tr>
            <tr><td class="label">Classes</td><td class="val">12 Classes</td></tr>
            <tr><td class="label">Input Scale</td><td class="val">640 x 640</td></tr>
            <tr><td class="label">Validation mAP50</td><td class="val">73.43%</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h3 style='font-size: 0.95rem; font-weight: 600; color: #0F172A; margin-bottom: 0.5rem;'>Inference Controls</h3>", unsafe_allow_html=True)
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help="Minimum prediction confidence score to register a detection."
    )

    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Non-Maximum Suppression intersection-over-union overlap threshold."
    )

    ocular_zoom = st.toggle(
        "Upper-Head Ocular Zoom Pass",
        value=True,
        help="Crops the upper 38% of each detected Worker box and runs a secondary high-resolution pass to recover small goggles / no_goggle targets."
    )

    all_class_names = list(CLASS_NAMES.values())
    with st.expander("Filter Classes", expanded=False):
        selected_classes = st.multiselect(
            "Class Filter",
            options=all_class_names,
            default=all_class_names,
            help="Filter visible detections by specific class labels."
        )

    st.markdown("<hr style='border: none; border-top: 1px solid #E2E8F0; margin: 1.25rem 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='font-size: 0.8rem; font-weight: 600; text-transform: uppercase; color: #64748B; margin-bottom: 0.4rem;'>Active Capabilities</h4>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.75rem; font-size: 0.82rem; color: #475569; line-height: 1.5;">
        <strong>IoA Worker Binding:</strong> Associates PPE &amp; violations directly to enclosing Worker IDs.<br>
        <strong>Ocular Zoom:</strong> Two-stage head crop boosts small eye-gear recall.
    </div>
    """, unsafe_allow_html=True)


# ---------------- HERO HEADER BANNER ----------------
ocular_pill_cls = "pill-emerald" if ocular_zoom else "pill-slate"
ocular_pill_txt = "OCULAR ZOOM: Active" if ocular_zoom else "OCULAR ZOOM: Standby"

st.markdown(f"""
<div class="hero-banner">
    <h1 class="hero-title">SafeSite AI — Construction PPE &amp; Violation Detection</h1>
    <p class="hero-subtitle">Automated visual compliance monitoring, IoA worker-gear binding, and per-worker safety telemetry powered by fine-tuned YOLO26n.</p>
    <div class="hero-pills">
        <span class="hero-pill pill-emerald">MODEL: YOLO26n (73.43% mAP@50)</span>
        <span class="hero-pill {ocular_pill_cls}">{ocular_pill_txt}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- MAIN NAVIGATION TABS ----------------
tab_image, tab_metrics = st.tabs([
    "Image Inspection",
    "Validation & Dataset Metrics"
])

# ==============================================================================
# TAB 1: IMAGE INSPECTION
# ==============================================================================
with tab_image:
    st.markdown("<h3 style='font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-bottom: 0.75rem;'>Static Frame Inspection</h3>", unsafe_allow_html=True)

    uploaded_image = st.file_uploader(
        "Select construction site image file",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    col_btn1, col_btn2, _ = st.columns([1.2, 1.4, 2.4])
    with col_btn1:
        run_image = st.button(
            "Run Inspection",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_image is None)
        )
    with col_btn2:
        run_demo = st.button(
            "Try Instant Demo Frame",
            use_container_width=True
        )

    if run_demo:
        st.session_state["demo_mode"] = True
    elif run_image:
        st.session_state["demo_mode"] = False

    active_image_input = None
    active_image_pil = None

    if run_demo or (st.session_state.get("demo_mode") and uploaded_image is None):
        demo_path = get_or_create_demo_image()
        active_image_pil = Image.open(demo_path).convert("RGB")
        active_image_input = str(demo_path)
    elif run_image and uploaded_image is not None:
        active_image_pil = Image.open(uploaded_image).convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
            active_image_pil.save(tmp_file.name, format="JPEG")
            active_image_input = tmp_file.name

    if active_image_input is not None and active_image_pil is not None:
        try:
            detector = load_detector_model("models/best.pt")

            # Call upgraded detector with Ocular Zoom & IoA Worker Binding using exact signature
            _, raw_detections = detector.detect_image(
                image_input=active_image_input,
                conf=confidence,
                iou=iou_threshold,
                enable_ocular_zoom=ocular_zoom
            )

            # Map each Person detection to its 1-based worker ID (matching detector.py IoA binding)
            worker_index_map = {}
            person_counter = 0
            for d in raw_detections:
                if d.get("class") == "Person":
                    person_counter += 1
                    tid = d.get("track_id")
                    worker_index_map[id(d)] = tid if tid is not None else person_counter

            filtered_detections = [
                d for d in raw_detections
                if d.get("class") in selected_classes
            ]
            frame_bgr = cv2.imread(active_image_input)

            draw_fn = getattr(detector, "_draw_annotations", getattr(detector, "draw_annotations", None))
            if draw_fn is not None:
                annotated_bgr = draw_fn(frame_bgr, filtered_detections)
            else:
                annotated_bgr = frame_bgr
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            # Aggregate per-worker gear summary & build Detection Records table rows
            worker_gear = defaultdict(lambda: {"compliant": [], "violations": []})
            detections_rows = []
            for idx, d in enumerate(filtered_detections, start=1):
                cls_name = d.get("class", "Unknown")
                cat_name = d.get("category", get_class_category(cls_name))
                worker_id = d.get("worker_id")

                if cls_name == "Person":
                    w_num = worker_index_map.get(id(d))
                    w_label = f"Worker #{w_num}" if w_num is not None else "Worker"
                    if w_num is not None:
                        _ = worker_gear[w_num]
                elif worker_id is not None:
                    w_label = f"Worker #{worker_id}"
                    if cat_name == "Compliant PPE":
                        worker_gear[worker_id]["compliant"].append(cls_name)
                    elif cat_name == "Violation":
                        worker_gear[worker_id]["violations"].append(cls_name)
                else:
                    w_label = "Unassigned"

                detections_rows.append({
                    "ID": idx,
                    "Class": cls_name,
                    "Category": cat_name,
                    "Assigned Worker": w_label,
                    "Confidence": d.get("confidence", 0.0),
                    "Source": d.get("source", "full_frame"),
                    "BBox": str(d.get("box", [])),
                })

            col_orig, col_annot = st.columns(2)
            with col_orig:
                st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.3rem;'>Input Image</p>", unsafe_allow_html=True)
                st.image(active_image_pil, use_container_width=True)

            with col_annot:
                st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.3rem;'>Annotated Detections (Worker-Bound)</p>", unsafe_allow_html=True)
                st.image(annotated_rgb, use_container_width=True)

            st.markdown("<hr style='border: none; border-top: 1px solid #E2E8F0; margin: 1.5rem 0 1rem 0;'>", unsafe_allow_html=True)

            if detections_rows:
                df = pd.DataFrame(detections_rows)

                if hasattr(detector, "_compute_metrics"):
                    kpis = detector._compute_metrics(filtered_detections)
                elif hasattr(detector, "compute_kpis"):
                    kpis = detector.compute_kpis(filtered_detections)
                else:
                    n_comp = sum(1 for d in filtered_detections if d.get("category") == "Compliant PPE")
                    n_viol = sum(1 for d in filtered_detections if d.get("category") == "Violation")
                    n_person = sum(1 for d in filtered_detections if d.get("category") == "Worker")
                    total_ppe = n_comp + n_viol
                    kpis = {
                        "workers": n_person,
                        "compliant_count": n_comp,
                        "violation_count": n_viol,
                        "compliance_ratio": round((n_comp / total_ppe) * 100.0, 2) if total_ppe > 0 else None,
                        "violation_density": round(n_viol / max(n_person, 1), 2),
                    }

                workers_val = kpis.get("workers", 0)
                compliant_val = kpis.get("compliant_count", kpis.get("compliant", 0))
                violations_val = kpis.get("violation_count", kpis.get("violations", 0))
                cr_val = kpis.get("compliance_ratio")
                compliance_pct = f"{cr_val:.1f}%" if cr_val is not None else "N/A"
                density_val = kpis.get("violation_density", round(violations_val / max(workers_val, 1), 2))

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    render_kpi("Workers", str(workers_val), "Person instances", COLOR_WORKER)
                with k2:
                    render_kpi("Compliant PPE", str(compliant_val), "Helmet, vest, gloves, boots, goggles", COLOR_COMPLIANT)
                with k3:
                    render_kpi("Violations", str(violations_val), f"Density: {density_val} violations/worker", COLOR_VIOLATION)
                with k4:
                    render_kpi("Compliance Ratio", compliance_pct, "Compliant / (Compliant + Violations)", COLOR_COMPLIANT if violations_val == 0 else COLOR_VIOLATION)

                st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

                # Side-by-side Plotly Charts: Horizontal Bar Chart + Compliance Donut Chart
                col_chart, col_donut = st.columns([1.25, 1])
                class_counts = df["Class"].value_counts().to_dict()

                with col_chart:
                    st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.5rem;'>Detected Class Distribution</p>", unsafe_allow_html=True)
                    chart_classes = sorted(class_counts.keys(), key=lambda c: class_counts[c])
                    chart_values = [class_counts[c] for c in chart_classes]
                    bar_colors = [get_category_color(get_class_category(c)) for c in chart_classes]

                    fig = go.Figure(go.Bar(
                        x=chart_values,
                        y=chart_classes,
                        orientation="h",
                        marker=dict(color=bar_colors, line=dict(width=0)),
                        text=chart_values,
                        textposition="auto",
                        textfont=dict(family="JetBrains Mono", size=11, color="#FFFFFF")
                    ))
                    fig.update_layout(
                        height=290,
                        margin=dict(l=10, r=10, t=10, b=10),
                        plot_bgcolor="#F8FAFC",
                        paper_bgcolor="#FFFFFF",
                        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, dtick=1, tickfont=dict(color="#475569", size=11)),
                        yaxis=dict(showgrid=False, tickfont=dict(color="#0F172A", size=12)),
                        font=dict(family="Inter", size=12, color="#0F172A")
                    )
                    st.plotly_chart(fig, use_container_width=True, key="image_class_dist_chart")

                with col_donut:
                    st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.5rem;'>PPE Compliance Split</p>", unsafe_allow_html=True)
                    if (compliant_val + violations_val) > 0:
                        fig_donut = go.Figure(go.Pie(
                            labels=["Compliant PPE", "Violations"],
                            values=[compliant_val, violations_val],
                            hole=0.58,
                            marker=dict(colors=[COLOR_COMPLIANT, COLOR_VIOLATION], line=dict(color="#FFFFFF", width=2)),
                            textinfo="label+percent",
                            textfont=dict(family="Inter", size=11, color="#0F172A"),
                            hovertemplate="%{label}: %{value} items (%{percent})<extra></extra>"
                        ))
                        fig_donut.update_layout(
                            height=290,
                            margin=dict(l=10, r=10, t=10, b=10),
                            paper_bgcolor="#FFFFFF",
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
                            annotations=[dict(
                                text=compliance_pct,
                                x=0.5, y=0.5,
                                font=dict(family="JetBrains Mono", size=18, color="#0F172A"),
                                showarrow=False
                            )]
                        )
                    else:
                        fig_donut = go.Figure()
                        fig_donut.update_layout(
                            height=290,
                            paper_bgcolor="#FFFFFF",
                            annotations=[dict(text="No PPE items detected", x=0.5, y=0.5, showarrow=False, font=dict(color="#64748B"))]
                        )
                    st.plotly_chart(fig_donut, use_container_width=True, key="image_compliance_donut_chart")

                # Per-Worker Status Badges above Detection Records Table
                if worker_gear:
                    st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin: 0.75rem 0 0.45rem 0;'>Per-Worker Gear Compliance Summary</p>", unsafe_allow_html=True)
                    cards_html = ['<div class="worker-badge-grid">']
                    for wid in sorted(worker_gear.keys()):
                        comp_items = sorted(set(worker_gear[wid]["compliant"]))
                        viol_items = sorted(set(worker_gear[wid]["violations"]))
                        if viol_items:
                            badge_cls = "badge-violation"
                            badge_txt = "Violation"
                            border_left = COLOR_VIOLATION
                        elif comp_items:
                            badge_cls = "badge-compliant"
                            badge_txt = "Compliant"
                            border_left = COLOR_COMPLIANT
                        else:
                            badge_cls = "badge-neutral"
                            badge_txt = "No PPE Bound"
                            border_left = COLOR_NEUTRAL

                        comp_str = ", ".join(comp_items) if comp_items else "None"
                        viol_str = ", ".join(viol_items) if viol_items else "None"
                        cards_html.append(
                            f'<div class="worker-status-card" style="border-left: 3px solid {border_left};">'
                            f'  <div class="worker-card-header">'
                            f'    <span class="worker-card-id">Worker #{wid}</span>'
                            f'    <span class="status-badge {badge_cls}">{badge_txt}</span>'
                            f'  </div>'
                            f'  <div class="worker-card-gear">'
                            f'    <strong>PPE:</strong> {comp_str}<br>'
                            f'    <strong>Alerts:</strong> {viol_str}'
                            f'  </div>'
                            f'</div>'
                        )
                    cards_html.append("</div>")
                    st.markdown("".join(cards_html), unsafe_allow_html=True)

                st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.5rem;'>Worker-Associated Detection Records</p>", unsafe_allow_html=True)
                st.dataframe(
                    df[["ID", "Class", "Category", "Assigned Worker", "Confidence", "Source"]],
                    use_container_width=True,
                    height=290,
                    hide_index=True
                )

                st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
                col_dl1, col_dl2, _ = st.columns([1.2, 1.2, 2.6])

                with col_dl1:
                    is_success, buffer = cv2.imencode(".png", annotated_bgr)
                    if is_success:
                        st.download_button(
                            "Export Annotated PNG",
                            data=buffer.tobytes(),
                            file_name="safesite_annotated.png",
                            mime="image/png",
                            use_container_width=True
                        )

                with col_dl2:
                    csv_data = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Export Detections CSV",
                        data=csv_data,
                        file_name="safesite_detections.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            else:
                st.info("No objects met the current confidence and IoU criteria.")

        except Exception as e:
            st.error(f"Inference execution halted: {e}")


# ==============================================================================
# TAB 2: VALIDATION & DATASET METRICS
# ==============================================================================
with tab_metrics:
    st.markdown("<h3 style='font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-bottom: 0.2rem;'>Validation Benchmark &amp; Class Performance</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748B; font-size: 0.85rem; margin-bottom: 1.25rem;'>Official benchmark evaluated on the 200-image validation split (2,961 ground truth instances) using fine-tuned YOLO26n.</p>", unsafe_allow_html=True)

    # Overview Metrics Row
    bm1, bm2, bm3, bm4 = st.columns(4)
    with bm1:
        render_kpi("Overall mAP@50", "73.43%", "Macro average across 12 classes", COLOR_COMPLIANT)
    with bm2:
        render_kpi("Overall mAP@50-95", "52.20%", "Strict IoU threshold average", COLOR_NEUTRAL)
    with bm3:
        render_kpi("Validation Precision", "81.40%", "Mean true positive precision", COLOR_WORKER)
    with bm4:
        render_kpi("Validation Recall", "68.60%", "Mean positive detection recall", COLOR_EQUIPMENT)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Plotly Benchmark Horizontal Bar Chart
    df_bm = pd.DataFrame(BENCHMARK_DATA)
    df_bm_sorted = df_bm.sort_values(by="map50", ascending=True)

    def get_map_color(val: float) -> str:
        if val >= 0.80:
            return COLOR_COMPLIANT
        if val >= 0.60:
            return COLOR_EQUIPMENT
        return COLOR_VIOLATION

    bar_colors_bm = [get_map_color(v) for v in df_bm_sorted["map50"]]

    fig_bm = go.Figure(go.Bar(
        x=[round(v * 100, 1) for v in df_bm_sorted["map50"]],
        y=df_bm_sorted["class"],
        orientation="h",
        marker=dict(color=bar_colors_bm),
        text=[f"{v*100:.1f}%" for v in df_bm_sorted["map50"]],
        textposition="auto",
        textfont=dict(family="JetBrains Mono", size=11, color="#FFFFFF")
    ))
    fig_bm.update_layout(
        title=dict(text="Class Performance Ranking (mAP@50)", font=dict(family="Inter", size=13, color="#0F172A")),
        height=380,
        margin=dict(l=10, r=20, t=35, b=20),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, range=[0, 105], title="mAP@50 (%)", tickfont=dict(color="#475569", size=11)),
        yaxis=dict(showgrid=False, tickfont=dict(color="#0F172A", size=12)),
        font=dict(family="Inter", size=12, color="#0F172A")
    )
    st.plotly_chart(fig_bm, use_container_width=True, key="validation_benchmark_chart")

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Data Table
    st.markdown("<p style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.4rem;'>Detailed Validation Results per Class</p>", unsafe_allow_html=True)
    df_display = df_bm.copy()
    df_display["mAP@50"] = df_display["map50"].apply(lambda x: f"{x*100:.2f}%")
    df_display["mAP@50-95"] = df_display["map50_95"].apply(lambda x: f"{x*100:.2f}%")
    df_display["Precision"] = df_display["precision"].apply(lambda x: f"{x*100:.1f}%")
    df_display["Recall"] = df_display["recall"].apply(lambda x: f"{x*100:.1f}%")
    df_display = df_display.rename(columns={
        "class": "Class",
        "category": "Category",
        "instances": "Val Instances"
    })

    st.dataframe(
        df_display[["Class", "Category", "Val Instances", "Precision", "Recall", "mAP@50", "mAP@50-95"]],
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<hr style='border: none; border-top: 1px solid #E2E8F0; margin: 1.5rem 0;'>", unsafe_allow_html=True)

    # Technical Deep Dive on no_goggle
    st.markdown("""
    <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #DC2626; border-radius: 6px; padding: 1.1rem 1.3rem;">
        <h4 style="font-size: 0.95rem; font-weight: 600; color: #0F172A; margin: 0 0 0.5rem 0;">Technical Root-Cause Analysis: Small-Scale Eye-Region Detection (no_goggle)</h4>
        <p style="font-size: 0.85rem; color: #475569; line-height: 1.5; margin-bottom: 0.75rem;">
            The <code>no_goggle</code> class exhibits lower validation performance (<strong>18.71% mAP@50</strong>) compared to body-level PPE classes like <code>vest</code> (89.28%) and <code>helmet</code> (82.58%). Investigation of the 1,000-image dataset identifies three structural causes:
        </p>
        <ul style="font-size: 0.83rem; color: #475569; line-height: 1.55; margin: 0 0 0.75rem 1.2rem; padding: 0;">
            <li><strong>Severe Scale Constraints:</strong> The average bounding box area for <code>no_goggle</code> is <strong>0.00097</strong> (0.097% of total frame area), representing an average bounding box of approximately <strong>26 x 13 pixels</strong> at 640x640 input resolution. This falls well below the standard 32x32 pixel threshold for small object detection in CNN/transformer feature pyramids.</li>
            <li><strong>Annotation Imbalance &amp; Sparsity:</strong> The training split contains only 265 <code>no_goggle</code> instances compared to 1,962 <code>Person</code> instances and 1,282 <code>helmet</code> instances. Furthermore, over 55% of workers lack eye-region annotations entirely due to viewing angle, distance, or face occlusion.</li>
            <li><strong>High Relative Aspect Ratio Variance:</strong> Facial orientations (profile vs frontal vs tilted downward) cause extreme bounding box geometry fluctuations that make standard anchor-free box regression challenging on distant subjects.</li>
        </ul>
        <p style="font-size: 0.82rem; color: #64748B; margin: 0; line-height: 1.45;">
            <strong>Active Mitigation &amp; Next Steps:</strong> Upper-head Ocular Zoom crops the top 38% of each worker box for secondary high-resolution inspection; future training improvements include 1280x1280 resolution scaling and Sliced Aided Hyper Inference (SAHI).
        </p>
    </div>
    """, unsafe_allow_html=True)
