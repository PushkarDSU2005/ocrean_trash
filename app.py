from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils import (
    bgr_to_rgb,
    compare_cleanup,
    get_available_device,
    load_model,
    prepare_dataset,
    run_inference_on_image,
    write_detection_bundle,
)


st.set_page_config(
    page_title="VisionSense",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


DEFAULT_MODEL = Path("runs/train/visionsense/weights/best.pt")
FALLBACK_MODEL = "yolov8n.pt"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(0, 191, 165, 0.20), transparent 28%),
                radial-gradient(circle at bottom right, rgba(5, 150, 105, 0.18), transparent 22%),
                linear-gradient(135deg, #031926 0%, #063247 45%, #0a5262 100%);
            color: #edf7f8;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero {
            padding: 1.8rem 1.8rem 1.5rem 1.8rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(8, 36, 58, 0.92), rgba(12, 84, 105, 0.88));
            border: 1px solid rgba(173, 236, 255, 0.18);
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.24);
            margin-bottom: 1.25rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.4rem;
            line-height: 1.1;
            color: #f2fbfc;
            font-family: "Trebuchet MS", "Segoe UI", sans-serif;
            letter-spacing: 0.02em;
        }
        .hero p {
            margin: 0.8rem 0 0 0;
            max-width: 850px;
            color: #d9f3f6;
            font-size: 1rem;
        }
        .signal-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 1rem 0 1.4rem 0;
        }
        .signal-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(2, 17, 27, 0.56);
            border: 1px solid rgba(184, 245, 255, 0.12);
            backdrop-filter: blur(6px);
        }
        .signal-card .label {
            display: block;
            font-size: 0.84rem;
            color: #a7dbe5;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .signal-card .value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #ffffff;
        }
        .insight-box {
            padding: 1rem 1.1rem;
            border-radius: 16px;
            background: rgba(4, 28, 36, 0.72);
            border-left: 4px solid #53d7c2;
            margin-bottom: 0.8rem;
        }
        .section-label {
            font-size: 0.85rem;
            color: #95dce5;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.4rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(4, 21, 32, 0.98), rgba(6, 41, 52, 0.96));
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model(model_path: str):
    return load_model(model_path)


@st.cache_data(show_spinner=False)
def get_dataset_info():
    return prepare_dataset()


def render_metric_cards(analysis: dict[str, object]) -> None:
    st.markdown(
        f"""
        <div class="signal-grid">
            <div class="signal-card">
                <span class="label">Waste Objects</span>
                <span class="value">{analysis['waste_count']}</span>
            </div>
            <div class="signal-card">
                <span class="label">Pollution Level</span>
                <span class="value">{analysis['pollution_level']}</span>
            </div>
            <div class="signal-card">
                <span class="label">Risk Level</span>
                <span class="value">{analysis['risk_level']}</span>
            </div>
            <div class="signal-card">
                <span class="label">Density</span>
                <span class="value">{analysis['density_per_mp']} obj/MP</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def file_to_bgr(uploaded_file) -> np.ndarray:
    rgb = np.array(Image.open(uploaded_file).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_streamlit_result(base_name: str, bundle: dict[str, object]) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / "streamlit"
    return write_detection_bundle(output_dir, f"{base_name}_{timestamp}", bundle)


def class_breakdown_frame(analysis: dict[str, object]) -> pd.DataFrame:
    class_counts = analysis.get("class_counts", {})
    if not class_counts:
        return pd.DataFrame(columns=["class_name", "count"])
    return pd.DataFrame(
        [{"class_name": class_name, "count": count} for class_name, count in class_counts.items()]
    )


def render_analysis(bundle: dict[str, object], title_prefix: str = "Detection") -> None:
    analysis = bundle["analysis"]
    render_metric_cards(analysis)

    image_col, heatmap_col = st.columns(2)
    with image_col:
        st.markdown('<div class="section-label">Annotated Detection</div>', unsafe_allow_html=True)
        st.image(bgr_to_rgb(bundle["annotated_image"]), use_column_width=True)
    with heatmap_col:
        st.markdown('<div class="section-label">Waste Heatmap</div>', unsafe_allow_html=True)
        st.image(bgr_to_rgb(bundle["heatmap_image"]), use_column_width=True)

    left_col, right_col = st.columns([1.2, 1])
    with left_col:
        st.markdown('<div class="section-label">Smart Insights</div>', unsafe_allow_html=True)
        for insight in analysis["insights"]:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)
    with right_col:
        st.markdown('<div class="section-label">Class Breakdown</div>', unsafe_allow_html=True)
        breakdown = class_breakdown_frame(analysis)
        if breakdown.empty:
            st.info("No detections were found in this image.")
        else:
            st.bar_chart(breakdown.set_index("class_name"))
            st.dataframe(breakdown, use_container_width=True, hide_index=True)

    saved_files = save_streamlit_result(title_prefix.lower().replace(" ", "_"), bundle)
    st.caption(
        f"Saved outputs: `{saved_files['annotated_image']}`, `{saved_files['heatmap_image']}`, `{saved_files['analysis_json']}`"
    )


def render_hero(model_path: str, dataset_info) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>VisionSense: AI-Powered Marine Waste Detection & Pollution Analysis System</h1>
            <p>
                Detect ocean waste, quantify pollution density, surface live risk insights, and present cleanup impact
                through a demo-ready dashboard built on YOLOv8.
            </p>
            <p>
                Active model: <strong>{model_path}</strong><br/>
                Dataset classes: <strong>{", ".join(dataset_info.class_names)}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float, str | int]:
    st.sidebar.title("VisionSense Control")
    default_model = str(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else FALLBACK_MODEL
    model_path = st.sidebar.text_input("Model Path", value=default_model)
    confidence = st.sidebar.slider("Confidence Threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    auto_device = get_available_device()
    device_label = "GPU (0)" if auto_device == 0 else "CPU"
    st.sidebar.write(f"Auto-selected device: `{device_label}`")

    dataset_info = get_dataset_info()
    with st.sidebar.expander("Dataset Status", expanded=False):
        st.write(f"Prepared YAML: `{dataset_info.prepared_yaml}`")
        st.write(f"Train: `{dataset_info.split_counts.get('train', 0)}`")
        st.write(f"Val: `{dataset_info.split_counts.get('val', 0)}`")
        st.write(f"Test: `{dataset_info.split_counts.get('test', 0)}`")
        for note in dataset_info.notes[:4]:
            st.write(f"- {note}")

    st.sidebar.markdown("Real-time webcam demo: `python detect.py --source 0 --show`")
    return model_path, confidence, auto_device


def main() -> None:
    inject_styles()
    model_path, confidence, device = render_sidebar()
    dataset_info = get_dataset_info()
    render_hero(model_path, dataset_info)

    try:
        model = get_cached_model(model_path)
    except Exception as exc:  # pragma: no cover
        st.error(f"Unable to load model: {exc}")
        st.stop()

    detect_tab, compare_tab, camera_tab = st.tabs(["Image Detection", "Cleanup Comparison", "Camera Snapshot"])

    with detect_tab:
        st.subheader("Upload a marine scene")
        uploaded = st.file_uploader("Upload an image for waste detection", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            bundle = run_inference_on_image(
                model=model,
                image_bgr=file_to_bgr(uploaded),
                conf_threshold=confidence,
                device=device,
            )
            render_analysis(bundle, title_prefix="upload")

    with compare_tab:
        st.subheader("Before vs after cleanup comparison")
        before_col, after_col = st.columns(2)
        before_file = before_col.file_uploader("Before cleanup image", type=["jpg", "jpeg", "png", "webp"], key="before")
        after_file = after_col.file_uploader("After cleanup image", type=["jpg", "jpeg", "png", "webp"], key="after")

        if before_file is not None and after_file is not None:
            before_bundle = run_inference_on_image(
                model=model,
                image_bgr=file_to_bgr(before_file),
                conf_threshold=confidence,
                device=device,
            )
            after_bundle = run_inference_on_image(
                model=model,
                image_bgr=file_to_bgr(after_file),
                conf_threshold=confidence,
                device=device,
            )
            comparison = compare_cleanup(before_bundle["analysis"], after_bundle["analysis"])
            render_metric_cards(
                {
                    "waste_count": comparison["count_reduction"],
                    "pollution_level": before_bundle["analysis"]["pollution_level"],
                    "risk_level": after_bundle["analysis"]["risk_level"],
                    "density_per_mp": comparison["density_reduction_per_mp"],
                }
            )
            st.markdown(f'<div class="insight-box">{comparison["summary"]}</div>', unsafe_allow_html=True)
            preview_before, preview_after = st.columns(2)
            with preview_before:
                st.markdown('<div class="section-label">Before Cleanup</div>', unsafe_allow_html=True)
                st.image(bgr_to_rgb(before_bundle["annotated_image"]), use_column_width=True)
            with preview_after:
                st.markdown('<div class="section-label">After Cleanup</div>', unsafe_allow_html=True)
                st.image(bgr_to_rgb(after_bundle["annotated_image"]), use_column_width=True)

    with camera_tab:
        st.subheader("Quick capture")
        camera_file = st.camera_input("Capture a fresh marine image")
        if camera_file is not None:
            bundle = run_inference_on_image(
                model=model,
                image_bgr=file_to_bgr(camera_file),
                conf_threshold=confidence,
                device=device,
            )
            render_analysis(bundle, title_prefix="camera")


if __name__ == "__main__":
    main()
