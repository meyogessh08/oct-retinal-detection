"""Streamlit app: upload or select an OCT scan -> predicted class, confidence, Grad-CAM.

Run locally (CPU is fine for inference):
    streamlit run app.py
"""

import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src import config
from src.gradcam import GradCAM, overlay_heatmap
from src.models import get_gradcam_target_layer, load_checkpoint
from src.preprocessing import preprocess_pil_image

MAX_FILE_MB = 10
MIN_SIDE_PX = 100
LOW_CONF_THRESHOLD = 0.70
ALLOWED_TYPES = ["jpg", "jpeg", "png"]

SAMPLE_OPTIONS = {
    "None (upload your own scan)": None,
    "Sample 1: CNV (#0 - correct test scan)": "cnv_correct_0.png",
    "Sample 2: DME (#250 - correct test scan)": "dme_correct_250.png",
    "Sample 3: DRUSEN (#500 - correct test scan)": "drusen_correct_500.png",
    "Sample 4: NORMAL (#750 - correct test scan)": "normal_correct_750.png",
    "Sample 5: Known error (#559 - true DRUSEN, predicted CNV)": "drusen_to_cnv_error_559.png",
    "Sample 6: Known error (#694 - true DRUSEN, low-confidence CNV)": "drusen_to_cnv_error_694.png",
}

CLASS_DESCRIPTIONS = {
    "CNV": "Choroidal neovascularization: abnormal new blood vessels growing beneath the retina (educational description only).",
    "DME": "Diabetic macular edema: fluid accumulation and retinal thickening in the macula (educational description only).",
    "DRUSEN": "Drusen: small yellow extracellular deposits under the retinal pigment epithelium (educational description only).",
    "NORMAL": "Normal retina: intact retinal layers and smooth foveal contour without visible fluid or deposits (educational description only).",
}

st.set_page_config(page_title="Retinal OCT Classifier", page_icon="👁️", layout="wide")


@st.cache_resource
def load_model(path: str):
    model, model_name, class_names = load_checkpoint(path, device="cpu")
    return model, model_name, class_names


@st.cache_data
def load_comparison_table(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["model"] = df["model"].apply(lambda p: Path(str(p)).name)
    if "inference_ms_per_image" in df.columns:
        df = df.drop(columns=["inference_ms_per_image"])
    return df


def validate_image(image: Image.Image, size_bytes: int) -> Image.Image:
    """Validate a loaded PIL image + byte size. Raises ValueError with a clear message."""
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_FILE_MB} MB.")
    w, h = image.size
    if min(w, h) < MIN_SIDE_PX:
        raise ValueError(f"Image is too small ({w}x{h}px).")
    if not 0.5 <= w / h <= 4:
        raise ValueError(
            "Unusual aspect ratio - OCT B-scans are roughly square or wide."
        )
    # OCT B-scans are grayscale: colour photos are almost certainly not OCT scans.
    rgb = np.asarray(image.convert("RGB")).astype(int)
    if (
        np.abs(rgb[..., 0] - rgb[..., 1]).mean() > 12
        or np.abs(rgb[..., 1] - rgb[..., 2]).mean() > 12
    ):
        raise ValueError("This looks like a colour image, not a grayscale OCT scan.")
    return image.convert("RGB")


def open_and_validate(source, size_bytes: int) -> Image.Image:
    """Open an uploaded file or bundled sample path and run validate_image."""
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_FILE_MB} MB.")
    try:
        image = Image.open(source)
        image.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError("This file could not be read as an image.")
    return validate_image(image, size_bytes)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
checkpoints = sorted(glob.glob(str(config.MODEL_DIR / "*.pt")))
if not checkpoints:
    st.error("No trained model found in outputs/models/. Train one first (see README).")
    st.stop()
default_idx = next(
    (i for i, p in enumerate(checkpoints) if "best" in os.path.basename(p)), 0
)
ckpt_path = st.sidebar.selectbox(
    "Model checkpoint",
    checkpoints,
    index=default_idx,
    format_func=os.path.basename,
)
show_cam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)
cam_alpha = st.sidebar.slider(
    "Grad-CAM overlay opacity", min_value=0.1, max_value=0.8, value=0.4, step=0.05
)

model, model_name, class_names = load_model(ckpt_path)

# ---------------------------------------------------------------- header
st.title("Retinal Disease Detection from OCT Images")
st.warning(
    "**Educational prototype - not a clinical diagnostic tool.** "
    "Never use these predictions for medical decisions."
)

tab_scan, tab_bench = st.tabs(["Live scan", "Model benchmark"])

# ================================================================ TAB 1
with tab_scan:
    in_col1, in_col2 = st.columns(2)
    uploaded = in_col1.file_uploader(
        "Upload an OCT image (takes priority)", type=ALLOWED_TYPES
    )
    sample_label = in_col2.selectbox(
        "Or choose a bundled test OCT scan", list(SAMPLE_OPTIONS.keys())
    )

    image = None
    source_caption = ""
    if uploaded is not None:
        try:
            image = open_and_validate(uploaded, uploaded.size)
            source_caption = f"Uploaded file: {uploaded.name}"
        except ValueError as err:
            st.error(f"Invalid input: {err}")
            st.stop()
    elif SAMPLE_OPTIONS[sample_label] is not None:
        sample_path = config.OUTPUT_DIR / "sample_images" / SAMPLE_OPTIONS[sample_label]
        if sample_path.exists():
            try:
                image = open_and_validate(sample_path, sample_path.stat().st_size)
                source_caption = sample_label
            except ValueError as err:
                st.error(f"Invalid sample: {err}")
                st.stop()
        else:
            st.warning(f"Sample file not found: {sample_path}")

    if image is not None:
        st.caption(source_caption)
        tensor = preprocess_pil_image(image, pretrained=model_name != "custom_cnn")

        t0 = time.perf_counter()
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        pred = int(probs.argmax())
        pred_label = class_names[pred]
        top_prob = float(probs[pred])

        col1, col2, col3 = st.columns(3)
        col1.subheader("OCT scan")
        col1.image(image, use_container_width=True)

        col2.subheader("Prediction")
        m1, m2, m3 = col2.columns(3)
        m1.metric("Predicted class", pred_label)
        m2.metric("Confidence", f"{top_prob * 100:.1f}%")
        m3.metric("Forward pass", f"{infer_ms:.1f} ms")
        col2.caption("Forward-pass latency measured on this machine.")

        if top_prob < LOW_CONF_THRESHOLD:
            col2.warning("Low confidence (< 70%) — interpret with caution.")

        col2.info(CLASS_DESCRIPTIONS.get(pred_label, "Educational description only."))
        col2.bar_chart({n: float(p) for n, p in zip(class_names, probs)})
        col2.caption("Confidence is a softmax score, not a guarantee of correctness.")

        if show_cam:
            cam_engine = GradCAM(model, get_gradcam_target_layer(model, model_name))
            try:
                cam, _, _ = cam_engine(tensor, class_idx=pred)
            finally:
                cam_engine.remove()
            col3.subheader("Grad-CAM")
            col3.image(
                overlay_heatmap(image, cam, alpha=cam_alpha), use_container_width=True
            )
            col3.caption("Red = regions that most influenced the prediction.")

# ================================================================ TAB 2
with tab_bench:
    st.subheader("Test-Split Model Comparison (1,000 Balanced OCT Scans)")
    csv_path = config.RESULT_DIR / "model_comparison.csv"
    if csv_path.exists():
        df = load_comparison_table(str(csv_path))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(
            "Note: The top four models (MobileNetV2 97.1%, ResNet18-full 96.1%, "
            "ResNet18-finetune 95.4%, VGG16-finetune 95.3%) are statistically tied on 1,000 test images."
        )
    else:
        st.info("model_comparison.csv not found in outputs/results/.")

    st.subheader("Local Laptop CPU Forward-Pass Latency (Intel i5)")
    cpu_df = pd.DataFrame(
        [
            {
                "Model": "MobileNetV2 (fine-tuned)",
                "Size (MB)": 9.17,
                "Test Accuracy": "97.1%",
                "CPU Latency (ms/image)": 18,
            },
            {
                "Model": "Custom CNN (from scratch)",
                "Size (MB)": 1.71,
                "Test Accuracy": "93.9%",
                "CPU Latency (ms/image)": 27,
            },
            {
                "Model": "ResNet18 (fine-tuned)",
                "Size (MB)": 44.80,
                "Test Accuracy": "95.4%",
                "CPU Latency (ms/image)": 49,
            },
        ]
    )
    st.dataframe(cpu_df, use_container_width=True, hide_index=True)

    st.subheader("Confusion Matrices")
    cm_files = sorted(glob.glob(str(config.FIGURE_DIR / "*_confusion.png")))
    if cm_files:
        selected_cm = st.selectbox(
            "Select confusion matrix",
            cm_files,
            format_func=lambda p: Path(p).stem.replace("_confusion", ""),
        )
        st.image(selected_cm, width=560)
