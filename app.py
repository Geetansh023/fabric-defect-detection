"""Streamlit demo: upload a fabric image, get an inspection result.

Run it with:
    streamlit run app.py

The app reads config.yaml, loads the checkpoint from `output.checkpoint` and
shows the predicted class, the confidence for every class, and a Grad-CAM
overlay that explains the prediction.
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from dataset import load_config, resolve_path
from gradcam import GradCAM, build_input_tensor, overlay_heatmap
from model import load_checkpoint

st.set_page_config(page_title="Fabric Defect Inspection", page_icon="🧵", layout="wide")


@st.cache_resource(show_spinner=False)
def get_model(checkpoint_path: str, checkpoint_mtime: float, device_name: str):
    """Load the model once per checkpoint file (cached across reruns)."""
    model, checkpoint = load_checkpoint(checkpoint_path, torch.device(device_name))
    return model, checkpoint


def main() -> None:
    config = load_config("config.yaml")
    checkpoint_path = resolve_path(config["output"]["checkpoint"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    st.title("Fabric Defect Inspection")
    st.caption(
        "Upload a fabric image. A fine-tuned ResNet classifies it and Grad-CAM shows "
        "which region of the image drove the decision."
    )

    if not checkpoint_path.is_file():
        st.error(
            f"No trained model found at `{checkpoint_path}`.\n\n"
            "Train one first:\n\n"
            "```bash\npython train.py\n```\n\n"
            "Then reload this page."
        )
        st.stop()

    with st.spinner("Loading model..."):
        model, checkpoint = get_model(str(checkpoint_path), checkpoint_path.stat().st_mtime, str(device))

    class_names = list(checkpoint.get("class_names") or config["model"]["class_names"])
    image_size = int(checkpoint.get("image_size") or config["dataset"]["image_size"])

    with st.sidebar:
        st.subheader("Model")
        st.write(f"Backbone: `{checkpoint.get('backbone', config['model']['backbone'])}`")
        st.write(f"Classes: {', '.join(class_names)}")
        st.write(f"Input size: {image_size}x{image_size}")
        if checkpoint.get("val_accuracy") is not None:
            st.write(f"Validation accuracy at save time: {float(checkpoint['val_accuracy']):.2%}")
        if checkpoint.get("epoch") is not None:
            st.write(f"Checkpoint epoch: {checkpoint['epoch']}")
        st.write(f"Device: `{device}`")

    uploaded = st.file_uploader("Fabric image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"])

    if uploaded is None:
        st.info("Upload an image to run an inspection.")
        return

    image = Image.open(uploaded).convert("RGB")

    tensor = build_input_tensor(image, image_size).to(device)
    gradcam = GradCAM(model)
    try:
        started = time.time()
        cam, class_index, probabilities = gradcam(tensor)
        elapsed_ms = (time.time() - started) * 1000
    finally:
        gradcam.close()

    overlay = overlay_heatmap(image, cam)
    predicted_class = class_names[class_index]
    confidence = float(probabilities[class_index])

    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded image")
        st.image(image, width="stretch")
    with right:
        st.subheader("Grad-CAM")
        st.image(
            overlay,
            caption=f"Regions that pushed the prediction towards '{predicted_class}'",
            width="stretch",
        )

    st.subheader("Result")
    if predicted_class.lower() == "good":
        st.success(f"**{predicted_class}** - confidence {confidence:.2%}")
    else:
        st.warning(f"**{predicted_class}** - confidence {confidence:.2%}")

    probabilities_df = pd.DataFrame(
        {"probability": [float(value) for value in probabilities]},
        index=class_names,
    )
    st.subheader("Probability per class")
    st.bar_chart(probabilities_df)
    st.caption(f"Inference took {elapsed_ms:.0f} ms on {device}.")

    with st.expander("How the heatmap is made"):
        st.write(
            "Grad-CAM takes the gradients of the predicted class score with respect to the "
            "feature maps of the last convolutional block, averages them per channel to get "
            "importance weights, and combines the feature maps with those weights. "
            "The result is upsampled to the image size and overlaid in colour: warm areas "
            "supported the prediction."
        )


if __name__ == "__main__":
    main()
