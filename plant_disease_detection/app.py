from pathlib import Path
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.keras"
LABEL_PATH = ROOT / "models" / "class_names.json"
SIZE = (224, 224)

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")
st.title("Plant Disease Detection")
st.write("Upload a clear leaf image to see the model's top predictions.")

if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    st.info("No trained model is available yet. Run the training notebook and keep its exported files in the models folder.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    return model, labels

def make_gradcam(model, batch, class_index):
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model) and layer.name != "augmentation"), None)
    target = backbone.output if backbone is not None else next(
        (layer.output for layer in reversed(model.layers) if isinstance(layer, tf.keras.layers.Conv2D)), None
    )
    if target is None:
        return None
    probe = tf.keras.Model(model.inputs, [target, model.output])
    with tf.GradientTape() as tape:
        feature_map, predictions = probe(batch, training=False)
        score = predictions[:, class_index]
    gradients = tape.gradient(score, feature_map)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(feature_map[0] * weights, axis=-1), 0)
    return heatmap / (tf.reduce_max(heatmap) + 1e-8)

model, labels = load_artifacts()
uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        x = np.asarray(image.resize(SIZE), dtype=np.float32)[None, ...]
        scores = model.predict(x, verbose=0)[0]
        order = np.argsort(scores)[::-1][:3]
        st.subheader("Top predictions")
        for index in order:
            st.write(f"{labels[index]} — {scores[index]:.1%}")
        winner = labels[int(order[0])]
        crop = winner.split("___")[0].split("__")[0].split("_")[0].replace("bell", "pepper").title()
        if "healthy" in winner.lower():
            st.info(f"{crop}: the model classified this leaf as healthy. Continue routine monitoring.")
        else:
            st.info(f"{crop}: inspect nearby leaves and confirm symptoms with a local agriculture expert before choosing treatment.")
        heatmap = make_gradcam(model, x, int(order[0]))
        if heatmap is not None:
            heatmap = tf.image.resize(heatmap[..., None], SIZE).numpy()[..., 0]
            st.image(heatmap, caption="Grad-CAM attention map", clamp=True)
        if float(scores[order[0]]) < 0.55:
            st.warning("The model is uncertain. Try a sharper image with one leaf clearly visible.")
        st.caption("Experimental predictions trained on PlantVillage images. Confirm disease identification with a qualified local expert.")
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
