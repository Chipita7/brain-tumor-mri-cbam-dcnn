import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# --- Page Config & Pistachio Theme ---
st.set_page_config(
    page_title="Brain Tumor MRI Classifier | CBAM + Bayesian DCNN",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #f4f8ef; }
    h1, h2, h3 { color: #3a5a2c; }
    .metric-box {
        background-color: #ffffff;
        border-left: 5px solid #93c572;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Custom CBAM Spatial Pooling Layer (Required to Load model3_best.keras) ---
class SpatialPool(layers.Layer):
    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return tf.concat([avg_pool, max_pool], axis=-1)

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
IMG_SIZE = (128, 128)
MODEL_PATH = "model3_best.keras"

@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SpatialPool": SpatialPool},
        compile=False
    )

def preprocess_image(pil_img: Image.Image):
    img_rgb = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return img_rgb, np.expand_dims(arr, axis=0)

def compute_gradcam(img_batch, model, last_conv_name="conv_4"):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch, training=False)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), predictions[0].numpy()

def overlay_gradcam(img_rgb: Image.Image, heatmap: np.ndarray, alpha: float = 0.45):
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis], IMG_SIZE
    ).numpy().squeeze()
    colored = cm.jet(heatmap_resized)[:, :, :3]
    base = np.asarray(img_rgb, dtype=np.float32) / 255.0
    blended = np.clip((1 - alpha) * base + alpha * colored, 0, 1)
    return blended

# --- Sidebar: Model Summary ---
with st.sidebar:
    st.header("Model 3 Overview")
    st.markdown("**Architecture:** 4-Block DCNN + CBAM Attention + GAP")
    st.markdown("**Tuning:** Bayesian Optimization (KerasTuner)")
    st.divider()
    st.markdown("**Test Set Performance (n = 1,600)**")
    st.markdown("- **Accuracy:** `88.62%`")
    st.markdown("- **Macro Precision:** `89.87%`")
    st.markdown("- **Macro Recall:** `88.62%`")
    st.markdown("- **Macro F1-Score:** `88.35%`")
    st.markdown("- **Parameters:** `446,053` (-90.3% vs Baseline)")
    st.divider()
    st.markdown("**Optimal Hyperparameters**")
    st.markdown("- Learning Rate: `0.00088`")
    st.markdown("- Dropout Rate: `0.2`")
    st.markdown("- L2 Decay: `6.6e-05`")
    st.markdown("- Dense Units: `128`")
    st.divider()
    st.caption("AAU MSc in Computer Science — COSC 6041 (Mahlet Workeneh)")

# --- Main UI ---
st.title("Brain Tumor MRI Classification")
st.caption(
    "Attention-Enhanced Deep Convolutional Neural Network (CBAM) with "
    "Bayesian Hyperparameter Optimization & Grad-CAM Explainability"
)

uploaded_file = st.file_uploader(
    "Upload a 2D Brain MRI scan (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    model = load_trained_model()
    pil_img = Image.open(uploaded_file)
    img_rgb, img_batch = preprocess_image(pil_img)

    with st.spinner("Running inference and generating Grad-CAM heatmap..."):
        heatmap, probs = compute_gradcam(img_batch, model, last_conv_name="conv_4")
        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0
        gradcam_img = overlay_gradcam(img_rgb, heatmap)

    st.markdown(
        f"""
        <div class="metric-box">
            <h3 style="margin:0;">Predicted Class: {pred_label}</h3>
            <p style="margin:0.25rem 0 0 0; font-size:1.05rem;">
                Confidence: <strong>{confidence:.2f}%</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([1, 1, 1.3])
    with col1:
        st.subheader("Input MRI Scan")
        st.image(img_rgb, use_container_width=True)

    with col2:
        st.subheader("Grad-CAM Attention Map")
        st.image(gradcam_img, use_container_width=True)

    with col3:
        st.subheader("Class Probabilities")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        colors = ["#4a6b38" if i == pred_idx else "#b8d8a3" for i in range(len(CLASS_NAMES))]
        bars = ax.barh(CLASS_NAMES, probs * 100.0, color=colors)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Confidence (%)")
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, p in zip(bars, probs * 100.0):
            ax.text(p + 1.5, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    st.info(
        "Research Disclaimer: This application is an academic MSc prototype "
        "for educational demonstration and is not intended for clinical diagnosis."
    )
else:
    st.info("Upload a Brain MRI image above to view the predicted tumor class, confidence scores, and Grad-CAM focus map.")
