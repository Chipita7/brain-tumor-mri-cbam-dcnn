import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# --- Page Config ---
st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Complete Light Pistachio Clinical Theme (Overrides Dark Mode) ---
st.markdown("""
<style>
    /* Global Light Background & Crisp Dark Text */
    .stApp {
        background-color: #f4f8ef !important;
        color: #1c2b17 !important;
    }
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp div {
        color: #1c2b17;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #e8f1e0 !important;
        border-right: 1px solid #cce0bc;
    }
    section[data-testid="stSidebar"] * {
        color: #1f3318 !important;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #2b4720 0%, #4a6b38 60%, #759e58 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(43, 71, 32, 0.16);
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.18);
        color: #ffffff !important;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        color: #e7f3de !important;
        font-size: 1rem;
        margin: 0;
    }

    /* KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #d7e6cb;
        border-top: 4px solid #759e58;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(43, 71, 32, 0.05);
        text-align: left;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #5b7251 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #2b4720 !important;
        margin: 0;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #6b8062 !important;
        margin-top: 0.15rem;
    }

    /* File Uploader (Override Dark Box) */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 2px dashed #82ab65 !important;
        border-radius: 14px !important;
        padding: 1.25rem !important;
    }
    section[data-testid="stFileUploaderDropzone"] * {
        color: #2b4720 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #4a6b38 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* Prediction Result Card */
    .result-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        border-left: 6px solid #4a6b38;
        box-shadow: 0 4px 14px rgba(43, 71, 32, 0.08);
        margin: 1.2rem 0;
    }
    .result-card-alert {
        border-left-color: #c86432;
    }
    .panel-card {
        background: #ffffff;
        border: 1px solid #d7e6cb;
        border-radius: 14px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(43, 71, 32, 0.04);
    }
    .info-banner {
        background-color: #eaf3e2;
        border: 1px solid #c5dcb3;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        color: #28421e !important;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Custom CBAM Spatial Pooling Layer ---
class SpatialPool(layers.Layer):
    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return tf.concat([avg_pool, max_pool], axis=-1)

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_INFO = {
    "Glioma": "Tumor originating in glial cells of the brain or spine; typically shows irregular margins on MRI.",
    "Meningioma": "Tumor arising from the meninges surrounding the brain; usually well-circumscribed.",
    "No Tumor": "No pathological tumor mass detected in the provided 2D MRI slice.",
    "Pituitary": "Tumor located near the pituitary gland at the base of the brain."
}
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
    return np.clip((1 - alpha) * base + alpha * colored, 0, 1)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🧠 Model 3 Specifications")
    st.markdown("**Backbone:** 4-Block DCNN (32→256)")
    st.markdown("**Attention:** CBAM (Channel + Spatial)")
    st.markdown("**Pooling:** Global Average Pooling")
    st.markdown("**Tuning:** Bayesian Optimization")
    st.divider()

    st.markdown("### ⚙️ Optimal Hyperparameters")
    st.markdown("- **Learning Rate:** `0.00088`")
    st.markdown("- **Dropout Rate:** `0.20`")
    st.markdown("- **L2 Decay:** `6.6 × 10⁻⁵`")
    st.markdown("- **Dense Units:** `128`")
    st.divider()

    st.markdown("### 🎛️ Visualization Control")
    heatmap_alpha = st.slider("Grad-CAM Overlay Opacity", 0.15, 0.75, 0.45, 0.05)
    st.divider()
    st.caption("**Addis Ababa University**")
    st.caption("MSc in Computer Science (COSC 6041)")
    st.caption("Prepared by Mahlet Workeneh")

# --- Hero Header ---
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">COSC 6041 • MSc Machine Learning Project</div>
    <div class="hero-title">Brain Tumor MRI Classification</div>
    <div class="hero-subtitle">
        Attention-Enhanced Deep Convolutional Neural Network (CBAM) with Bayesian Hyperparameter Optimization &amp; Grad-CAM Explainability
    </div>
</div>
""", unsafe_allow_html=True)

# --- Top KPI Strip ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Test Accuracy</div><div class="kpi-value">88.62%</div><div class="kpi-sub">+2.24% vs Baseline DCNN</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Macro Precision</div><div class="kpi-value">89.87%</div><div class="kpi-sub">F1-Score: 88.35%</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Model Size</div><div class="kpi-value">446,053</div><div class="kpi-sub">-90.27% fewer params</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown('<div class="kpi-card"><div class="kpi-label">Inference Speed</div><div class="kpi-value">1.04 ms</div><div class="kpi-sub">958.6 images / sec</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- Upload Section ---
st.markdown("#### Upload Brain MRI Scan")
uploaded_file = st.file_uploader(
    "Drag and drop a 2D Brain MRI slice (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    model = load_trained_model()
    pil_img = Image.open(uploaded_file)
    img_rgb, img_batch = preprocess_image(pil_img)

    with st.spinner("Analyzing MRI scan and computing CBAM Grad-CAM heatmap..."):
        heatmap, probs = compute_gradcam(img_batch, model, last_conv_name="conv_4")
        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0
        gradcam_img = overlay_gradcam(img_rgb, heatmap, alpha=heatmap_alpha)

    card_class = "result-card" if pred_label == "No Tumor" else "result-card result-card-alert"
    st.markdown(f"""
    <div class="{card_class}">
        <div style="font-size:0.82rem; font-weight:600; text-transform:uppercase; color:#5b7251; letter-spacing:0.05em;">
            Diagnostic Prediction
        </div>
        <div style="font-size:1.75rem; font-weight:700; color:#1c2b17; margin:0.15rem 0;">
            {pred_label} &nbsp; <span style="font-size:1.1rem; color:#4a6b38;">({confidence:.2f}% confidence)</span>
        </div>
        <div style="font-size:0.92rem; color:#46593f;">
            {CLASS_INFO[pred_label]}
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 1.35])
    with c1:
        st.markdown("**Original MRI Scan**")
        st.image(img_rgb, use_container_width=True)
    with c2:
        st.markdown("**Grad-CAM Spatial Focus**")
        st.image(gradcam_img, use_container_width=True)
    with c3:
        st.markdown("**Class Probability Distribution**")
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        colors = ["#4a6b38" if i == pred_idx else "#cde0be" for i in range(len(CLASS_NAMES))]
        bars = ax.barh(CLASS_NAMES, probs * 100.0, color=colors, height=0.58)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Confidence (%)", color="#2b4720", fontsize=9)
        ax.tick_params(colors="#1c2b17", labelsize=9)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cce0bc")
        ax.spines["bottom"].set_color("#cce0bc")
        for bar, p in zip(bars, probs * 100.0):
            ax.text(p + 1.8, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9, fontweight="bold", color="#2b4720")
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("""
    <div class="info-banner" style="margin-top:1rem;">
        <strong>Academic Disclaimer:</strong> This application is an MSc research prototype developed for COSC 6041 at Addis Ababa University and is not intended for clinical medical diagnosis.
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="info-banner">
        Upload a 2D Brain MRI scan above (e.g., from the Kaggle Brain Tumor MRI test set) to view the predicted class, confidence distribution, and Grad-CAM attention heatmap.
    </div>
    """, unsafe_allow_html=True)
