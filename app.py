# =========================================
# BRAIN TUMOR DETECTION — STREAMLIT
# =========================================

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------------- CONFIG ----------------
IMG_SIZE = (299, 299)   # Xception standard
MODEL_PATH = "brain_tumor_xception_model.h5"

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f9fafc;
}
h1 {
    color: #2c2c2c;
}
.stButton > button {
    background-color: #1976d2;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-size: 16px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🧠 Brain Tumor Detection System")
st.caption("AI-powered MRI image classification using Xception")

st.divider()

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📤 Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded MRI Image",
        width="stretch"
    )

    st.markdown("### 🔍 Analysis")

    if st.button("🔬 Predict Brain Tumor"):
        with st.spinner("Analyzing image… Please wait"):
            try:
                # -------- PREPROCESS IMAGE --------
                img = np.array(image)
                img = cv2.resize(img, IMG_SIZE)
                img = img.astype(np.float32) / 255.0
                img = np.expand_dims(img, axis=0)

                # -------- PREDICTION --------
                preds = model.predict(img, verbose=0)[0]
                idx = int(np.argmax(preds))
                confidence = float(preds[idx]) * 100

                # -------- OUTPUT --------
                st.success(f"🧠 Prediction: **{CLASS_NAMES[idx]}**")
                st.progress(int(confidence))
                st.info(f"Confidence: **{confidence:.2f}%**")

                # -------- ALL CLASS PROBABILITIES --------
                with st.expander("📊 View all class probabilities"):
                    for i, cls in enumerate(CLASS_NAMES):
                        st.write(f"{cls}: {preds[i] * 100:.2f}%")

            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")

st.divider()
st.caption("⚠️ For research and educational purposes only")
