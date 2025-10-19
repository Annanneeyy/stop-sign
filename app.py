# app.py

import os
import io
import streamlit as st
from PIL import Image
from ultralytics import YOLO

try:
    import gdown
except Exception:
    gdown = None

# Page setup + minimal design
st.set_page_config(page_title="Stop Sign Detection", page_icon="🚦", layout="centered")
st.markdown("""
    <style>
    body { background-color: #f9fafc; }
    .main { background-color: white; padding: 1.6rem; border-radius:12px; box-shadow:0 6px 18px rgba(0,0,0,0.06); }
    h1 { text-align:center; color:#e63946; }
    .stButton>button { background-color:#e63946; color:white; border-radius:8px; padding:0.5rem 1rem; font-weight:600; }
    </style>
""", unsafe_allow_html=True)

st.title("🚦 Stop Sign Detection")
st.write("Upload an image. The app uses your trained model to detect stop signs.")

# Model download config
MODEL_PATH = "best.pt"
GOOGLE_DRIVE_FILE_ID = "1iR3MuZJAhkX9RCkAkmOvuMTLIHjqF87F"
GDRIVE_URL = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"

def download_model_from_gdrive(url: str, out: str):
    if not gdown:
        st.error("gdown not installed. Add 'gdown' to requirements.txt.")
        return False
    try:
        st.info("Downloading model from Google Drive (this may take time)...")
        gdown.download(url, out, quiet=False)
        st.success("Model download complete.")
        return True
    except Exception as e:
        st.error(f"Failed to download model: {e}")
        return False

# If model file doesn't exist locally, attempt download
if not os.path.exists(MODEL_PATH):
    download_model_from_gdrive(GDRIVE_URL, MODEL_PATH)

@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at: {path}")
    model = YOLO(path)
    return model

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Upload & detection
uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg","jpeg","png"])
if uploaded:
    image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    with st.spinner("🔍 Detecting..."):
        results = model(image)

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        plotted = results[0].plot()
        st.markdown("### ✅ Detection Results")
        for i, box in enumerate(results[0].boxes):
            try:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
            except Exception:
                cls_id = int(box.cls)
                conf = float(box.conf)
            cls_name = model.names.get(cls_id, str(cls_id))
            st.write(f"**{i+1}.** {cls_name} — Confidence: `{conf:.2f}`")
        st.image(plotted, caption="Model Output", use_container_width=True)
    else:
        st.warning("⚠️ No objects detected.")
else:
    st.info("👆 Please upload an image to start detection.")
