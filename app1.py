import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# ---------------------------
# Load trained model
# ---------------------------
model = load_model("fromodel.h5")

# Class labels (must match your dataset classes exactly)
class_names = [
    'air hockey', 'ampute football', 'archery', 'arm wrestling', 'axe throwing',
    'balance beam', 'barell racing', 'baseball', 'basketball', 'baton twirling',
    'bike polo', 'billiards', 'bmx', 'bobsled', 'bowling', 'boxing', 'bull riding',
    'bungee jumping', 'canoe slamon', 'cheerleading', 'chuckwagon racing',
    'cricket', 'croquet', 'curling', 'disc golf', 'fencing', 'field hockey',
    'figure skating men', 'figure skating pairs', 'figure skating women',
    'fly fishing', 'football', 'formula 1 racing', 'frisbee', 'gaga',
    'giant slalom', 'golf', 'hammer throw', 'hang gliding', 'harness racing',
    'high jump', 'hockey', 'horse jumping', 'horse racing', 'horseshoe pitching',
    'hurdles', 'hydroplane racing', 'ice climbing', 'ice yachting', 'jai alai',
    'javelin', 'jousting', 'judo', 'lacrosse', 'log rolling', 'luge',
    'motorcycle racing', 'mushing', 'nascar racing', 'olympic wrestling',
    'parallel bar', 'pole climbing', 'pole dancing', 'pole vault', 'polo',
    'pommel horse', 'rings', 'rock climbing', 'roller derby',
    'rollerblade racing', 'rowing', 'rugby', 'sailboat racing', 'shot put',
    'shuffleboard', 'sidecar racing', 'ski jumping', 'sky surfing', 'skydiving',
    'snow boarding', 'snowmobile racing', 'speed skating', 'steer wrestling',
    'sumo wrestling', 'surfing', 'swimming', 'table tennis', 'tennis',
    'track bicycle', 'trapeze', 'tug of war', 'ultimate', 'uneven bars',
    'volleyball', 'water cycling', 'water polo', 'weightlifting',
    'wheelchair basketball', 'wheelchair racing', 'wingsuit flying'
]

IMG_SIZE = (224, 224)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="🏆 Sports Classifier", page_icon="🏆", layout="centered")

st.markdown(
    """
    # 🏆 Sports Image Classification (100 Classes)
    Upload a sports image and let the model predict the sport.
    """
)

uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_pil = Image.open(uploaded_file).convert("RGB")
    st.image(image_pil, caption="🖼️ Uploaded Image", use_column_width=True)

    # Preprocess
    img = image_pil.resize(IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array)[0]
    top_idx = np.argmax(preds)
    confidence = preds[top_idx]

    st.success(f"🏅 Predicted: **{class_names[top_idx]}** ({confidence:.2%})")

    # Show top 5 predictions
    st.subheader("🔝 Top 5 Predictions")
    top_indices = preds.argsort()[-5:][::-1]
    for i in top_indices:
        st.write(f"{class_names[i]} — {preds[i]:.2%}")
else:
    st.info("👈 Please upload an image file to start.")
