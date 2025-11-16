import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model("HelioSenseAI_MobileNetV2.h5")
labels = ["clean", "dust", "crack", "hotspot"]

st.title("HelioSense AI — Solar Panel Condition Detector")

uploaded_file = st.file_uploader("Upload a solar panel image", type=["jpg","png","jpeg"])
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img_resized = img.resize((224,224))
    img_array = np.expand_dims(np.array(img_resized)/255.0, axis=0)

    preds = model.predict(img_array)[0]
    st.write("### Prediction:", labels[np.argmax(preds)])
    st.write("Confidence:", preds[np.argmax(preds)] * 100)
