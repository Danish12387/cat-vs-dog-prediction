import streamlit as st
import numpy as np
from tensorflow import keras
from PIL import Image, ImageOps

MODEL_PATH = "model.keras"
@st.cache_resource
def load_model():
    model = keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

def preprocess_image(img):
    img = img.resize((180, 180))
    img_array = keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

st.title("🧠 Cat V/S Dog Prediction")
st.write("Upload an image of a cat or dog and the model will predict it.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)
    
    if st.button("Predict"):
        x = preprocess_image(img)
        pred = model.predict(x)
        confidence = pred[0][0]
        confidence_pct = confidence * 100

        if confidence > 0.5:
            st.subheader(f"Prediction: **Dog 🐶**")
            st.write(f"Confidence: {confidence_pct:.2f}%")
        else:
            st.subheader(f"Prediction: **Cat 🐱**")
            st.write(f"Confidence: {100 - confidence_pct:.2f}%")