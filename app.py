"""Web app. Run: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODELS = Path(__file__).parent / "models"
SIZE = 224


@st.cache_resource
def load():
    classes = json.loads((MODELS / "classes.json").read_text())
    return classes, (MODELS / "model.tflite").read_bytes()


def predict(content, image):
    interpreter = tf.lite.Interpreter(model_content=content)
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], image[None])
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]


def pretty(name):
    plant, disease = name.split("___")
    return f"{plant.replace('_', ' ')}: {disease.replace('_', ' ').strip()}"


st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.write("Upload a clear photo of a single leaf.")

if not (MODELS / "model.tflite").exists():
    st.error("Model not found. Train and convert it first (see README).")
    st.stop()

classes, content = load()
file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])
if file:
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image = np.array(photo.resize((SIZE, SIZE)), dtype=np.float32)
    probs = predict(content, image)
    top = probs.argsort()[::-1][:3]

    st.image(photo, width=350)
    st.subheader(pretty(classes[top[0]]))
    if probs[top[0]] < 0.5:
        st.warning("The model is not sure. Try a closer, well-lit photo.")
    for i in top:
        st.progress(float(probs[i]), text=f"{pretty(classes[i])} ({probs[i]:.1%})")
    st.caption("A student project. Not a replacement for advice from an agriculture expert.")
