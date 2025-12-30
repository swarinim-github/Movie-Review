import os
import re
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# ---------------- SAFE START ----------------
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review to classify it as positive or negative.")

# ---------------- LOAD WORD INDEX ----------------
@st.cache_resource
def load_word_index():
    return imdb.get_word_index()

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_sentiment_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, "simple_rnn_imdb.h5")
    return load_model(model_path)

try:
    word_index = load_word_index()
    model = load_sentiment_model()
    st.success("Model loaded successfully")
except Exception as e:
    st.error("Failed to load resources")
    st.exception(e)
    st.stop()

# ---------------- PREPROCESS ----------------
def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z ]", "", text.lower())
    words = text.split()
    encoded = [word_index.get(word, 2) for word in words]  # OOV = 2
    padded = sequence.pad_sequences([encoded], maxlen=500)
    return padded

# ---------------- UI ----------------
user_input = st.text_area("Movie Review")

if st.button("Classify"):
    if user_input.strip() == "":
        st.warning("Please enter a movie review.")
    else:
        processed_input = preprocess_text(user_input)
        prediction = model.predict(processed_input)

        sentiment = "Positive 😀" if prediction[0][0] > 0.5 else "Negative 😞"
        st.subheader(f"Sentiment: {sentiment}")
        st.write(f"Prediction Score: {prediction[0][0]:.4f}")
