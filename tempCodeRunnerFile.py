import streamlit as st
import pickle
import numpy as np
from text_preprocess import clean_text

# Load model, vectorizer, labels
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf.pkl", "rb"))
labels = pickle.load(open("labels.pkl", "rb"))

# Emojis for each emotion
EMOJI = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😱",
    "surprise": "😮",
    "love": "❤️",
    "neutral": "🙂"
}

# Streamlit UI
st.title("Emotion Detection from Text 🤖❤️")
st.write("Type a sentence below to detect its emotion:")

text = st.text_area("Your text:")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text!")
    else:
        clean = clean_text(text)
        vec = vectorizer.transform([clean])
        proba = model.predict_proba(vec)[0]
        pred_class = np.argmax(proba)

        emotion = labels[pred_class]
        st.subheader(f"Prediction: {EMOJI.get(emotion, '')} {emotion.capitalize()}")
