import streamlit as st
import joblib
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Financial Complaint Classifier",
    page_icon="🏦",
    layout="centered"
)

# -------------------------
# Load Model
# -------------------------
model = joblib.load("financial_complaint_classifier.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# -------------------------
# Text Preprocessing
# -------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -------------------------
# Title
# -------------------------
st.title("🏦 Financial Complaint Classifier")

st.markdown(
"""
Automatically classify financial complaints into the correct product category using
**Natural Language Processing (NLP)** and **Machine Learning**.
"""
)

# -------------------------
# Input
# -------------------------
complaint = st.text_area(
    "Enter Customer Complaint",
    height=250,
    placeholder="Type a financial complaint here..."
)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Category"):

    if complaint.strip() == "":
        st.warning("Please enter a complaint.")
    else:

        cleaned = clean_text(complaint)

        vector = tfidf.transform([cleaned])

        prediction = model.predict(vector)[0]

        st.success("Prediction Completed Successfully!")

        st.subheader("Predicted Product Category")

        st.info(prediction)

# -------------------------
# Footer
# -------------------------
st.markdown("---")

st.markdown(
"""
### About This Project

This application predicts the financial product category from a customer's complaint.

**Machine Learning Model:** Logistic Regression

**Vectorizer:** TF-IDF

**Domain:** Financial Services

**Developer:** Garuku Vamsi
"""
)