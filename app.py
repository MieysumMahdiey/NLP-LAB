import joblib, re, string
import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for p in ["punkt_tab", "stopwords", "wordnet"]:
    nltk.download(p, quiet=True)
vectorizer, model = joblib.load("model.joblib")
stop_words = stopwords.words("english")
lemmatizer = WordNetLemmatizer()

def preprocess(t):
    t = t.lower()
    t = t.translate(str.maketrans("", "", string.punctuation))
    t = re.sub(r"[^a-z ]", " ", t)
    words = word_tokenize(t)
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

st.title("News Classifier")
text = st.text_area("Enter news text")

if st.button("Predict") and text:
    vector = vectorizer.transform([preprocess(text)])
    st.success(model.predict(vector)[0])
