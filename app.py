import streamlit as st
import pickle

# Load the saved model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Fake News Detection")
user_input = st.text_area("Enter news text")

if st.button("Predict"):
    transformed_input = vectorizer.transform([user_input])
    prediction = model.predict(transformed_input)
    result = "Fake News" if prediction[0]==0 else "Real News"
    st.success(f"The news is: {result}")
