# import pandas as pd 
# import pickle as pk
# from sklearn.feature_extraction.text import TfidfVectorizer
# import streamlit as st

# model = pk.load(open('model1.lr', 'rb'))
# review = st.text_input('Enter Movie Review')

# if st.button('Predict'):
#   True


# import pandas as pd
# import pickle as pk
# from sklearn.feature_extraction.text import TfidfVectorizer
# import streamlit as st

# # Load the trained model and the vectorizer
# # IMPORTANT: Ensure both files are in the same directory as your app.py
# try:
#     model = pk.load(open('model1.ll', 'rb'))
#     tfidf_vectorizer = pk.load(open('tfidf_vectorizer.pkl', 'rb'))
# except FileNotFoundError:
#     st.error("Model or vectorizer file not found. Make sure 'model1.LR' and 'tfidf_vectorizer.pkl' are in the correct directory.")
#     st.stop()

# import pandas as pd
# import joblib
# import streamlit as st
# import os
# from nltk.corpus import stopwords
# import nltk

# # Download stopwords if not already downloaded
# try:
#     stopwords.words('english')
# except:
#     nltk.download('stopwords')

# # Clean review function (same as training)
# def clean_review(review):
#     str = ' '.join(word for word in review.split() if word.lower() not in stopwords.words('english'))
#     return str

# # Debug file existence
# st.write("Current directory:", os.getcwd())
# st.write("Files available:", os.listdir('.'))

# # Load the trained model and vectorizer using joblib
# try:
#     model = joblib.load('model1.joblib')
#     tfidf_vectorizer = joblib.load('tfidf_vectorizer.joblib')
#     st.success("Models loaded successfully!")
# except FileNotFoundError as e:
#     st.error(f"Model or vectorizer file not found: {e}")
#     st.error("Please ensure both 'model1.joblib' and 'tfidf_vectorizer.joblib' are in the same directory as app.py")
#     st.stop()

# # Streamlit App Interface
# st.title("Movie Review Sentiment Analysis")

# review = st.text_input('Enter a Movie Review:')

# if review:
#     # Clean the review (same preprocessing as training)
#     cleaned_review = clean_review(review)
    
#     # Transform using the loaded vectorizer
#     review_vector = tfidf_vectorizer.transform([cleaned_review]).toarray()
    
#     # Make prediction
#     prediction = model.predict(review_vector)[0]
    
#     # Display result
#     if prediction == 1:
#         st.success("Positive Review! 😊")
#     else:
#         st.error("Negative Review! 😞")


import pandas as pd
import joblib
import streamlit as st
import os
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already downloaded
try:
    stopwords.words('english')
except:
    nltk.download('stopwords')

# Clean review function (same as training)
def clean_review(review):
    str = ' '.join(word for word in review.split() if word.lower() not in stopwords.words('english'))
    return str



# Load the trained model and vectorizer using joblib
try:
    model = joblib.load('model1.joblib')
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.joblib')
    st.success("Models loaded successfully!")
except FileNotFoundError as e:
    st.error(f"Model or vectorizer file not found: {e}")
    st.error("Please ensure both 'model1.joblib' and 'tfidf_vectorizer.joblib' are in the same directory as app.py")
    st.stop()

# Streamlit App Interface
st.title("Movie Review Sentiment Analysis")

review = st.text_input('Enter a Movie Review:')

if review:
    # Clean the review (same preprocessing as training)
    cleaned_review = clean_review(review)
    
    # Transform using the loaded vectorizer
    review_vector = tfidf_vectorizer.transform([cleaned_review]).toarray()
    
    # Make prediction
    prediction = model.predict(review_vector)[0]
    
    # Display result
    if prediction == 1:
        st.success("Positive Review! 😊")
    else:
        st.error("Negative Review! 😞")