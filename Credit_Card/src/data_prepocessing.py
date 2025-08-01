import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import string

class DataPreprocessor:
    def __init__(self):
        # Download required NLTK data
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except Exception as e:
            print(f"Error downloading NLTK data: {e}")
        
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tokenize and lemmatize text"""
        try:
            tokens = word_tokenize(text)
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                     if token not in self.stop_words and len(token) > 2]
            return ' '.join(tokens)
        except Exception as e:
            print(f"Error in tokenization: {e}")
            return text
    
    def preprocess_dataset(self, df, text_column='review', label_column='sentiment'):
        """Preprocess entire dataset"""
        df_clean = df.copy()
        
        # Clean text
        print("Cleaning text...")
        df_clean['cleaned_text'] = df_clean[text_column].apply(self.clean_text)
        
        # Tokenize and lemmatize
        print("Tokenizing and lemmatizing...")
        df_clean['processed_text'] = df_clean['cleaned_text'].apply(self.tokenize_and_lemmatize)
        
        # Encode labels
        label_mapping = {'positive': 1, 'negative': 0, 'neutral': 2}
        df_clean['label'] = df_clean[label_column].map(label_mapping)
        
        # Remove empty texts
        df_clean = df_clean[df_clean['processed_text'].str.len() > 0]
        
        print(f"Preprocessing complete. Dataset shape: {df_clean.shape}")
        return df_clean
    
    def get_sentiment_polarity(self, text):
        """Get sentiment polarity using TextBlob"""
        blob = TextBlob(text)
        return blob.sentiment.polarity