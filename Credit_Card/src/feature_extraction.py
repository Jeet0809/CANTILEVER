from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
import numpy as np

class FeatureExtractor:
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.svd = None
    
    def extract_tfidf_features(self, texts, fit=True):
        """Extract TF-IDF features"""
        if fit:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words='english',
                lowercase=True,
                min_df=2,
                max_df=0.8
            )
            features = self.tfidf_vectorizer.fit_transform(texts)
            print(f"TF-IDF features shape: {features.shape}")
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted yet")
            features = self.tfidf_vectorizer.transform(texts)
        
        return features
    
    def extract_count_features(self, texts, fit=True):
        """Extract count-based features"""
        if fit:
            self.count_vectorizer = CountVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words='english',
                lowercase=True,
                min_df=2,
                max_df=0.8
            )
            features = self.count_vectorizer.fit_transform(texts)
        else:
            if self.count_vectorizer is None:
                raise ValueError("Count vectorizer not fitted yet")
            features = self.count_vectorizer.transform(texts)
        
        return features
    
    def apply_dimensionality_reduction(self, features, n_components=300, fit=True):
        """Apply SVD for dimensionality reduction"""
        if fit:
            self.svd = TruncatedSVD(n_components=n_components, random_state=42)
            reduced_features = self.svd.fit_transform(features)
        else:
            if self.svd is None:
                raise ValueError("SVD not fitted yet")
            reduced_features = self.svd.transform(features)
        
        return reduced_features
    
    def extract_statistical_features(self, texts):
        """Extract statistical features from text"""
        features = []
        for text in texts:
            text_features = {
                'length': len(text),
                'word_count': len(text.split()),
                'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
                'exclamation_count': text.count('!'),
                'question_count': text.count('?'),
                'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0
            }
            features.append(list(text_features.values()))
        
        return np.array(features)