import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from feature_extraction import FeatureExtractor
from models.svm_model import SVMModel
from models.neural_network import NeuralNetworkModel
from evaluation import ModelEvaluator

class SentimentAnalysisSystem:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.evaluator = ModelEvaluator()
        self.models = {}
    
    def load_data(self, file_path):
        """Load dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Dataset loaded successfully! Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None
    
    def create_sample_data(self):
        """Create sample dataset for demonstration"""
        sample_reviews = [
            "This movie was absolutely fantastic! I loved every minute of it.",
            "Terrible movie, waste of time and money. Would not recommend.",
            "The movie was okay, nothing special but not bad either.",
            "Amazing cinematography and brilliant acting. A masterpiece!",
            "Boring plot and poor character development. Very disappointed.",
            "Decent movie with some good moments and some weak points.",
            "Outstanding performance by the lead actor. Highly recommended!",
            "Confusing storyline and unclear ending. Not worth watching.",
            "Average movie, has its moments but overall just okay.",
            "Incredible special effects and engaging story. Must watch!"
        ]
        
        sample_sentiments = [
            "positive", "negative", "neutral", "positive", "negative",
            "neutral", "positive", "negative", "neutral", "positive"
        ]
        
        # Extend dataset for better training
        extended_reviews = sample_reviews * 50  # 500 samples
        extended_sentiments = sample_sentiments * 50
        
        df = pd.DataFrame({
            'review': extended_reviews,
            'sentiment': extended_sentiments
        })
        
        return df
    
    def run_complete_analysis(self, df):
        """Run complete sentiment analysis pipeline"""
        print("Starting Sentiment Analysis Pipeline...")
        
        # 1. Data Preprocessing
        print("\n1. Preprocessing data...")
        df_processed = self.preprocessor.preprocess_dataset(df)
        print(f"Processed dataset shape: {df_processed.shape}")
        
        # 2. Feature Extraction
        print("\n2. Extracting features...")
        X_tfidf = self.feature_extractor.extract_tfidf_features(df_processed['processed_text'])
        y = df_processed['label'].values
        
        # 3. Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        # 4. Train SVM Model
        print("\n3. Training SVM model...")
        svm_model = SVMModel()
        svm_model.train(X_train, y_train, tune_hyperparameters=False)
        svm_predictions = svm_model.predict(X_test)
        self.models['SVM'] = svm_model
        
        # 5. Train Neural Network
        print("\n4. Training Neural Network...")
        # Convert sparse matrix to dense for neural network
        X_train_dense = X_train.toarray()
        X_test_dense = X_test.toarray()
        
        nn_model = NeuralNetworkModel(input_dim=X_train_dense.shape[1])
        nn_model.build_model(hidden_layers=[256, 128, 64])
        nn_model.train(X_train_dense, y_train, epochs=50, batch_size=16)
        nn_predictions = nn_model.predict(X_test_dense)
        self.models['Neural Network'] = nn_model
        
        # 6. Evaluate Models
        print("\n5. Evaluating models...")
        svm_metrics = self.evaluator.evaluate_model(y_test, svm_predictions, "SVM")
        nn_metrics = self.evaluator.evaluate_model(y_test, nn_predictions, "Neural Network")
        
        # 7. Visualizations
        print("\n6. Generating visualizations...")
        self.evaluator.plot_confusion_matrix(y_test, svm_predictions, title="SVM Confusion Matrix")
        self.evaluator.plot_confusion_matrix(y_test, nn_predictions, title="Neural Network Confusion Matrix")
        self.evaluator.compare_models()
        
        return {
            'svm_model': svm_model,
            'nn_model': nn_model,
            'svm_metrics': svm_metrics,
            'nn_metrics': nn_metrics
        }
    
    def predict_sentiment(self, text, model_type='svm'):
        """Predict sentiment for new text"""
        # Preprocess text
        cleaned_text = self.preprocessor.clean_text(text)
        processed_text = self.preprocessor.tokenize_and_lemmatize(cleaned_text)
        
        # Extract features
        features = self.feature_extractor.extract_tfidf_features([processed_text], fit=False)
        
        # Predict
        if model_type.lower() == 'svm' and 'SVM' in self.models:
            prediction = self.models['SVM'].predict(features)[0]
        elif model_type.lower() == 'nn' and 'Neural Network' in self.models:
            features_dense = features.toarray()
            prediction = self.models['Neural Network'].predict(features_dense)[0]
        else:
            return "Model not available"
        
        # Convert prediction to sentiment
        sentiment_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
        return sentiment_map.get(prediction, 'Unknown')

def main():
    # Initialize system
    system = SentimentAnalysisSystem()
    
    # Create or load data
    print("Creating sample dataset...")
    df = system.create_sample_data()
    
    # Run complete analysis
    results = system.run_complete_analysis(df)
    
    # Test prediction on new text
    print("\n7. Testing prediction on new text...")
    test_texts = [
        "This movie is absolutely amazing!",
        "Worst movie I've ever seen.",
        "The movie was okay, nothing special."
    ]
    
    for text in test_texts:
        svm_pred = system.predict_sentiment(text, 'svm')
        nn_pred = system.predict_sentiment(text, 'nn')
        print(f"Text: '{text}'")
        print(f"SVM Prediction: {svm_pred}")
        print(f"NN Prediction: {nn_pred}")
        print("-" * 50)

if __name__ == "__main__":
    main()