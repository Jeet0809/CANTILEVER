from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

class SVMModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def train(self, X_train, y_train, tune_hyperparameters=True):
        """Train SVM model with optional hyperparameter tuning"""
        print("Training SVM model...")
        
        # Convert sparse matrix to dense if needed
        if hasattr(X_train, 'toarray'):
            X_train = X_train.toarray()
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if tune_hyperparameters:
            print("Performing hyperparameter tuning...")
            # Define parameter grid
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            
            # Grid search with cross-validation
            self.model = GridSearchCV(
                SVC(random_state=42),
                param_grid,
                cv=3,  # Reduced for faster training
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
        else:
            self.model = SVC(kernel='rbf', C=1, gamma='scale', random_state=42)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_fitted = True
        
        if tune_hyperparameters:
            print(f"Best parameters: {self.model.best_params_}")
            print(f"Best CV score: {self.model.best_score_:.4f}")
        
        print("SVM training completed!")
        return self.model
    
    def predict(self, X_test):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        # Convert sparse matrix to dense if needed
        if hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        X_test_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_test_scaled)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        # Convert sparse matrix to dense if needed
        if hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        X_test_scaled = self.scaler.transform(X_test)
        
        # Check if model supports probability prediction
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_test_scaled)
        else:
            # Use decision function as alternative
            decision_scores = self.model.decision_function(X_test_scaled)
            return decision_scores
    
    def save_model(self, filepath):
        """Save trained model"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.is_fitted = model_data.get('is_fitted', True)
        print(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, feature_names=None, top_k=20):
        """Get feature importance for linear SVM"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        # Only works for linear kernel
        if hasattr(self.model, 'coef_'):
            coef = self.model.coef_[0] if len(self.model.coef_.shape) > 1 else self.model.coef_
            
            if feature_names is not None:
                feature_importance = list(zip(feature_names, coef))
                feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
                return feature_importance[:top_k]
            else:
                return coef
        else:
            print("Feature importance only available for linear kernels")
            return None