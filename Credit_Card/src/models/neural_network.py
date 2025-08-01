import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import LabelEncoder
import numpy as np

class NeuralNetworkModel:
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        
    def build_model(self, hidden_layers=[256, 128, 64], dropout_rate=0.3):
        """Build neural network architecture"""
        print("Building neural network architecture...")
        
        self.model = Sequential()
        
        # Input layer
        self.model.add(Dense(hidden_layers[0], activation='relu', input_dim=self.input_dim))
        self.model.add(BatchNormalization())
        self.model.add(Dropout(dropout_rate))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            self.model.add(Dense(units, activation='relu'))
            self.model.add(BatchNormalization())
            self.model.add(Dropout(dropout_rate))
        
        # Output layer
        if self.num_classes == 2:
            self.model.add(Dense(1, activation='sigmoid'))
            loss = 'binary_crossentropy'
        else:
            self.model.add(Dense(self.num_classes, activation='softmax'))
            loss = 'sparse_categorical_crossentropy'
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=loss,
            metrics=['accuracy']
        )
        
        print("Model architecture:")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
        """Train neural network"""
        print("Training neural network...")
        
        # Prepare callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=5, verbose=1)
        ]
        
        # Prepare validation data
        validation_data = (X_val, y_val) if X_val is not None else None
        
        # If no validation data provided, use 20% of training data
        if validation_data is None:
            val_split = 0.2
        else:
            val_split = 0.0
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            validation_split=val_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_fitted = True
        print("Neural network training completed!")
        
        return history
    
    def predict(self, X_test):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        predictions = self.model.predict(X_test, verbose=0)
        
        if self.num_classes == 2:
            return (predictions > 0.5).astype(int).flatten()
        else:
            return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        return self.model.predict(X_test, verbose=0)
    
    def save_model(self, filepath):
        """Save trained model"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = tf.keras.models.load_model(filepath)
        self.is_fitted = True
        print(f"Model loaded from {filepath}")
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")
        
        return loss, accuracy