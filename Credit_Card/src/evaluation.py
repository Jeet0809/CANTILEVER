from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def evaluate_model(self, y_true, y_pred, model_name="Model"):
        """Comprehensive model evaluation"""
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
        
        # Store metrics
        self.metrics[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        # Print results
        print(f"\n{model_name} Evaluation Results:")
        print("=" * 40)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print("=" * 40)
        
        return self.metrics[model_name]
    
    def plot_confusion_matrix(self, y_true, y_pred, labels=['Negative', 'Positive', 'Neutral'], title="Confusion Matrix"):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.show()
        
        return cm
    
    def compare_models(self):
        """Compare multiple models"""
        if not self.metrics:
            print("No models evaluated yet!")
            return None
        
        # Create comparison DataFrame
        df = pd.DataFrame(self.metrics).T
        print("\nModel Comparison Summary:")
        print(df.round(4))
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        colors = ['skyblue', 'lightgreen', 'lightcoral', 'lightyellow']
        
        for i, metric in enumerate(metrics):
            ax = axes[i//2, i%2]
            bars = df[metric].plot(kind='bar', ax=ax, color=colors[i], alpha=0.8)
            ax.set_title(f'{metric.replace("_", " ").title()}', fontweight='bold')
            ax.set_ylabel('Score')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar in bars.patches:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        return df
    
    def generate_classification_report(self, y_true, y_pred, labels=['Negative', 'Positive', 'Neutral']):
        """Generate detailed classification report"""
        report = classification_report(y_true, y_pred, target_names=labels)
        print("\nDetailed Classification Report:")
        print("=" * 60)
        print(report)
        print("=" * 60)
        return report
    
    def plot_prediction_distribution(self, y_true, y_pred, labels=['Negative', 'Positive', 'Neutral']):
        """Plot distribution of predictions vs actual"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # True labels distribution
        unique, counts = np.unique(y_true, return_counts=True)
        ax1.bar([labels[i] for i in unique], counts, color='skyblue', alpha=0.7)
        ax1.set_title('True Label Distribution')
        ax1.set_ylabel('Count')
        
        # Predicted labels distribution
        unique, counts = np.unique(y_pred, return_counts=True)
        ax2.bar([labels[i] for i in unique], counts, color='lightcoral', alpha=0.7)
        ax2.set_title('Predicted Label Distribution')
        ax2.set_ylabel('Count')
        
        plt.tight_layout()
        plt.show()
    
    def calculate_per_class_metrics(self, y_true, y_pred, labels=['Negative', 'Positive', 'Neutral']):
        """Calculate metrics for each class"""
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
        
        results = pd.DataFrame({
            'Class': labels,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        })
        
        print("\nPer-Class Metrics:")
        print(results.round(4))
        
        return results