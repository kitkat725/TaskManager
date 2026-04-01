"""
Classification Model for SmartTaskManager
Predicts whether a task will be completed on-time (Yes/No)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import json
import matplotlib.pyplot as plt


class ClassificationModel:
    """Classification model for predicting on-time task completion."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize classification model.
        
        Args:
            model_type: 'logistic_regression', 'random_forest', or 'gradient_boosting'
        """
        self.model_type = model_type
        self.model = self._initialize_model()
        self.is_trained = False
        self.metrics = {}
        
    def _initialize_model(self):
        """Initialize the underlying ML model."""
        if self.model_type == 'logistic_regression':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classification model."""
        self.model.fit(X_train, y_train)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make classification predictions on new data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Binary predictions (0=Late/Incomplete, 1=On-time)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Probability matrix [[prob_class_0, prob_class_1], ...]
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model performance on test set.
        
        Metrics:
        - Accuracy: Overall correctness
        - Precision: True positives / (True positives + False positives)
        - Recall: True positives / (True positives + False negatives)
        - F1-Score: Harmonic mean of precision and recall
        - ROC-AUC: Area under the ROC curve (0.5-1.0)
        
        Args:
            X_test: Test features
            y_test: Test targets (0 or 1)
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        cm = confusion_matrix(y_test, y_pred)
        
        self.metrics = {
            'model_type': self.model_type,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'samples_tested': len(y_test),
            'confusion_matrix': cm.tolist(),
            'true_negatives': int(cm[0, 0]),
            'false_positives': int(cm[0, 1]),
            'false_negatives': int(cm[1, 0]),
            'true_positives': int(cm[1, 1])
        }
        
        return self.metrics
    
    def get_feature_importance(self) -> dict:
        """Get feature importance (for tree-based models)."""
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        
        feature_importance = self.model.feature_importances_
        return {
            f'feature_{i}': float(importance)
            for i, importance in enumerate(feature_importance)
        }


def train_and_evaluate_classification(X_train, X_test, y_train, y_test):
    """
    Train and evaluate classification models with different algorithms.
    
    Demonstrates supervised learning for classification task.
    """
    models_config = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    }
    
    results = {}
    
    for name, model in models_config.items():
        print(f"\n{'='*70}")
        print(f"Training {name.upper()} Classification Model")
        print(f"{'='*70}")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc
        }
        
        print(f"\nMetrics:")
        print(f"  Accuracy:   {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Precision:  {precision:.4f} (of predicted on-time, {precision*100:.2f}% were correct)")
        print(f"  Recall:     {recall:.4f} (caught {recall*100:.2f}% of on-time tasks)")
        print(f"  F1-Score:   {f1:.4f} (balance of precision and recall)")
        print(f"  ROC-AUC:    {roc_auc:.4f} (0.5=random, 1.0=perfect)")
        
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives (Late/Incomplete, predicted late):  {cm[0, 0]}")
        print(f"  False Positives (Late, predicted on-time):        {cm[0, 1]}")
        print(f"  False Negatives (On-time, predicted late):        {cm[1, 0]}")
        print(f"  True Positives (On-time, predicted on-time):      {cm[1, 1]}")
        
        print(f"\nInterpretation:")
        print(f"  - The model is {accuracy*100:.1f}% accurate overall")
        print(f"  - When predicting on-time, it's correct {precision*100:.1f}% of the time")
        print(f"  - It finds {recall*100:.1f}% of all on-time tasks")
        
        # Feature importance for tree models
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            print(f"\nFeature Importance:")
            for i, imp in enumerate(importance):
                print(f"  Feature {i}: {imp:.4f}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Late/Incomplete', 'On-Time']))
    
    # Best model
    best_model_name = max(results, key=lambda x: results[x]['f1'])
    print(f"\n{'='*70}")
    print(f"Best Model: {best_model_name.upper()}")
    print(f"F1-Score: {results[best_model_name]['f1']:.4f}")
    print(f"{'='*70}")
    
    return results


if __name__ == '__main__':
    from preprocessing import DataPreprocessor
    from data_generator import TaskDataGenerator
    
    # Generate and preprocess data
    generator = TaskDataGenerator(num_samples=500)
    df = generator.generate_dataset()
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df)
    
    # Prepare for classification
    X_train, X_test, y_train, y_test = preprocessor.prepare_for_classification(df_processed)
    
    # Train and evaluate
    results = train_and_evaluate_classification(X_train, X_test, y_train, y_test)
    
    # Save results
    with open('classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
