"""
Regression Model for SmartTaskManager
Predicts actual task duration based on: Category, EstimatedDuration, Priority
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json


class RegressionModel:
    """Regression model for predicting actual task duration."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize regression model.
        
        Args:
            model_type: 'linear', 'random_forest', or 'gradient_boosting'
        """
        self.model_type = model_type
        self.model = self._initialize_model()
        self.is_trained = False
        self.metrics = {}
        
    def _initialize_model(self):
        """Initialize the underlying ML model."""
        if self.model_type == 'linear':
            return LinearRegression()
        elif self.model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the regression model."""
        self.model.fit(X_train, y_train)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions for actual duration
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.model.predict(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model performance on test set.
        
        Metrics:
        - MAE (Mean Absolute Error): Average prediction error in minutes
        - RMSE (Root Mean Squared Error): Penalizes larger errors more
        - R² Score: Proportion of variance explained (0-1, higher is better)
        
        Args:
            X_test: Test features
            y_test: Test targets (scaled)
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        self.metrics = {
            'model_type': self.model_type,
            'mae': float(mae),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'samples_tested': len(y_test),
            'mean_target': float(y_test.mean()),
            'std_target': float(y_test.std())
        }
        
        return self.metrics
    
    def get_feature_importance(self) -> dict:
        """
        Get feature importance (for tree-based models).
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        
        feature_importance = self.model.feature_importances_
        return {
            f'feature_{i}': float(importance)
            for i, importance in enumerate(feature_importance)
        }
    
    def save(self, filepath: str) -> None:
        """Save model to file."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load model from file."""
        import pickle
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.is_trained = True
        print(f"Model loaded from {filepath}")


def train_and_evaluate_regression(X_train, X_test, y_train, y_test):
    """
    Train and evaluate regression models with different algorithms.
    
    Demonstrates supervised learning for regression task.
    """
    models_config = {
        'linear': LinearRegression(),
        'random_forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        'gradient_boosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    }
    
    results = {}
    
    for name, model in models_config.items():
        print(f"\n{'='*60}")
        print(f"Training {name.upper()} Regression Model")
        print(f"{'='*60}")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"\nMetrics:")
        print(f"  Mean Absolute Error (MAE):        {mae:.4f} (lower is better)")
        print(f"  Root Mean Squared Error (RMSE):   {rmse:.4f} (lower is better)")
        print(f"  R² Score:                         {r2:.4f} (higher is better, max=1.0)")
        
        print(f"\nInterpretation:")
        print(f"  - On average, predictions are off by {mae:.2f} units")
        print(f"  - The model explains {r2*100:.1f}% of the variance in actual duration")
        
        # Feature importance for tree models
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            print(f"\nFeature Importance:")
            for i, imp in enumerate(importance):
                print(f"  Feature {i}: {imp:.4f}")
        
        print(f"\nSample Predictions (first 5 test samples):")
        for i in range(min(5, len(y_test))):
            print(f"  Actual: {y_test[i]:.2f}, Predicted: {y_pred[i]:.2f}, Error: {abs(y_test[i] - y_pred[i]):.2f}")
    
    # Best model
    best_model_name = max(results, key=lambda x: results[x]['r2'])
    print(f"\n{'='*60}")
    print(f"Best Model: {best_model_name.upper()}")
    print(f"R² Score: {results[best_model_name]['r2']:.4f}")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    from preprocessing import DataPreprocessor
    from data_generator import TaskDataGenerator
    
    # Generate and preprocess data
    generator = TaskDataGenerator(num_samples=500)
    df = generator.generate_dataset()
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df)
    
    # Prepare for regression
    X_train, X_test, y_train, y_test = preprocessor.prepare_for_regression(df_processed)
    
    # Train and evaluate
    results = train_and_evaluate_regression(X_train, X_test, y_train, y_test)
    
    # Save results
    with open('regression_results.json', 'w') as f:
        json.dump(results, f, indent=2)
