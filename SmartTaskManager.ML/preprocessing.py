"""
Data Preprocessing for SmartTaskManager ML Models
Cleans, encodes, and prepares dataset for machine learning
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple

class DataPreprocessor:
    """Handles data cleaning, encoding, and preparation for ML models."""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize preprocessor.
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scalers = {}
        self.label_encoders = {}
        
    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Full preprocessing pipeline.
        
        Steps:
        1. Remove duplicates
        2. Handle missing values
        3. Encode categorical variables
        4. Scale numerical features
        5. Create feature engineering
        
        Args:
            df: Raw dataset
            
        Returns:
            Tuple of (features, target) preprocessed DataFrames
        """
        # Remove duplicates
        df = df.drop_duplicates(subset=['task_id'])
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Feature engineering
        df = self._create_features(df)
        
        # Encode categorical variables
        df = self._encode_categorical(df)
        
        # Scale numerical features
        df = self._scale_numerical(df)
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        # For actual_duration, fill with estimated_duration if task completed
        df.loc[df['actual_duration_minutes'].isna() & (df['completion_status'] == 1), 
               'actual_duration_minutes'] = df.loc[df['actual_duration_minutes'].isna() & (df['completion_status'] == 1), 
                                                    'estimated_duration_minutes']
        
        # For tasks not completed, fill with estimated duration
        df['actual_duration_minutes'].fillna(df['estimated_duration_minutes'], inplace=True)
        
        # Delay as 0 for incomplete tasks
        df['delay_days'].fillna(0, inplace=True)
        
        # Notes
        df['notes'].fillna('', inplace=True)
        
        return df
    
    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features for better model performance."""
        # Duration ratio (actual / estimated)
        df['duration_ratio'] = df['actual_duration_minutes'] / (df['estimated_duration_minutes'] + 1)
        df['duration_ratio'] = df['duration_ratio'].clip(0, 5)  # Cap outliers
        
        # Duration difference
        df['duration_diff'] = df['actual_duration_minutes'] - df['estimated_duration_minutes']
        
        # Task completion rate for category
        category_completion = df.groupby('category')['completion_status'].transform('mean')
        df['category_completion_rate'] = category_completion
        
        # Is morning task (day of week: 0-4 = weekday, 5-6 = weekend)
        df['is_weekend'] = (df['day_of_week_created'] >= 5).astype(int)
        
        # Notes length (potential indicator of task complexity)
        df['notes_length'] = df['notes'].str.len()
        
        return df
    
    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables."""
        categorical_cols = ['category', 'sentiment']
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col])
                self.label_encoders[col] = le
            else:
                df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def _scale_numerical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numerical features."""
        numerical_cols = [
            'estimated_duration_minutes',
            'actual_duration_minutes',
            'priority',
            'delay_days',
            'duration_ratio',
            'duration_diff',
            'category_completion_rate',
            'notes_length'
        ]
        
        for col in numerical_cols:
            if col not in self.scalers:
                scaler = StandardScaler()
                df[f'{col}_scaled'] = scaler.fit_transform(df[[col]])
                self.scalers[col] = scaler
            else:
                df[f'{col}_scaled'] = self.scalers[col].transform(df[[col]])
        
        return df
    
    def prepare_for_regression(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for regression model (predicting actual duration).
        
        Features: Category, EstimatedDuration, Priority
        Target: ActualDuration
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Select features
        feature_cols = [
            'category_encoded',
            'estimated_duration_minutes_scaled',
            'priority',
            'is_weekend'
        ]
        
        X = df[feature_cols].values
        y = df['actual_duration_minutes_scaled'].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        return X_train, X_test, y_train, y_test
    
    def prepare_for_classification(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for classification model (predicting on-time completion).
        
        Features: Category, EstimatedDuration, Priority, Delay indicator
        Target: OnTime (0=Late/Incomplete, 1=OnTime)
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Remove incomplete tasks for better classification
        df_complete = df[df['completion_status'] == 1].copy()
        
        # Select features
        feature_cols = [
            'category_encoded',
            'estimated_duration_minutes_scaled',
            'priority',
            'is_weekend',
            'duration_ratio'
        ]
        
        X = df_complete[feature_cols].values
        y = df_complete['on_time'].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names_regression(self) -> list:
        """Get feature names for regression model."""
        return [
            'category_encoded',
            'estimated_duration_minutes_scaled',
            'priority',
            'is_weekend'
        ]
    
    def get_feature_names_classification(self) -> list:
        """Get feature names for classification model."""
        return [
            'category_encoded',
            'estimated_duration_minutes_scaled',
            'priority',
            'is_weekend',
            'duration_ratio'
        ]


if __name__ == '__main__':
    from data_generator import TaskDataGenerator
    
    # Generate dataset
    generator = TaskDataGenerator(num_samples=500)
    df = generator.generate_dataset()
    
    # Preprocess
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df)
    
    print("Preprocessed Dataset Shape:", df_processed.shape)
    print("\nFeature Columns:")
    print(df_processed.columns.tolist())
    print("\nData Types:")
    print(df_processed.dtypes)
    
    # Prepare for regression
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = preprocessor.prepare_for_regression(df_processed)
    print(f"\nRegression Data Shapes:")
    print(f"X_train: {X_train_reg.shape}, X_test: {X_test_reg.shape}")
    
    # Prepare for classification
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = preprocessor.prepare_for_classification(df_processed)
    print(f"\nClassification Data Shapes:")
    print(f"X_train: {X_train_clf.shape}, X_test: {X_test_clf.shape}")
    print(f"Class Distribution - On-time: {y_train_clf.sum()}, Late: {len(y_train_clf) - y_train_clf.sum()}")
