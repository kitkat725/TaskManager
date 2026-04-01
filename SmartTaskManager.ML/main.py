"""
Main ML Pipeline for SmartTaskManager
Comprehensive training, evaluation, and model persistence
"""

import os
import json
import pandas as pd
from datetime import datetime

from data_generator import TaskDataGenerator
from preprocessing import DataPreprocessor
from regression_model import train_and_evaluate_regression
from classification_model import train_and_evaluate_classification
from neural_network import SentimentAnalyzer, compare_nn_vs_classical_ml


class MLPipeline:
    """Main pipeline orchestrating all ML model training and evaluation."""
    
    def __init__(self, output_dir: str = 'ml_output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.report = {
            'timestamp': datetime.now().isoformat(),
            'models': {},
            'summary': ''
        }
    
    def run_full_pipeline(self, num_samples: int = 500):
        """Run complete ML pipeline."""
        
        print("\n" + "="*80)
        print("SMARTTASKMANAGER - PART 2: AI/ML ADDON MODULE")
        print("="*80)
        
        # Step 1: Generate Dataset
        print("\n[STEP 1] GENERATING SYNTHETIC DATASET")
        print("-"*80)
        generator = TaskDataGenerator(num_samples=num_samples)
        df = generator.generate_dataset()
        
        dataset_path = os.path.join(self.output_dir, 'task_dataset.csv')
        generator.save_dataset(dataset_path, df)
        
        print(f"Generated {len(df)} task records")
        print(f"Features: {', '.join(df.columns.tolist())}\n")
        
        print("Dataset Statistics:")
        print(f"  Completed Tasks: {df['completion_status'].sum()}")
        print(f"  Incomplete Tasks: {len(df) - df['completion_status'].sum()}")
        print(f"  On-Time Tasks: {df['on_time'].sum()}")
        print(f"  Average Duration: {df['actual_duration_minutes'].mean():.1f} minutes")
        
        # Step 2: Data Preprocessing
        print("\n[STEP 2] DATA PREPROCESSING & FEATURE ENGINEERING")
        print("-"*80)
        preprocessor = DataPreprocessor()
        df_processed = preprocessor.preprocess(df)
        
        print(f"Preprocessed dataset shape: {df_processed.shape}")
        print(f"Created {len(preprocessor.scalers)} scalers and {len(preprocessor.label_encoders)} encoders")
        
        # Step 3: Regression Model
        print("\n[STEP 3] REGRESSION MODEL (Predicting Task Duration)")
        print("-"*80)
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = preprocessor.prepare_for_regression(df_processed)
        regression_results = train_and_evaluate_regression(X_train_reg, X_test_reg, y_train_reg, y_test_reg)
        self.report['models']['regression'] = regression_results
        
        # Step 4: Classification Model
        print("\n[STEP 4] CLASSIFICATION MODEL (Predicting On-Time Completion)")
        print("-"*80)
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = preprocessor.prepare_for_classification(df_processed)
        classification_results = train_and_evaluate_classification(X_train_clf, X_test_clf, y_train_clf, y_test_clf)
        self.report['models']['classification'] = classification_results
        
        # Step 5: Neural Network
        print("\n[STEP 5] NEURAL NETWORK (Sentiment Analysis)")
        print("-"*80)
        analyzer = SentimentAnalyzer()
        nn_results = analyzer.train(df, epochs=20, learning_rate=0.01)
        self.report['models']['neural_network'] = nn_results
        
        # Step 6: Neural Network vs Classical ML Comparison
        print("\n[STEP 6] NEURAL NETWORK vs CLASSICAL ML COMPARISON")
        print("-"*80)
        comparison_results = compare_nn_vs_classical_ml(df)
        self.report['models']['ml_comparison'] = comparison_results
        
        # Save report
        self._save_report()
        
        return self.report
    
    def _save_report(self):
        """Save comprehensive report to JSON."""
        report_path = os.path.join(self.output_dir, 'ml_pipeline_report.json')
        
        # Convert report to JSON-serializable format
        report_data = {
            'timestamp': self.report['timestamp'],
            'models': {}
        }
        
        for model_name, results in self.report['models'].items():
            if isinstance(results, dict):
                # Handle dictionaries with float/numpy values
                report_data['models'][model_name] = {}
                for key, value in results.items():
                    if isinstance(value, dict):
                        report_data['models'][model_name][key] = {
                            k: float(v) if isinstance(v, (int, float)) else v
                            for k, v in value.items()
                        }
                    elif isinstance(value, (float, int)):
                        report_data['models'][model_name][key] = float(value)
                    else:
                        report_data['models'][model_name][key] = value
        
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\nReport saved to: {report_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("ML PIPELINE EXECUTION SUMMARY")
        print("="*80)
        print(f"Timestamp: {self.report['timestamp']}")
        print(f"Output Directory: {self.output_dir}")
        print(f"Models Trained:")
        for model in self.report['models'].keys():
            print(f"  - {model}")


def main():
    """Main entry point."""
    pipeline = MLPipeline(output_dir='ml_output')
    report = pipeline.run_full_pipeline(num_samples=500)
    
    print("\n" + "="*80)
    print("PART 2 COMPLETION CHECKLIST")
    print("="*80)
    print("✓ AI/ML Introduction & Data Preparation")
    print("✓ Regression Model (Predict task duration)")
    print("✓ Classification Model (Predict on-time completion)")
    print("✓ Model Evaluation (MAE, RMSE, Accuracy, Precision, Recall, F1)")
    print("✓ Neural Network (Sentiment analysis)")
    print("✓ NN vs Classical ML Comparison")
    print("\nNext Steps:")
    print("- Create ML API endpoints in C#")
    print("- Integrate one ML feature (Risk Score)")
    print("- Document Copilot usage")
    print("="*80)


if __name__ == '__main__':
    main()
