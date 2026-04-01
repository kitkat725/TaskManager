"""
Data Generator for SmartTaskManager ML Models
Generates synthetic task dataset with realistic patterns for ML training
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any

class TaskDataGenerator:
    """Generates synthetic task data for ML model training."""
    
    def __init__(self, num_samples: int = 500, seed: int = 42):
        """
        Initialize data generator.
        
        Args:
            num_samples: Number of synthetic tasks to generate
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        np.random.seed(seed)
        
    def generate_dataset(self) -> pd.DataFrame:
        """
        Generate synthetic task dataset with realistic patterns.
        
        Dataset includes:
        - TaskCategory: Work, Personal, Health, Finance
        - EstimatedDuration: 30-480 minutes
        - ActualDuration: Realistic variation from estimate
        - CompletionStatus: Completed or Incomplete
        - Priority: 1-3 (High, Medium, Low)
        - DayOfWeek: Created on different days
        - Delay: Days between due date and completion
        - Notes: Task descriptions for sentiment analysis
        
        Returns:
            pd.DataFrame: Generated dataset with ML-ready features
        """
        categories = ['Work', 'Personal', 'Health', 'Finance']
        priorities = [1, 2, 3]  # 1=High, 2=Medium, 3=Low
        sentiments = ['positive', 'neutral', 'negative']
        
        data = []
        base_date = datetime(2024, 1, 1)
        
        for i in range(self.num_samples):
            # Generate features
            category = np.random.choice(categories)
            priority = np.random.choice(priorities, p=[0.2, 0.5, 0.3])
            estimated_duration = np.random.choice(
                [30, 45, 60, 90, 120, 180, 240, 480],
                p=[0.15, 0.1, 0.25, 0.15, 0.15, 0.1, 0.08, 0.02]
            )
            
            # Actual duration has correlation with estimated and priority
            # High priority tasks tend to be completed faster
            variance = estimated_duration * (0.3 + 0.3 * priority / 3)
            actual_duration = max(15, int(estimated_duration + np.random.normal(0, variance)))
            
            # Completion probability depends on priority and category
            completion_prob = 0.7 + (0.1 * (4 - priority) / 3)  # Higher priority = higher completion
            if category == 'Work':
                completion_prob += 0.1
            is_completed = np.random.rand() < completion_prob
            
            # Day of week created
            day_of_week = np.random.randint(0, 7)
            
            # Delay (only if completed)
            if is_completed:
                delay = int(np.random.normal(0, 3))  # Most tasks on-time or few days late
                completion_status = 1
            else:
                delay = None
                actual_duration = None
                completion_status = 0
            
            # Sentiment in notes
            sentiment = np.random.choice(sentiments, p=[0.4, 0.35, 0.25])
            notes = self._generate_notes(category, sentiment)
            
            # Created date
            created_date = base_date + timedelta(days=i % 365)
            
            data.append({
                'task_id': i + 1,
                'category': category,
                'estimated_duration_minutes': estimated_duration,
                'actual_duration_minutes': actual_duration,
                'completion_status': completion_status,  # 1=Completed, 0=Not Completed
                'priority': priority,
                'day_of_week_created': day_of_week,
                'delay_days': delay,
                'notes': notes,
                'sentiment': sentiment,
                'created_date': created_date.isoformat(),
                'on_time': 1 if (delay is not None and delay <= 0) else 0  # 1=On-time, 0=Late/Incomplete
            })
        
        return pd.DataFrame(data)
    
    @staticmethod
    def _generate_notes(category: str, sentiment: str) -> str:
        """Generate realistic task notes with sentiment."""
        
        positive_notes = {
            'Work': [
                'Excited to work on this important project!',
                'Looking forward to completing this task',
                'Great opportunity to make progress',
                'This will be productive work'
            ],
            'Personal': [
                'Fun activity to look forward to',
                'Enjoying this personal project',
                'Motivated to finish this',
                'Looking forward to it'
            ],
            'Health': [
                'Feeling good about this workout',
                'Positive health commitment',
                'Motivated and energized',
                'Great way to improve'
            ],
            'Finance': [
                'Important financial goal',
                'Positive steps forward',
                'Good financial decision',
                'Productive planning session'
            ]
        }
        
        negative_notes = {
            'Work': [
                'Frustrated with this task',
                'Struggling with motivation',
                'This is overwhelming',
                'Difficult project ahead'
            ],
            'Personal': [
                'Not looking forward to this',
                'Procrastinating on this one',
                'Feeling unmotivated',
                'Dreading this task'
            ],
            'Health': [
                'Not feeling motivated for exercise',
                'Reluctant to start',
                'Feeling sluggish',
                'Struggling with commitment'
            ],
            'Finance': [
                'Worried about finances',
                'Stressful financial task',
                'Anxious about this',
                'Financial concerns'
            ]
        }
        
        neutral_notes = {
            'Work': [
                'Routine work task',
                'Regular project work',
                'Standard deliverable',
                'Scheduled task'
            ],
            'Personal': [
                'Personal errand',
                'Regular activity',
                'Routine task',
                'Regular chore'
            ],
            'Health': [
                'Regular exercise',
                'Routine health task',
                'Standard workout',
                'Regular habit'
            ],
            'Finance': [
                'Regular financial task',
                'Routine bill payment',
                'Standard financial review',
                'Regular budget check'
            ]
        }
        
        note_dict = {
            'positive': positive_notes,
            'negative': negative_notes,
            'neutral': neutral_notes
        }
        
        notes_list = note_dict[sentiment].get(category, ['Task notes'])
        return np.random.choice(notes_list)
    
    def save_dataset(self, filepath: str, df: pd.DataFrame = None) -> None:
        """Save generated dataset to CSV."""
        if df is None:
            df = self.generate_dataset()
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
    
    def load_existing_tasks(self, json_filepath: str) -> pd.DataFrame:
        """Load and augment existing tasks from JSON."""
        try:
            with open(json_filepath, 'r') as f:
                tasks = json.load(f)
            
            df_list = []
            for task in tasks:
                df_list.append({
                    'task_id': task.get('id', 0),
                    'category': task.get('category', 'Work'),
                    'estimated_duration_minutes': 60,
                    'actual_duration_minutes': None,
                    'completion_status': 1 if task.get('isCompleted') else 0,
                    'priority': 2,
                    'day_of_week_created': datetime.fromisoformat(task.get('dueDate', '2024-01-01')).weekday(),
                    'delay_days': None,
                    'notes': task.get('description', ''),
                    'sentiment': 'neutral',
                    'created_date': datetime.now().isoformat(),
                    'on_time': 0
                })
            
            return pd.DataFrame(df_list)
        except Exception as e:
            print(f"Error loading tasks: {e}")
            return pd.DataFrame()


if __name__ == '__main__':
    # Generate dataset
    generator = TaskDataGenerator(num_samples=500)
    dataset = generator.generate_dataset()
    
    # Save to CSV
    generator.save_dataset('task_dataset.csv', dataset)
    
    # Display statistics
    print("\nDataset Summary:")
    print(dataset.describe())
    print("\nDataset Info:")
    print(dataset.info())
    print("\nCompletion Status Distribution:")
    print(dataset['completion_status'].value_counts())
    print("\nCategory Distribution:")
    print(dataset['category'].value_counts())
