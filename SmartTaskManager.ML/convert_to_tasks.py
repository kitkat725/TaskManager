"""Convert generated dataset CSV to tasks.json format"""
import pandas as pd
import json

# Load the generated dataset
df = pd.read_csv('task_dataset.csv')

# Convert to tasks.json format
tasks = []
for idx, row in df.iterrows():
    task = {
        "id": int(row['task_id']),
        "taskType": "WorkTask" if row['category'] == 'Work' else "PersonalTask",
        "title": f"{row['category']} Task {int(row['task_id'])}",
        "description": row['notes'],
        "category": row['category'],
        "dueDate": "2026-04-15T00:00:00",
        "isCompleted": bool(row['completion_status']),
        "priority": int(row['priority']),
        "estimatedDurationMinutes": int(row['estimated_duration_minutes']),
        "actualDurationMinutes": int(row['actual_duration_minutes']) if pd.notna(row['actual_duration_minutes']) else None,
        "createdDate": row['created_date'],
        "notes": row['notes']
    }
    tasks.append(task)

# Save to tasks.json
output_path = '../Data/tasks.json'
with open(output_path, 'w') as f:
    json.dump(tasks, f, indent=2)

print(f"✅ Loaded {len(tasks)} tasks into tasks.json")
print(f"Sample task:\n{json.dumps(tasks[0], indent=2)}")
