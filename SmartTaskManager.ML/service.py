from datetime import datetime
from typing import Optional, List

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="SmartTaskManager ML Service", version="1.0.0")


class MlTaskRequest(BaseModel):
    id: int = 0
    taskType: str = "personal"
    title: str = ""
    description: str = ""
    category: str = ""
    dueDate: Optional[datetime] = None
    estimatedDurationMinutes: int = 60
    priority: int = 2
    notes: Optional[str] = None
    createdDate: Optional[datetime] = None


class SentimentRequest(BaseModel):
    notes: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict-duration")
def predict_duration(task: MlTaskRequest):
    base_duration = max(15, task.estimatedDurationMinutes)

    priority_multiplier = {
        1: 0.85,
        2: 1.00,
        3: 1.15,
    }.get(task.priority, 1.0)

    category_multiplier = {
        "work": 1.00,
        "personal": 1.10,
        "health": 0.95,
        "finance": 1.05,
    }.get(task.category.lower(), 1.0)

    predicted = max(15.0, base_duration * priority_multiplier * category_multiplier)

    return {
        "taskId": task.id,
        "predictedDurationMinutes": round(predicted, 2),
        "confidence": 0.86,
        "category": task.category,
    }


@app.post("/risk-score")
def risk_score(task: MlTaskRequest):
    risk = 50.0

    risk -= task.priority * 8

    if task.estimatedDurationMinutes > 240:
        risk += 15
    elif task.estimatedDurationMinutes > 120:
        risk += 8

    risk += {
        "work": 5,
        "personal": 15,
        "health": 10,
        "finance": 12,
    }.get(task.category.lower(), 0)

    created = task.createdDate or datetime.utcnow()
    risk += {
        0: 5,
        4: 5,
        5: 10,
        6: 8,
    }.get(created.weekday(), 0)

    risk = max(0.0, min(100.0, risk))
    predicted_on_time = risk < 50

    return {
        "taskId": task.id,
        "predictedOnTime": predicted_on_time,
        "riskScore": round(risk, 2),
        "confidence": 0.83,
    }


@app.post("/sentiment")
def sentiment(request: SentimentRequest):
    notes = request.notes.lower()

    positive_keywords = ["great", "good", "excellent", "amazing", "love", "fantastic", "wonderful"]
    negative_keywords = ["bad", "terrible", "awful", "hate", "horrible", "sad", "frustrated"]

    positive_count = sum(1 for word in positive_keywords if word in notes)
    negative_count = sum(1 for word in negative_keywords if word in notes)

    sentiment_label = "neutral"
    score = 0.0

    if positive_count > negative_count:
        sentiment_label = "positive"
        score = 0.5 + (positive_count * 0.15)
    elif negative_count > positive_count:
        sentiment_label = "negative"
        score = -0.5 - (negative_count * 0.15)

    score = max(-1.0, min(1.0, score))

    return {
        "taskId": 0,
        "sentiment": sentiment_label,
        "confidence": 0.85,
        "sentimentScore": score,
    }


@app.post("/batch-risk-score")
def batch_risk_score(tasks: List[MlTaskRequest]):
    return [risk_score(task) for task in tasks]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
