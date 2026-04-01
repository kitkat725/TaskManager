# SmartTaskManager

SmartTaskManager is a hybrid task management solution built as two parts:

1. Part 1: Core task management with shared business logic, a Console app, and a Minimal API.
2. Part 2: AI/ML addon module that provides duration, risk, and sentiment predictions through a Python service integrated into the .NET API.

## Part 1: Core Task Management

### What is implemented

- C# menu-driven Console app for task operations.
- Shared core library with OOP models and service layer.
- Inheritance and polymorphism:
  - `TaskItem` base class
  - `WorkTask` and `PersonalTask` derived classes
  - task-type-specific validation through `Validate()`
- Custom exceptions:
  - `TaskValidationException`
  - `TaskNotFoundException`
- LINQ filtering:
  - by category
  - by completion status
  - by due date range
- Async JSON persistence with load/save support.
- Minimal API with CRUD endpoints for tasks.

### Part 1 endpoints

- `GET /tasks`
- `GET /tasks?category=Work`
- `GET /tasks?isCompleted=true`
- `GET /tasks?dueFrom=2026-04-01&dueTo=2026-04-30`
- `POST /tasks`
- `PUT /tasks/{id}`
- `DELETE /tasks/{id}`

## Part 2: AI/ML Addon Module

### What is implemented

- Python FastAPI ML service in `SmartTaskManager.ML/service.py`.
- .NET API integration through `IMLPredictionService` and `HttpMlPredictionService`.
- Prediction capabilities:
  - duration prediction
  - completion risk scoring
  - note sentiment analysis
  - batch risk scoring
- Extended task data model fields used by ML flows:
  - estimated duration
  - actual duration
  - completion date
  - priority
  - notes
  - created date
  - delay

### Part 2 endpoints (exposed by .NET API)

- `POST /ml/predict-duration`
- `POST /ml/risk-score`
- `POST /ml/sentiment`
- `POST /ml/batch-risk-score`

Request payload samples are available in `REQUEST_BODIES.json`.

## Solution Structure

- `SmartTaskManager.Core`: Models, exceptions, task manager service, ML service contracts.
- `SmartTaskManager.ConsoleApp`: Interactive console client.
- `SmartTaskManager.Api`: Minimal API and HTTP integration with Python ML service.
- `SmartTaskManager.ML`: Python ML scripts, training pipeline, and FastAPI service.
- `Data/tasks.json`: Seed data/persistence file.

## Prerequisites

- .NET SDK for `net10.0`
- Python 3.10+
- PowerShell (for the commands below)

## Build and Run

### 1) Build the solution

```powershell
dotnet build SmartTaskManager.slnx
```

### 2) Start the ML service (Terminal 1)

```powershell
cd .\SmartTaskManager.ML
..\.venv\Scripts\python.exe service.py
```

Expected: Uvicorn starts on `http://127.0.0.1:8000`.

### 3) Start the .NET API (Terminal 2)

```powershell
cd ..
dotnet run --project .\SmartTaskManager.Api\SmartTaskManager.Api.csproj
```

Open Swagger at `http://localhost:5000/swagger/index.html` (or the URL shown in terminal output).

### 4) Run the Console app (optional)

```powershell
dotnet run --project .\SmartTaskManager.ConsoleApp\SmartTaskManager.ConsoleApp.csproj
```

## Python Dependencies (Part 2)

Install required packages:

```powershell
cd .\SmartTaskManager.ML
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Notes

- The .NET API is configured to call the ML service at `http://localhost:8000/` via `SmartTaskManager.Api/appsettings.json`.
- If ML endpoints fail, confirm both services are running.
- A step-by-step quick start is also available in `RUN_SERVICES.txt`.
