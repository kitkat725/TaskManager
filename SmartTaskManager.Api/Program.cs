using SmartTaskManager.Core.Exceptions;
using SmartTaskManager.Core.Models;
using SmartTaskManager.Core.Services;
using SmartTaskManager.Api.Services;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddOpenApi();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();
builder.Services.AddSingleton<IUserTaskManager>(_ => new UserTaskManager());
builder.Services.AddHttpClient<IMLPredictionService, HttpMlPredictionService>(client =>
{
    client.BaseAddress = new Uri(builder.Configuration["MlService:BaseUrl"] ?? "http://localhost:8000/");
});

var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.UseSwagger();
app.UseSwaggerUI(options =>
{
    options.SwaggerEndpoint("/swagger/v1/swagger.json", "SmartTaskManager API v1");
    options.RoutePrefix = "swagger";
});

app.UseHttpsRedirection();

var dataFilePath = Path.Combine(app.Environment.ContentRootPath, "Data", "tasks.json");
using (var scope = app.Services.CreateScope())
{
    var manager = scope.ServiceProvider.GetRequiredService<IUserTaskManager>();
    await manager.LoadFromFileAsync(dataFilePath);
}

app.MapGet("/tasks", (
    IUserTaskManager manager,
    string? category,
    bool? isCompleted,
    DateTime? dueFrom,
    DateTime? dueTo) =>
{
    IEnumerable<TaskItem> tasks = manager.ListTasks();

    if (!string.IsNullOrWhiteSpace(category))
    {
        tasks = tasks.Where(t => string.Equals(t.Category, category, StringComparison.OrdinalIgnoreCase));
    }

    if (isCompleted.HasValue)
    {
        tasks = tasks.Where(t => t.IsCompleted == isCompleted.Value);
    }

    if (dueFrom.HasValue && dueTo.HasValue)
    {
        tasks = tasks.Where(t => t.DueDate.Date >= dueFrom.Value.Date && t.DueDate.Date <= dueTo.Value.Date);
    }

    return Results.Ok(tasks);
});

app.MapPost("/tasks", async (IUserTaskManager manager, TaskUpsertRequest request) =>
{
    try
    {
        TaskItem task = CreateTask(request);
        var createdTask = manager.AddTask(task);
        await manager.SaveToFileAsync(dataFilePath);
        return Results.Created($"/tasks/{createdTask.Id}", createdTask);
    }
    catch (TaskValidationException ex)
    {
        return Results.BadRequest(ex.Message);
    }
});

app.MapPut("/tasks/{id:int}", async (IUserTaskManager manager, int id, TaskUpsertRequest request) =>
{
    try     
    {
        var updatedTask = manager.UpdateTask(id, request.Title, request.Description, request.Category, request.DueDate);
        await manager.SaveToFileAsync(dataFilePath);
        return Results.Ok(updatedTask);
    }
    catch (TaskNotFoundException ex)
    {
        return Results.NotFound(ex.Message);
    }
    catch (TaskValidationException ex)
    {
        return Results.BadRequest(ex.Message);
    }
});

app.MapDelete("/tasks/{id:int}", async (IUserTaskManager manager, int id) =>
{
    try
    {
        manager.DeleteTask(id);
        await manager.SaveToFileAsync(dataFilePath);
        return Results.NoContent();
    }
    catch (TaskNotFoundException ex)
    {
        return Results.NotFound(ex.Message);
    }
});

// ML PREDICTION ENDPOINTS
// Predicts actual task duration based on estimated duration, category, priority
app.MapPost("/ml/predict-duration", async (IMLPredictionService mlService, MlTaskRequest task) =>
{
    var prediction = await mlService.PredictTaskDurationAsync(task);
    return Results.Ok(prediction);
})
.WithName("PredictTaskDuration")
.WithOpenApi()
.WithDescription("Predict actual task duration using ML regression model. Input: task with estimated duration, category, priority.");

// Predicts task completion risk (on-time or late)
app.MapPost("/ml/risk-score", async (IMLPredictionService mlService, MlTaskRequest task) =>
{
    var prediction = await mlService.PredictCompletionRiskAsync(task);
    return Results.Ok(prediction);
})
.WithName("PredictCompletionRisk")
.WithOpenApi()
.WithDescription("Predict task completion risk using ML classification model. Returns risk score (0-100) and on-time prediction.");

// Analyzes sentiment of task notes
app.MapPost("/ml/sentiment", async (IMLPredictionService mlService, SentimentAnalysisRequest request) =>
{
    var prediction = await mlService.PredictSentimentAsync(request.Notes);
    return Results.Ok(prediction);
})
.WithName("AnalyzeSentiment")
.WithOpenApi()
.WithDescription("Analyze sentiment of task notes using neural network. Returns sentiment (positive/neutral/negative) and confidence score.");

// Batch prediction endpoint - predicts risk for multiple tasks
app.MapPost("/ml/batch-risk-score", async (IMLPredictionService mlService, MlTaskRequest[] tasks) =>
{
    var predictionTasks = tasks.Select(mlService.PredictCompletionRiskAsync);
    var predictions = await Task.WhenAll(predictionTasks);
    return Results.Ok(predictions);
})
.WithName("BatchRiskScore")
.WithOpenApi()
.WithDescription("Predict completion risk for multiple tasks at once.");

app.Run();

static TaskItem CreateTask(TaskUpsertRequest request)
{
    TaskItem task = string.Equals(request.TaskType, "work", StringComparison.OrdinalIgnoreCase)
        ? new WorkTask()
        : new PersonalTask();

    task.UpdateDetails(request.Title, request.Description, request.Category, request.DueDate);
    return task;
}

public sealed record TaskUpsertRequest(
    string TaskType,
    string Title,
    string Description,
    string Category,
    DateTime DueDate);

public sealed record SentimentAnalysisRequest(
    string Notes);
