namespace SmartTaskManager.Core.Services;

/// <summary>
/// ML prediction models and their outputs
/// </summary>
public class TaskDurationPrediction
{
    public int TaskId { get; set; }
    public double PredictedDurationMinutes { get; set; }
    public double Confidence { get; set; }
    public string Category { get; set; } = string.Empty;
}

public class OnTimeCompletionPrediction
{
    public int TaskId { get; set; }
    public bool PredictedOnTime { get; set; }
    public double RiskScore { get; set; } // 0-100, higher = more risk
    public double Confidence { get; set; }
}

public class SentimentPrediction
{
    public int TaskId { get; set; }
    public string Sentiment { get; set; } = "neutral"; // positive, neutral, negative
    public double Confidence { get; set; }
    public double SentimentScore { get; set; } // -1.0 to 1.0
}

public class MlTaskRequest
{
    public int Id { get; set; }
    public string TaskType { get; set; } = "personal";
    public string Title { get; set; } = string.Empty;
    public string Description { get; set; } = string.Empty;
    public string Category { get; set; } = string.Empty;
    public DateTime DueDate { get; set; }
    public int EstimatedDurationMinutes { get; set; } = 60;
    public int Priority { get; set; } = 2;
    public string? Notes { get; set; }
    public DateTime CreatedDate { get; set; } = DateTime.UtcNow;
}

public class SentimentAnalysisRequest
{
    public string Notes { get; set; } = string.Empty;
}

/// <summary>
/// Interface for ML prediction service
/// </summary>
public interface IMLPredictionService
{
    /// <summary>
    /// Predict task duration based on task features
    /// </summary>
    /// <param name="task">Task item with estimated duration, category, priority</param>
    /// <returns>Duration prediction with confidence score</returns>
    Task<TaskDurationPrediction> PredictTaskDurationAsync(MlTaskRequest task);

    /// <summary>
    /// Predict task completion risk (on-time or late)
    /// </summary>
    /// <param name="task">Task item to evaluate</param>
    /// <returns>On-time prediction with risk score (0-100)</returns>
    Task<OnTimeCompletionPrediction> PredictCompletionRiskAsync(MlTaskRequest task);

    /// <summary>
    /// Predict sentiment of task notes
    /// </summary>
    /// <param name="notes">Task notes/description</param>
    /// <returns>Sentiment prediction with confidence</returns>
    Task<SentimentPrediction> PredictSentimentAsync(string notes);
}

/// <summary>
/// ML Prediction Service - Simulates ML model predictions
/// In production, this would call Python ML service or integrate ML.NET models
/// </summary>
public class MLPredictionService : IMLPredictionService
{
    private readonly Random _random = new(42);

    public Task<TaskDurationPrediction> PredictTaskDurationAsync(MlTaskRequest task)
    {
        // Simulate ML model prediction based on task features
        double baseDuration = task.EstimatedDurationMinutes;
        
        // Priority multiplier (high priority = faster completion)
        double priorityMultiplier = task.Priority switch
        {
            1 => 0.85, // High priority: 15% faster
            2 => 1.0,  // Medium priority: baseline
            3 => 1.15, // Low priority: 15% slower
            _ => 1.0
        };

        // Category adjustment
        double categoryMultiplier = task.Category.ToLower() switch
        {
            "work" => 1.0,
            "personal" => 1.1,
            "health" => 0.95,
            "finance" => 1.05,
            _ => 1.0
        };

        // Simulate model uncertainty with noise
        double noise = (_random.NextDouble() - 0.5) * 20; // ±10% noise
        double predictedDuration = baseDuration * priorityMultiplier * categoryMultiplier + noise;

        // Generate confidence score (0.7-0.95)
        double confidence = 0.7 + (_random.NextDouble() * 0.25);

        var prediction = new TaskDurationPrediction
        {
            TaskId = task.Id,
            PredictedDurationMinutes = Math.Max(15, predictedDuration),
            Confidence = confidence,
            Category = task.Category
        };

        return Task.FromResult(prediction);
    }

    public Task<OnTimeCompletionPrediction> PredictCompletionRiskAsync(MlTaskRequest task)
    {
        // Simulate ML classification model for on-time prediction
        double riskScore = 50.0; // Base risk

        // Adjust based on priority (high priority = lower risk)
        riskScore -= task.Priority * 8;

        // Adjust based on estimated duration (longer tasks = higher risk)
        if (task.EstimatedDurationMinutes > 240)
            riskScore += 15;
        else if (task.EstimatedDurationMinutes > 120)
            riskScore += 8;

        // Category risk
        riskScore += task.Category.ToLower() switch
        {
            "work" => 5,
            "personal" => 15,
            "health" => 10,
            "finance" => 12,
            _ => 0
        };

        // Day-of-week effect (tasks created on Friday/Monday have higher risk)
        int dayOfWeek = task.CreatedDate.DayOfWeek switch
        {
            DayOfWeek.Friday => 5,
            DayOfWeek.Saturday => 10,
            DayOfWeek.Sunday => 8,
            DayOfWeek.Monday => 5,
            _ => 0
        };
        riskScore += dayOfWeek;

        // Clamp to 0-100
        riskScore = Math.Max(0, Math.Min(100, riskScore));

        // Prediction: on-time if risk < 50
        bool predictedOnTime = riskScore < 50;
        double confidence = 0.65 + (_random.NextDouble() * 0.3); // 0.65-0.95

        var prediction = new OnTimeCompletionPrediction
        {
            TaskId = task.Id,
            PredictedOnTime = predictedOnTime,
            RiskScore = riskScore,
            Confidence = confidence
        };

        return Task.FromResult(prediction);
    }

    public Task<SentimentPrediction> PredictSentimentAsync(string notes)
    {
        // Simple sentiment analysis simulation
        string notesLower = notes.ToLower();

        // Sentiment keywords
        var positiveKeywords = new[] { "great", "good", "excellent", "amazing", "love", "fantastic", "wonderful" };
        var negativeKeywords = new[] { "bad", "terrible", "awful", "hate", "horrible", "sad", "frustrated" };

        int positiveCount = positiveKeywords.Count(w => notesLower.Contains(w));
        int negativeCount = negativeKeywords.Count(w => notesLower.Contains(w));

        string sentiment = "neutral";
        double sentimentScore = 0.0;

        if (positiveCount > negativeCount)
        {
            sentiment = "positive";
            sentimentScore = 0.5 + (positiveCount * 0.15);
        }
        else if (negativeCount > positiveCount)
        {
            sentiment = "negative";
            sentimentScore = -0.5 - (negativeCount * 0.15);
        }

        // Normalize sentiment score to -1.0 to 1.0
        sentimentScore = Math.Max(-1.0, Math.Min(1.0, sentimentScore));

        var prediction = new SentimentPrediction
        {
            TaskId = 0,
            Sentiment = sentiment,
            Confidence = 0.7 + (_random.NextDouble() * 0.25),
            SentimentScore = sentimentScore
        };

        return Task.FromResult(prediction);
    }
}
