using System.Net.Http.Json;
using SmartTaskManager.Core.Services;

namespace SmartTaskManager.Api.Services;

public sealed class HttpMlPredictionService(HttpClient httpClient) : IMLPredictionService
{
    public async Task<TaskDurationPrediction> PredictTaskDurationAsync(MlTaskRequest task)
    {
        var response = await httpClient.PostAsJsonAsync("predict-duration", task);
        response.EnsureSuccessStatusCode();

        var prediction = await response.Content.ReadFromJsonAsync<TaskDurationPrediction>();
        return prediction ?? throw new InvalidOperationException("ML service returned an empty duration prediction.");
    }

    public async Task<OnTimeCompletionPrediction> PredictCompletionRiskAsync(MlTaskRequest task)
    {
        var response = await httpClient.PostAsJsonAsync("risk-score", task);
        response.EnsureSuccessStatusCode();

        var prediction = await response.Content.ReadFromJsonAsync<OnTimeCompletionPrediction>();
        return prediction ?? throw new InvalidOperationException("ML service returned an empty risk prediction.");
    }

    public async Task<SentimentPrediction> PredictSentimentAsync(string notes)
    {
        var response = await httpClient.PostAsJsonAsync("sentiment", new { notes });
        response.EnsureSuccessStatusCode();

        var prediction = await response.Content.ReadFromJsonAsync<SentimentPrediction>();
        return prediction ?? throw new InvalidOperationException("ML service returned an empty sentiment prediction.");
    }
}
