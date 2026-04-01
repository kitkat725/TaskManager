namespace SmartTaskManager.Core.Models;

public abstract class TaskItem
{
    public int Id { get; set; }

    public string Title { get; set; } = string.Empty;

    public string Description { get; set; } = string.Empty;

    public string Category { get; set; } = string.Empty;

    public DateTime DueDate { get; set; }

    public bool IsCompleted { get; private set; }

    // ML-related fields
    public int EstimatedDurationMinutes { get; set; } = 60;

    public int? ActualDurationMinutes { get; set; }

    public DateTime? CompletionDate { get; set; }

    public int Priority { get; set; } = 2; // 1=High, 2=Medium, 3=Low

    public string? Notes { get; set; }

    public DateTime CreatedDate { get; set; } = DateTime.UtcNow;

    public int? Delay { get; set; } // (CompletionDate - DueDate) in days

    public virtual void MarkComplete()
    {
        IsCompleted = true;
        CompletionDate = DateTime.UtcNow;
        if (CompletionDate.HasValue && DueDate != default)
        {
            Delay = (int)(CompletionDate.Value.Date - DueDate.Date).TotalDays;
        }
    }

    public virtual void UpdateDetails(string title, string description, string category, DateTime dueDate)
    {
        Title = title;
        Description = description;
        Category = category;
        DueDate = dueDate;
    }

    public abstract void Validate();
}
