using System.Text.Json;
using SmartTaskManager.Core.Exceptions;
using SmartTaskManager.Core.Models;

namespace SmartTaskManager.Core.Services;

public sealed class UserTaskManager : IUserTaskManager
{
    private readonly List<TaskItem> _tasks = [];
    private readonly object _syncRoot = new();
    private int _nextId = 1;

    public TaskItem AddTask(TaskItem task)
    {
        task.Validate();

        lock (_syncRoot)
        {
            task.Id = _nextId++;
            _tasks.Add(task);
            return task;
        }
    }

    public TaskItem UpdateTask(int id, string title, string description, string category, DateTime dueDate)
    {
        lock (_syncRoot)
        {
            var existingTask = _tasks.FirstOrDefault(t => t.Id == id)
                ?? throw new TaskNotFoundException(id);

            existingTask.UpdateDetails(title, description, category, dueDate);
            existingTask.Validate();
            return existingTask;
        }
    }

    public void DeleteTask(int id)
    {
        lock (_syncRoot)
        {
            var existingTask = _tasks.FirstOrDefault(t => t.Id == id)
                ?? throw new TaskNotFoundException(id);

            _tasks.Remove(existingTask);
        }
    }

    public TaskItem MarkComplete(int id)
    {
        lock (_syncRoot)
        {
            var existingTask = _tasks.FirstOrDefault(t => t.Id == id)
                ?? throw new TaskNotFoundException(id);

            existingTask.MarkComplete();
            return existingTask;
        }
    }

    public IReadOnlyList<TaskItem> ListTasks()
    {
        lock (_syncRoot)
        {
            return _tasks
                .OrderBy(t => t.DueDate)
                .ToList();
        }
    }

    public IReadOnlyList<TaskItem> ListByCategory(string category)
    {
        lock (_syncRoot)
        {
            return _tasks
                .Where(t => string.Equals(t.Category, category, StringComparison.OrdinalIgnoreCase))
                .OrderBy(t => t.DueDate)
                .ToList();
        }
    }

    public IReadOnlyList<TaskItem> ListByCompletionStatus(bool isCompleted)
    {
        lock (_syncRoot)
        {
            return _tasks
                .Where(t => t.IsCompleted == isCompleted)
                .OrderBy(t => t.DueDate)
                .ToList();
        }
    }

    public IReadOnlyList<TaskItem> ListByDueDateRange(DateTime from, DateTime to)
    {
        lock (_syncRoot)
        {
            return _tasks
                .Where(t => t.DueDate.Date >= from.Date && t.DueDate.Date <= to.Date)
                .OrderBy(t => t.DueDate)
                .ToList();
        }
    }

    public async Task SaveToFileAsync(string filePath, CancellationToken cancellationToken = default)
    {
        List<StoredTask> payload;

        lock (_syncRoot)
        {
            payload = _tasks.Select(ToStoredTask).ToList();
        }

        var json = JsonSerializer.Serialize(payload, JsonOptions);

        var directoryPath = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrWhiteSpace(directoryPath))
        {
            Directory.CreateDirectory(directoryPath);
        }

        await File.WriteAllTextAsync(filePath, json, cancellationToken);
    }

    public async Task LoadFromFileAsync(string filePath, CancellationToken cancellationToken = default)
    {
        if (!File.Exists(filePath))
        {
            return;
        }

        var json = await File.ReadAllTextAsync(filePath, cancellationToken);
        var storedTasks = JsonSerializer.Deserialize<List<StoredTask>>(json, JsonOptions) ?? [];

        lock (_syncRoot)
        {
            _tasks.Clear();

            foreach (var storedTask in storedTasks)
            {
                var task = FromStoredTask(storedTask);
                _tasks.Add(task);
            }

            _nextId = _tasks.Count == 0 ? 1 : _tasks.Max(t => t.Id) + 1;
        }
    }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };

    private static StoredTask ToStoredTask(TaskItem task)
    {
        return new StoredTask
        {
            Id = task.Id,
            TaskType = task.GetType().Name,
            Title = task.Title,
            Description = task.Description,
            Category = task.Category,
            DueDate = task.DueDate,
            IsCompleted = task.IsCompleted,
        };
    }

    private static TaskItem FromStoredTask(StoredTask storedTask)
    {
        TaskItem task = storedTask.TaskType switch
        {
            nameof(WorkTask) => new WorkTask(),
            _ => new PersonalTask(),
        };

        task.Id = storedTask.Id;
        task.UpdateDetails(storedTask.Title, storedTask.Description, storedTask.Category, storedTask.DueDate);

        if (storedTask.IsCompleted)
        {
            task.MarkComplete();
        }

        return task;
    }

    private sealed class StoredTask
    {
        public int Id { get; set; }

        public string TaskType { get; set; } = nameof(PersonalTask);

        public string Title { get; set; } = string.Empty;

        public string Description { get; set; } = string.Empty;

        public string Category { get; set; } = string.Empty;

        public DateTime DueDate { get; set; }

        public bool IsCompleted { get; set; }
    }
}
