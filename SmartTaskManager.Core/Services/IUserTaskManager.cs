using SmartTaskManager.Core.Models;

namespace SmartTaskManager.Core.Services;

public interface IUserTaskManager
{
    TaskItem AddTask(TaskItem task);

    TaskItem UpdateTask(int id, string title, string description, string category, DateTime dueDate);

    void DeleteTask(int id);

    TaskItem MarkComplete(int id);

    IReadOnlyList<TaskItem> ListTasks();

    IReadOnlyList<TaskItem> ListByCategory(string category);

    IReadOnlyList<TaskItem> ListByCompletionStatus(bool isCompleted);

    IReadOnlyList<TaskItem> ListByDueDateRange(DateTime from, DateTime to);

    Task SaveToFileAsync(string filePath, CancellationToken cancellationToken = default);

    Task LoadFromFileAsync(string filePath, CancellationToken cancellationToken = default);
}
