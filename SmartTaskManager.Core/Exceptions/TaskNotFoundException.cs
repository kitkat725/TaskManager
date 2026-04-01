namespace SmartTaskManager.Core.Exceptions;

public sealed class TaskNotFoundException : Exception
{
    public TaskNotFoundException(int taskId)
        : base($"Task with id '{taskId}' does not exist.")
    {
    }
}
