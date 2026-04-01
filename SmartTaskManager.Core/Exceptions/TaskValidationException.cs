namespace SmartTaskManager.Core.Exceptions;

public sealed class TaskValidationException : Exception
{
    public TaskValidationException(string message)
        : base(message)
    {
    }
}
