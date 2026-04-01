using SmartTaskManager.Core.Exceptions;

namespace SmartTaskManager.Core.Models;

public sealed class WorkTask : TaskItem
{
    public override void Validate()
    {
        if (string.IsNullOrWhiteSpace(Title))
        {
            throw new TaskValidationException("Task title cannot be empty.");
        }

        if (DueDate == default)
        {
            throw new TaskValidationException("Due date is required.");
        }

        if (DueDate.Date < DateTime.Today)
        {
            throw new TaskValidationException("Work task due date cannot be in the past.");
        }

        Category = "Work";
    }
}
