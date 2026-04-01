using SmartTaskManager.Core.Exceptions;

namespace SmartTaskManager.Core.Models;

public sealed class PersonalTask : TaskItem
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

        if (string.IsNullOrWhiteSpace(Category))
        {
            Category = "Personal";
        }
    }
}
