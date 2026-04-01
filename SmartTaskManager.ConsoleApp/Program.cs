using SmartTaskManager.Core.Exceptions;
using SmartTaskManager.Core.Models;
using SmartTaskManager.Core.Services;

var taskManager = new UserTaskManager();
var dataFilePath = Path.Combine(AppContext.BaseDirectory, "Data", "tasks.json");

await taskManager.LoadFromFileAsync(dataFilePath);
Console.WriteLine($"Loaded {taskManager.ListTasks().Count} task(s) from storage.");

var exitRequested = false;
while (!exitRequested)
{
	PrintMenu();
	var choice = Console.ReadLine();

	try
	{
		switch (choice)
		{
			case "1":
				AddTask(taskManager);
				break;
			case "2":
				UpdateTask(taskManager);
				break;
			case "3":
				DeleteTask(taskManager);
				break;
			case "4":
				PrintTasks(taskManager.ListTasks());
				break;
			case "5":
				ListByCategory(taskManager);
				break;
			case "6":
				ListByCompletionStatus(taskManager);
				break;
			case "7":
				ListByDueDateRange(taskManager);
				break;
			case "8":
				MarkTaskComplete(taskManager);
				break;
			case "9":
				await taskManager.SaveToFileAsync(dataFilePath);
				Console.WriteLine("Tasks saved successfully.");
				break;
			case "0":
				await taskManager.SaveToFileAsync(dataFilePath);
				Console.WriteLine("Tasks saved. Exiting application.");
				exitRequested = true;
				break;
			default:
				Console.WriteLine("Invalid menu option.");
				break;
		}
	}
	catch (TaskValidationException ex)
	{
		Console.WriteLine($"Validation error: {ex.Message}");
	}
	catch (TaskNotFoundException ex)
	{
		Console.WriteLine($"Task error: {ex.Message}");
	}
	catch (IOException ex)
	{
		Console.WriteLine($"I/O error: {ex.Message}");
	}
	catch (Exception ex)
	{
		Console.WriteLine($"Unexpected error: {ex.Message}");
	}
	finally
	{
		Console.WriteLine();
	}
}

static void PrintMenu()
{
	Console.WriteLine("=== SmartTask Manager ===");
	Console.WriteLine("1. Add task");
	Console.WriteLine("2. Update task");
	Console.WriteLine("3. Delete task");
	Console.WriteLine("4. List all tasks");
	Console.WriteLine("5. List by category");
	Console.WriteLine("6. List by completion status");
	Console.WriteLine("7. List by due date range");
	Console.WriteLine("8. Mark task complete");
	Console.WriteLine("9. Save tasks");
	Console.WriteLine("0. Save and exit");
	Console.Write("Select an option: ");
}

static void AddTask(UserTaskManager taskManager)
{
	var task = ReadTaskDetails();
	var createdTask = taskManager.AddTask(task);
	Console.WriteLine($"Task created with id {createdTask.Id}.");
}

static void UpdateTask(UserTaskManager taskManager)
{
	var id = ReadInt("Enter task id to update: ");
	var (title, description, category, dueDate) = ReadCommonDetails();
	var updatedTask = taskManager.UpdateTask(id, title, description, category, dueDate);
	Console.WriteLine($"Task {updatedTask.Id} updated.");
}

static void DeleteTask(UserTaskManager taskManager)
{
	var id = ReadInt("Enter task id to delete: ");
	taskManager.DeleteTask(id);
	Console.WriteLine($"Task {id} deleted.");
}

static void MarkTaskComplete(UserTaskManager taskManager)
{
	var id = ReadInt("Enter task id to mark complete: ");
	var completedTask = taskManager.MarkComplete(id);
	Console.WriteLine($"Task {completedTask.Id} marked as complete.");
}

static void ListByCategory(UserTaskManager taskManager)
{
	Console.Write("Enter category: ");
	var category = Console.ReadLine() ?? string.Empty;
	var tasks = taskManager.ListByCategory(category);
	PrintTasks(tasks);
}

static void ListByCompletionStatus(UserTaskManager taskManager)
{
	Console.Write("Show completed tasks only? (y/n): ");
	var answer = Console.ReadLine();
	var isCompleted = string.Equals(answer, "y", StringComparison.OrdinalIgnoreCase);
	var tasks = taskManager.ListByCompletionStatus(isCompleted);
	PrintTasks(tasks);
}

static void ListByDueDateRange(UserTaskManager taskManager)
{
	var from = ReadDate("Enter from date (yyyy-MM-dd): ");
	var to = ReadDate("Enter to date (yyyy-MM-dd): ");

	if (from > to)
	{
		Console.WriteLine("From date cannot be after to date.");
		return;
	}

	var tasks = taskManager.ListByDueDateRange(from, to);
	PrintTasks(tasks);
}

static TaskItem ReadTaskDetails()
{
	Console.Write("Task type (work/personal): ");
	var taskType = Console.ReadLine() ?? string.Empty;
	var (title, description, category, dueDate) = ReadCommonDetails();

	TaskItem task = string.Equals(taskType, "work", StringComparison.OrdinalIgnoreCase)
		? new WorkTask()
		: new PersonalTask();

	task.UpdateDetails(title, description, category, dueDate);
	return task;
}

static (string title, string description, string category, DateTime dueDate) ReadCommonDetails()
{
	string title;
	do
	{
		Console.Write("Title: ");
		title = Console.ReadLine() ?? string.Empty;
		if (string.IsNullOrWhiteSpace(title))
		{
			Console.WriteLine("Title cannot be empty.");
		}
	} while (string.IsNullOrWhiteSpace(title));

	Console.Write("Description: ");
	var description = Console.ReadLine() ?? string.Empty;

	Console.Write("Category: ");
	var category = Console.ReadLine() ?? string.Empty;

	var dueDate = ReadDate("Due date (yyyy-MM-dd): ");

	return (title, description, category, dueDate);
}

static int ReadInt(string prompt)
{
	while (true)
	{
		Console.Write(prompt);
		if (int.TryParse(Console.ReadLine(), out var value) && value > 0)
		{
			return value;
		}

		Console.WriteLine("Please enter a valid positive number.");
	}
}

static DateTime ReadDate(string prompt)
{
	while (true)
	{
		Console.Write(prompt);
		if (DateTime.TryParse(Console.ReadLine(), out var dueDate))
		{
			return dueDate;
		}

		Console.WriteLine("Invalid date. Use a valid date value.");
	}
}

static void PrintTasks(IReadOnlyList<TaskItem> tasks)
{
	if (tasks.Count == 0)
	{
		Console.WriteLine("No tasks found.");
		return;
	}

	foreach (var task in tasks)
	{
		Console.WriteLine($"[{task.Id}] {task.Title} | Category: {task.Category} | Due: {task.DueDate:yyyy-MM-dd} | Completed: {task.IsCompleted}");
		if (!string.IsNullOrWhiteSpace(task.Description))
		{
			Console.WriteLine($"    Description: {task.Description}");
		}
	}
}
