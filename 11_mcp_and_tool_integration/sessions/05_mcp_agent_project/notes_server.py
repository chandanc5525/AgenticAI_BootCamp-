"""A small MCP server for the session 05 agent: a to-do / notes manager.
Started automatically by main.py. You can also run it alone: python notes_server.py
"""

from fastmcp import FastMCP

mcp = FastMCP("notes-server")
TASKS: list[dict] = [
    {"id": 1, "title": "Prepare RAG demo", "done": False},
    {"id": 2, "title": "Send invoice to client", "done": True},
]


@mcp.tool
def list_tasks(only_open: bool = False) -> list[dict]:
    """List all tasks. Set only_open=true to hide finished tasks."""
    return [t for t in TASKS if not (only_open and t["done"])]


@mcp.tool
def add_task(title: str) -> dict:
    """Add a new task with the given title."""
    task = {"id": len(TASKS) + 1, "title": title, "done": False}
    TASKS.append(task)
    return task


@mcp.tool
def complete_task(task_id: int) -> str:
    """Mark the task with this id as done."""
    for t in TASKS:
        if t["id"] == task_id:
            t["done"] = True
            return f"Task {task_id} completed"
    return f"No task with id {task_id}"


if __name__ == "__main__":
    mcp.run(show_banner=False)
