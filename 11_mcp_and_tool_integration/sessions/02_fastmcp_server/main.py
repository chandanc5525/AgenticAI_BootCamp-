"""Session 02 - Build an MCP server with FastMCP.

An MCP server offers three things to any AI app (Claude Desktop, Cursor, your agent):
    tools      - functions the model can call       (@mcp.tool)
    resources  - read-only data the app can load    (@mcp.resource)
    prompts    - reusable prompt templates          (@mcp.prompt)
Setup:  pip install fastmcp
Run:
    python main.py              -> starts the server on stdio (it waits for a client;
                                   session 03 connects to it). Stop with Ctrl+C.
    python main.py --http       -> starts on http://127.0.0.1:8000/mcp
    fastmcp dev main.py         -> opens the MCP Inspector in your browser to test it
"""

import sys
from datetime import datetime

from fastmcp import FastMCP

mcp = FastMCP("bootcamp-server")

COURSES = {
    "agentic-ai": {"weeks": 16, "level": "intermediate", "seats_left": 4},
    "python-basics": {"weeks": 4, "level": "beginner", "seats_left": 12},
}


# ---------- Tools ----------
@mcp.tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@mcp.tool
def course_info(course_id: str) -> dict:
    """Get duration, level and free seats for a course id like 'agentic-ai'."""
    return COURSES.get(course_id, {"error": f"Unknown course. Try: {list(COURSES)}"})


@mcp.tool
def current_time() -> str:
    """Return the server's current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# ---------- Resources ----------
@mcp.resource("courses://list")
def list_courses() -> str:
    """All course ids, one per line."""
    return "\n".join(COURSES)


@mcp.resource("courses://{course_id}/syllabus")
def syllabus(course_id: str) -> str:
    """A short syllabus for one course (a resource template with a parameter)."""
    return f"Syllabus for {course_id}: week 1 basics, week 2 projects, final demo."


# ---------- Prompts ----------
@mcp.prompt
def explain_topic(topic: str, level: str = "beginner") -> str:
    """Prompt template for explaining a topic at a chosen level."""
    return f"Explain {topic} to a {level} in 5 bullet points with one code example."


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="http", host="127.0.0.1", port=8000)
    else:
        mcp.run(show_banner=False)          # stdio transport (default)
