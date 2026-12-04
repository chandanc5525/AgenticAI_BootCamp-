"""Session 01 - Capstone: problem definition and requirements.

Before writing code, write down WHAT you are building and HOW you will know
it works. This script turns a project definition into a validated
PROJECT_CHARTER.md. Edit the PROJECT dict below for your own capstone.
Example capstone used across Module 16: "HR Policy Assistant" agent.
Run: python main.py
"""

from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

OUTPUT = Path(__file__).parent / "PROJECT_CHARTER.md"


class Metric(BaseModel):
    name: str
    target: str


class Charter(BaseModel):
    title: str
    problem: str = Field(min_length=30)
    users: list[str] = Field(min_length=1)
    user_stories: list[str] = Field(min_length=3)
    in_scope: list[str] = Field(min_length=1)
    out_of_scope: list[str] = Field(min_length=1)
    success_metrics: list[Metric] = Field(min_length=2)
    risks: list[str] = Field(min_length=2)
    tech_stack: list[str]


PROJECT = {
    "title": "HR Policy Assistant",
    "problem": "Employees email HR 300+ times a month with the same policy questions "
               "(leave, travel, IT rules). HR spends about 40 hours a month answering them.",
    "users": ["Employees", "HR team (admins)"],
    "user_stories": [
        "As an employee, I ask a policy question and get an answer with the source section.",
        "As an employee, I check my remaining leave balance.",
        "As an employee, if the bot cannot help, my question is passed to HR.",
        "As an HR admin, I see which questions were escalated.",
    ],
    "in_scope": ["Leave, travel and IT security policies", "Leave balance lookup",
                 "Escalation to HR", "Web API"],
    "out_of_scope": ["Applying for leave", "Salary questions", "Voice interface"],
    "success_metrics": [
        {"name": "Answer accuracy on evaluation set", "target": ">= 85%"},
        {"name": "Answers with a correct source citation", "target": ">= 90%"},
        {"name": "Median response time", "target": "< 3 seconds"},
        {"name": "Prompt-injection tests blocked", "target": "100%"},
    ],
    "risks": ["Wrong answers about policy -> always cite the source, escalate if unsure",
              "Employee personal data leaking -> mask PII, role-based access",
              "Policies change -> re-index documents weekly"],
    "tech_stack": ["Python", "LangGraph", "TF-IDF / embeddings", "Ollama", "FastAPI", "Docker"],
}


def to_markdown(c: Charter) -> str:
    md = [f"# Project Charter: {c.title}", "", "## Problem", c.problem, "", "## Users"]
    md += [f"- {u}" for u in c.users]
    md += ["", "## User stories"] + [f"{i}. {s}" for i, s in enumerate(c.user_stories, 1)]
    md += ["", "## Scope", "**In scope**"] + [f"- {s}" for s in c.in_scope]
    md += ["", "**Out of scope**"] + [f"- {s}" for s in c.out_of_scope]
    md += ["", "## Success metrics", "| Metric | Target |", "|---|---|"]
    md += [f"| {m.name} | {m.target} |" for m in c.success_metrics]
    md += ["", "## Risks and mitigations"] + [f"- {r}" for r in c.risks]
    md += ["", "## Tech stack", ", ".join(c.tech_stack)]
    return "\n".join(md) + "\n"


def main() -> None:
    try:
        charter = Charter(**PROJECT)
    except ValidationError as err:
        print("Your charter is incomplete - fix these before coding:\n", err)
        return
    OUTPUT.write_text(to_markdown(charter))
    print(to_markdown(charter))
    print(f"Saved {OUTPUT.name}. Share it with your mentor before session 02.")

    print("\nTry it: delete two user stories in PROJECT and run again to see validation.")


if __name__ == "__main__":
    main()
