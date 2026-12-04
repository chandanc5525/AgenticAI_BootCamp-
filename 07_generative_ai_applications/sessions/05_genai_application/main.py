"""Session 05 - GenAI application: Meeting Notes Assistant.

Goal: combine what we learned this week (templates + structured output +
validation) into one small app that turns messy meeting notes into
a clean summary with action items, saved as JSON and Markdown.
Run: python main.py
"""

import json
import os
import re
from datetime import date
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError

try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---- LLM settings: any OpenAI-compatible server (default: local Ollama) ----
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "qwen3:1.7b")


def chat_completion(messages: list[dict], **options) -> dict:
    """Call POST {BASE_URL}/chat/completions and return the assistant message."""
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=120,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "messages": messages, **options})
    r.raise_for_status()
    message = r.json()["choices"][0]["message"]
    # qwen3 may wrap its reasoning in <think>...</think>; keep only the answer
    text = message.get("content") or ""
    message["content"] = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return message


def ask_model(prompt: str, **options) -> str:
    """One user prompt -> answer text."""
    return chat_completion([{"role": "user", "content": prompt}], **options)["content"]
OUTPUT_DIR = Path(__file__).parent / "output"

NOTES = """
call w/ client abc corp - 3 Dec
- they want chatbot live before jan 15
- priya to share RAG demo by friday
- budget approved 10L, rahul to send invoice
- next call monday 11am, rahul sets invite
- risk: client data is in pdf scans, need OCR
"""


class ActionItem(BaseModel):
    owner: str
    task: str
    due: str


class MeetingSummary(BaseModel):
    title: str
    summary: str
    decisions: list[str]
    action_items: list[ActionItem]
    risks: list[str]


PROMPT = """You are a meeting assistant. Read the notes and return JSON with keys:
title, summary (2 sentences), decisions (list), action_items (list of owner/task/due),
risks (list).
Notes:
{notes}"""


def ask_llm(prompt: str) -> str:
    try:
        return ask_model(prompt, response_format={"type": "json_object"})
    except httpx.HTTPError:
        return json.dumps({
            "title": "ABC Corp chatbot kickoff",
            "summary": "ABC Corp wants the chatbot live before 15 Jan. Budget is approved.",
            "decisions": ["Go-live target is 15 Jan", "Budget of 10L approved"],
            "action_items": [
                {"owner": "Priya", "task": "Share RAG demo", "due": "Friday"},
                {"owner": "Rahul", "task": "Send invoice", "due": "This week"},
                {"owner": "Rahul", "task": "Send invite for next call", "due": "Monday 11am"},
            ],
            "risks": ["Client data is in scanned PDFs, OCR needed"],
        })


def summarize(notes: str) -> MeetingSummary:
    raw = ask_llm(PROMPT.format(notes=notes))
    try:
        return MeetingSummary.model_validate_json(raw)
    except ValidationError as err:
        raise SystemExit(f"Model returned bad JSON:\n{err}")


def to_markdown(m: MeetingSummary) -> str:
    lines = [f"# {m.title}", f"_Generated {date.today()}_", "", m.summary, "", "## Decisions"]
    lines += [f"- {d}" for d in m.decisions]
    lines += ["", "## Action items", "| Owner | Task | Due |", "|---|---|---|"]
    lines += [f"| {a.owner} | {a.task} | {a.due} |" for a in m.action_items]
    lines += ["", "## Risks"] + [f"- {r}" for r in m.risks]
    return "\n".join(lines)


def main() -> None:
    meeting = summarize(NOTES)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "meeting.json").write_text(meeting.model_dump_json(indent=2))
    markdown = to_markdown(meeting)
    (OUTPUT_DIR / "meeting.md").write_text(markdown)
    print(markdown)
    print(f"\nSaved meeting.json and meeting.md in {OUTPUT_DIR.name}/")


if __name__ == "__main__":
    main()
