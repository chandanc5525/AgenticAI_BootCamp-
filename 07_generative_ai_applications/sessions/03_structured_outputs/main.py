"""Session 03 - Structured outputs with Pydantic.

Goal: make the LLM return JSON, validate it with a Pydantic model,
and retry automatically when the output is invalid.
Run: python main.py
"""

import json
import os
import re

import httpx
from pydantic import BaseModel, Field, ValidationError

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


class JobPosting(BaseModel):
    title: str
    company: str
    location: str
    skills: list[str] = Field(min_length=1)
    years_experience: int = Field(ge=0, le=40)


TEXT = (
    "Infosys is hiring a Senior GenAI Engineer in Pune. You need 5+ years of "
    "experience with Python, LangChain and vector databases."
)

# Fake replies used when Ollama is not running: first one is broken on purpose
OFFLINE_REPLIES = iter([
    '{"title": "Senior GenAI Engineer", "company": "Infosys"}',
    json.dumps({"title": "Senior GenAI Engineer", "company": "Infosys", "location": "Pune",
                "skills": ["Python", "LangChain", "Vector databases"], "years_experience": 5}),
])


def ask_llm(prompt: str) -> str:
    try:
        return ask_model(prompt, temperature=0, response_format={"type": "json_object"})
    except httpx.HTTPError:
        return next(OFFLINE_REPLIES)


def extract(text: str, max_retries: int = 3) -> JobPosting:
    schema = json.dumps(JobPosting.model_json_schema(), indent=None)
    prompt = f"Extract the job details as JSON matching this schema:\n{schema}\n\nText: {text}"
    for attempt in range(1, max_retries + 1):
        raw = ask_llm(prompt)
        print(f"attempt {attempt} raw output: {raw}")
        try:
            return JobPosting.model_validate_json(raw)
        except ValidationError as err:
            print(f"  -> invalid: {err.error_count()} error(s). Retrying with feedback.\n")
            prompt += f"\n\nYour last answer was invalid:\n{err}\nFix it and return JSON only."
    raise RuntimeError("Could not get valid JSON from the model")


def main() -> None:
    job = extract(TEXT)
    print("\nValidated object:")
    print(job.model_dump_json(indent=2))
    print("\nNow it is a normal Python object ->", job.title, "|", job.skills[0])


if __name__ == "__main__":
    main()
