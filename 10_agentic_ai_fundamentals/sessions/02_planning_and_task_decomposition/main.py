"""Session 02 - Planning and task decomposition (Plan-and-Execute).

Goal: for bigger tasks, first ask the LLM for a PLAN (list of small steps),
then EXECUTE each step, passing results forward. If a step fails, re-plan.
Run: python main.py
"""

import json
import os
import re
from dataclasses import dataclass

import httpx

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

PLANNER_PROMPT = """Break this goal into 3-5 short, ordered steps.
Return JSON: {{"steps": ["step 1", "step 2", ...]}}
Goal: {goal}"""


@dataclass
class Step:
    description: str
    status: str = "pending"      # pending -> done / failed
    result: str = ""


def llm(prompt: str, as_json: bool = False) -> str:
    try:
        options = {"response_format": {"type": "json_object"}} if as_json else {}
        return ask_model(prompt, **options)
    except httpx.HTTPError:
        if as_json:
            return json.dumps({"steps": [
                "List the topics a beginner Python workshop needs",
                "Split the topics into a 3-hour schedule",
                "Write one hands-on exercise per topic",
                "Prepare a short checklist of setup instructions",
            ]})
        return f"(done) {prompt.splitlines()[-1][:70]}"


def make_plan(goal: str) -> list[Step]:
    raw = llm(PLANNER_PROMPT.format(goal=goal), as_json=True)
    steps = json.loads(raw).get("steps", [])
    return [Step(s) for s in steps]


def execute(step: Step, goal: str, previous: list[Step]) -> None:
    context = "\n".join(f"- {s.description}: {s.result}" for s in previous if s.status == "done")
    prompt = (f"Overall goal: {goal}\nCompleted so far:\n{context or '- nothing yet'}\n"
              f"Now do this step and reply briefly:\n{step.description}")
    try:
        step.result = llm(prompt)
        step.status = "done"
    except Exception as err:          # a real tool could fail here
        step.result, step.status = str(err), "failed"


def show(plan: list[Step]) -> None:
    icons = {"pending": "[ ]", "done": "[x]", "failed": "[!]"}
    for i, s in enumerate(plan, 1):
        print(f"  {icons[s.status]} {i}. {s.description}")


def main() -> None:
    goal = "Prepare a 3-hour beginner Python workshop"
    print("GOAL:", goal)
    plan = make_plan(goal)
    print("\nPLAN:")
    show(plan)

    for step in plan:
        print(f"\n>> Executing: {step.description}")
        execute(step, goal, plan)
        print("   ", step.result[:150])
        if step.status == "failed":
            print("Step failed - in a real agent we would ask the planner to re-plan here.")
            break

    print("\nFINAL STATUS:")
    show(plan)


if __name__ == "__main__":
    main()
