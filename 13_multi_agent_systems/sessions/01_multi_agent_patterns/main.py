"""Session 01 - Multi-agent patterns.

Why several agents? Each one gets a small, clear job and its own prompt,
which is easier to test and improve than one giant prompt.
Three common patterns, in plain Python:
    1. Pipeline  - A -> B -> C, each improves the previous output
    2. Router    - a dispatcher sends the task to ONE specialist
    3. Debate    - two agents argue, a judge decides
Run: python main.py   (Ollama optional)
"""

import os
import re
from dataclasses import dataclass
from typing import Callable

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


@dataclass
class Agent:
    name: str
    role: str                                   # the system prompt
    offline: Callable[[str], str]               # used when no LLM is running

    def run(self, task: str) -> str:
        try:
            reply = chat_completion([{"role": "system", "content": self.role},
                                     {"role": "user", "content": task}])["content"]
        except httpx.HTTPError:
            reply = self.offline(task)
        print(f"  [{self.name}] {reply[:110]}")
        return reply


# ---------- 1. Pipeline ----------
researcher = Agent("researcher", "List 3 key facts about the topic.",
                   lambda t: "Facts: agents use tools; agents loop; agents need guardrails.")
writer = Agent("writer", "Turn the facts into one friendly paragraph.",
               lambda t: "AI agents are programs that use tools in a loop, safely guarded.")
editor = Agent("editor", "Fix grammar and make it shorter.",
               lambda t: "AI agents use tools in a loop - with guardrails.")

# ---------- 2. Router ----------
specialists = {
    "maths": Agent("maths-tutor", "You teach maths.", lambda t: "Use the formula area = l x w."),
    "code": Agent("code-tutor", "You teach Python.", lambda t: "Use a for loop: for x in items:"),
    "general": Agent("general", "You answer anything.", lambda t: "Good question! Here's a tip..."),
}


def router(task: str) -> str:
    text = task.lower()
    if any(w in text for w in ("area", "sum", "equation", "%")):
        return "maths"
    if any(w in text for w in ("python", "loop", "function", "code")):
        return "code"
    return "general"


# ---------- 3. Debate ----------
optimist = Agent("optimist", "Argue FOR the idea in 2 sentences.",
                 lambda t: "Remote work saves commute time and widens hiring.")
pessimist = Agent("pessimist", "Argue AGAINST the idea in 2 sentences.",
                  lambda t: "Remote work weakens mentoring and team culture.")
judge = Agent("judge", "Read both sides and give a balanced verdict in 1 sentence.",
              lambda t: "Verdict: hybrid work keeps the benefits while protecting mentoring.")


def main() -> None:
    print("=== 1. PIPELINE ===")
    output = "AI agents"
    for agent in (researcher, writer, editor):
        output = agent.run(output)

    print("\n=== 2. ROUTER ===")
    for task in ["How do I find the area of a room?", "How to write a loop in Python?"]:
        choice = router(task)
        print(f"  task: {task} -> {choice}")
        specialists[choice].run(task)

    print("\n=== 3. DEBATE ===")
    topic = "Should companies stay fully remote?"
    pro, con = optimist.run(topic), pessimist.run(topic)
    judge.run(f"Topic: {topic}\nFOR: {pro}\nAGAINST: {con}")


if __name__ == "__main__":
    main()
