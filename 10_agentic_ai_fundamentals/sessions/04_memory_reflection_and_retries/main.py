"""Session 04 - Memory, reflection and retries.

Goal: three features that make agents reliable.
    1. Memory      - short-term (recent chat) + long-term (facts saved to a file)
    2. Retries     - when a tool fails, wait and try again (exponential backoff)
    3. Reflection  - a "critic" checks the draft answer; if it fails, revise it
Run: python main.py
"""

import json
import random
import time
from collections import deque
from pathlib import Path

MEMORY_FILE = Path(__file__).parent / "long_term_memory.json"


# ---------- 1. Memory ----------
class ShortTermMemory:
    def __init__(self, size: int = 4) -> None:
        self.messages: deque = deque(maxlen=size)      # oldest messages fall off

    def add(self, role: str, text: str) -> None:
        self.messages.append(f"{role}: {text}")


class LongTermMemory:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.facts: dict = json.loads(path.read_text()) if path.exists() else {}

    def remember(self, key: str, value: str) -> None:
        self.facts[key] = value
        self.path.write_text(json.dumps(self.facts, indent=2))

    def recall(self, text: str) -> list[str]:
        return [f"{k}: {v}" for k, v in self.facts.items() if k in text.lower()]


# ---------- 2. Retries ----------
def flaky_weather_api(city: str) -> str:
    if random.random() < 0.6:                          # fails 60% of the time
        raise ConnectionError("API timeout")
    return f"{city}: 29°C, sunny"


def with_retries(func, *args, attempts: int = 5, base_delay: float = 0.1):
    for attempt in range(1, attempts + 1):
        try:
            return func(*args)
        except ConnectionError as err:
            delay = base_delay * 2 ** (attempt - 1)    # 0.1, 0.2, 0.4 ...
            print(f"   attempt {attempt} failed ({err}), retrying in {delay:.1f}s")
            time.sleep(delay)
    return "Service unavailable, please try later."


# ---------- 3. Reflection ----------
def draft_answer(question: str, version: int) -> str:
    drafts = [
        "Python is a language.",
        "Python is a high-level programming language. Example: print('hello'). "
        "It is popular for AI because of libraries like PyTorch.",
    ]
    return drafts[min(version, 1)]


def critic(answer: str) -> list[str]:
    problems = []
    if len(answer.split()) < 12:
        problems.append("too short")
    if "example" not in answer.lower():
        problems.append("no example")
    return problems


def reflect_and_answer(question: str, max_rounds: int = 3) -> str:
    for round_number in range(max_rounds):
        answer = draft_answer(question, round_number)
        problems = critic(answer)
        print(f"   draft {round_number + 1}: {answer!r}")
        if not problems:
            print("   critic: looks good")
            return answer
        print(f"   critic: {problems} -> revise")
    return answer


def main() -> None:
    random.seed(3)
    print("=== 1. Memory ===")
    short = ShortTermMemory(size=3)
    for i, text in enumerate(["hi", "I am Ravi", "I like cricket", "what's new?"]):
        short.add("user", text)
    print("Short-term (last 3 only):", list(short.messages))

    long_term = LongTermMemory(MEMORY_FILE)
    long_term.remember("name", "Ravi")
    long_term.remember("favourite sport", "cricket")
    print("Long-term recall for 'what is my name?':", long_term.recall("what is my name?"))
    print("(Saved in", MEMORY_FILE.name, "- survives restarts)")

    print("\n=== 2. Retries ===")
    print("Result:", with_retries(flaky_weather_api, "Mumbai"))

    print("\n=== 3. Reflection ===")
    final = reflect_and_answer("What is Python?")
    print("Final answer:", final)

    MEMORY_FILE.unlink()


if __name__ == "__main__":
    main()
