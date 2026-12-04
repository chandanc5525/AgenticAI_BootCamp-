"""Session 05 - Running LLM experiments.

Goal: test several prompts x temperatures, measure latency and answer length,
and save every result to a CSV so experiments are repeatable.
Run: python main.py
"""

import csv
import os
import random
import re
import time
from pathlib import Path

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
RESULTS_FILE = Path(__file__).parent / "experiment_results.csv"

PROMPTS = {
    "plain": "What is RAG?",
    "role": "You are a senior AI engineer. What is RAG?",
    "format": "What is RAG? Answer in exactly 2 bullet points.",
}
TEMPERATURES = [0.0, 0.7, 1.2]


def ask_llm(prompt: str, temperature: float) -> str:
    try:
        return ask_model(prompt, temperature=temperature)
    except httpx.HTTPError:
        # Offline fallback so the experiment pipeline still runs in class
        time.sleep(0.05)
        words = "retrieval augmented generation fetches documents then answers".split()
        return " ".join(random.choices(words, k=int(10 + temperature * 15)))


def main() -> None:
    random.seed(0)
    rows = []
    for name, prompt in PROMPTS.items():
        for temp in TEMPERATURES:
            start = time.perf_counter()
            answer = ask_llm(prompt, temp)
            latency = time.perf_counter() - start
            rows.append({"prompt": name, "temperature": temp,
                         "latency_s": round(latency, 3), "words": len(answer.split()),
                         "answer": answer.replace("\n", " ")[:200]})
            print(f"{name:7} t={temp:<4} {latency:6.2f}s  {len(answer.split()):4d} words")

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved", len(rows), "rows to", RESULTS_FILE.name)

    print("\nAverage words per temperature:")
    for temp in TEMPERATURES:
        counts = [r["words"] for r in rows if r["temperature"] == temp]
        print(f"  t={temp}: {sum(counts) / len(counts):.1f}")


if __name__ == "__main__":
    main()
