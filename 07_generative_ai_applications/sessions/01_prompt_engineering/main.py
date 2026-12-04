"""Session 01 - Prompt engineering.

Goal: see how the SAME question gives better answers with better prompts.
Techniques: zero-shot, role, few-shot, step-by-step (chain of thought),
and output-format instructions.
Run: python main.py   (uses Ollama if running, otherwise prints the prompts only)
"""

import os
import re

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

REVIEW = "The delivery was late but the product quality is excellent."

PROMPTS = {
    "1. zero-shot": f"Classify the sentiment of this review: {REVIEW}",

    "2. role": (
        "You are an expert customer-experience analyst.\n"
        f"Classify the sentiment of this review: {REVIEW}"
    ),

    "3. few-shot": (
        "Classify each review as positive, negative or mixed.\n"
        "Review: Great phone, fast charging. -> positive\n"
        "Review: Broke after two days. -> negative\n"
        "Review: Nice screen but battery is weak. -> mixed\n"
        f"Review: {REVIEW} ->"
    ),

    "4. step-by-step": (
        f"Review: {REVIEW}\n"
        "First list the positive points, then the negative points, "
        "then give the final sentiment."
    ),

    "5. format": (
        f"Review: {REVIEW}\n"
        'Reply ONLY with JSON like {"sentiment": "...", "reason": "..."}'
    ),
}


def ask_llm(prompt: str) -> str | None:
    try:
        return ask_model(prompt, temperature=0)
    except httpx.HTTPError:
        return None


def main() -> None:
    for name, prompt in PROMPTS.items():
        print("=" * 60)
        print(name.upper())
        print("-" * 60)
        print(prompt)
        answer = ask_llm(prompt)
        print("\n>>> MODEL:", answer if answer else "(LLM server not running - prompt shown only)")
    print("\nTip: compare the answers. Few-shot and format prompts are the most predictable.")


if __name__ == "__main__":
    main()
