"""Session 03 - Local LLM inference with Ollama (OpenAI-compatible API).

Ollama serves local models through the SAME API format as OpenAI:
    BASE_URL=http://localhost:11434/v1
    API_KEY=ollama            (any text works; Ollama does not check it)
    MODEL=qwen3:1.7b
So the code you write here also works with OpenAI, Groq, Together, vLLM, LM Studio...
just change the three settings.
Setup (once):
    1. Install Ollama from https://ollama.com
    2. ollama pull qwen3:1.7b
Run: python main.py
"""

import json
import os
import re

import httpx

try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "qwen3:1.7b")
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def clean(text: str) -> str:
    """qwen3 can show its reasoning inside <think>...</think>. Keep only the answer."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def list_models() -> list[str]:
    response = httpx.get(f"{BASE_URL}/models", headers=HEADERS, timeout=5)
    response.raise_for_status()
    return [m["id"] for m in response.json()["data"]]


def chat(messages: list[dict], temperature: float = 0.7) -> str:
    """POST /chat/completions - send the whole conversation each time."""
    payload = {"model": MODEL, "messages": messages, "temperature": temperature}
    response = httpx.post(f"{BASE_URL}/chat/completions", json=payload,
                          headers=HEADERS, timeout=120)
    response.raise_for_status()
    return clean(response.json()["choices"][0]["message"]["content"])


def stream(prompt: str) -> None:
    """Print tokens as they arrive (Server-Sent Events: lines starting with 'data: ')."""
    payload = {"model": MODEL, "stream": True,
               "messages": [{"role": "user", "content": prompt}]}
    in_think = False
    with httpx.stream("POST", f"{BASE_URL}/chat/completions", json=payload,
                      headers=HEADERS, timeout=120) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            token = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            if "<think>" in token:
                in_think = True
            if not in_think:
                print(token, end="", flush=True)
            if "</think>" in token:
                in_think = False
    print()


def openai_sdk_demo() -> None:
    """The same call with the official OpenAI Python library (pip install openai)."""
    try:
        from openai import OpenAI
    except ImportError:
        print("(skipped - run 'pip install openai' to try the SDK version)")
        return
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    reply = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "Say hello in Hindi, one line."}])
    print(clean(reply.choices[0].message.content))


def main() -> None:
    print(f"BASE_URL={BASE_URL}  MODEL={MODEL}\n")
    try:
        models = list_models()
    except httpx.HTTPError:
        print(f"No LLM server reachable at {BASE_URL}.")
        print(f"Start Ollama ('ollama serve') and run: ollama pull {MODEL}")
        return

    print("Available models:", models)
    if MODEL not in models and f"{MODEL}:latest" not in models:
        print(f"Model '{MODEL}' not found. Run: ollama pull {MODEL}")
        return

    print("\n=== 1. Single question ===")
    print(chat([{"role": "user", "content": "Explain what an AI agent is in one sentence."}]))

    print("\n=== 2. Chat with history ===")
    messages = [
        {"role": "system", "content": "You are a friendly Python tutor. Keep answers short."},
        {"role": "user", "content": "What is a list?"},
    ]
    answer = chat(messages)
    print("Bot:", answer)
    messages += [{"role": "assistant", "content": answer},
                 {"role": "user", "content": "Show me a one-line example."}]
    print("Bot:", chat(messages))

    print("\n=== 3. Streaming ===")
    stream("Write a haiku about local LLMs.")

    print("\n=== 4. Same thing with the OpenAI SDK ===")
    openai_sdk_demo()


if __name__ == "__main__":
    main()
