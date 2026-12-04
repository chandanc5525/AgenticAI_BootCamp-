"""Session 04 - Serving an LLM and managing the context window.

Goal:
    1. Every model has a context limit (e.g. 4096 tokens). Long chats must be trimmed.
    2. Wrap the LLM in a FastAPI endpoint so other apps can call it.
Run:
    python main.py            -> context-trimming demo
    python main.py --serve    -> start API at http://127.0.0.1:8000/docs
"""

import os
import re
import sys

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


def count_tokens(text: str) -> int:
    """Rough rule of thumb: 1 token is about 4 characters of English."""
    return max(1, len(text) // 4)


def ask_llm(messages: list[dict]) -> str:
    try:
        return chat_completion(messages)["content"]
    except httpx.HTTPError:
        return f"(offline demo reply to: {messages[-1]['content'][:40]})"


class ChatSession:
    """Keeps history but drops the oldest turns when the token budget is exceeded."""

    def __init__(self, system_prompt: str, max_tokens: int = 60) -> None:
        self.system = {"role": "system", "content": system_prompt}
        self.history: list[dict] = []
        self.max_tokens = max_tokens

    def total_tokens(self) -> int:
        return sum(count_tokens(m["content"]) for m in [self.system, *self.history])

    def trim(self) -> None:
        while self.total_tokens() > self.max_tokens and len(self.history) > 1:
            dropped = self.history.pop(0)          # remove the oldest message
            print(f"   [trimmed] {dropped['role']}: {dropped['content'][:30]}...")

    def send(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})
        self.trim()
        reply = ask_llm([self.system, *self.history])
        self.history.append({"role": "assistant", "content": reply})
        return reply


def context_demo() -> None:
    session = ChatSession("You are a concise assistant.", max_tokens=60)
    questions = [
        "My name is Asha and I am learning about agents.",
        "Can you explain what a tool call is in an AI agent system?",
        "And what is the difference between memory and context?",
        "What is my name?",
    ]
    for q in questions:
        print(f"\nUser: {q}")
        print("Bot: ", session.send(q)[:120])
        print(f"   tokens in context: {session.total_tokens()} / {session.max_tokens}")
    print("\nNotice: the first message was trimmed, so the model may forget the name.")


def serve() -> None:
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Mini LLM API")

    class ChatRequest(BaseModel):
        message: str
        system: str = "You are a helpful assistant."

    @app.post("/chat")
    def chat_endpoint(req: ChatRequest) -> dict:
        messages = [{"role": "system", "content": req.system},
                    {"role": "user", "content": req.message}]
        return {"reply": ask_llm(messages), "prompt_tokens": count_tokens(req.message)}

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve()
    else:
        context_demo()
