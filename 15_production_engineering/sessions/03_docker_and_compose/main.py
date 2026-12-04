"""Session 03 - Docker and Docker Compose.

This folder is a tiny, ready-to-containerise AI API:
    main.py             - the FastAPI app (reads ALL settings from environment variables)
    requirements.txt    - exact libraries the container installs
    Dockerfile          - recipe to build the image
    docker-compose.yml  - runs the API + Ollama together with one command
    .dockerignore       - keeps junk out of the image
Run locally:   python main.py            (demo)   |   python main.py --serve
Run in Docker: docker compose up --build  ->  http://localhost:8000/docs
               docker compose exec ollama ollama pull qwen3:1.7b   (first time only)
"""

import os
import re
import socket
import sys

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

# 12-factor rule: configuration comes from the environment, not from code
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
APP_ENV = os.getenv("APP_ENV", "development")

app = FastAPI(title="Dockerised AI API")


class Question(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "env": APP_ENV, "container": socket.gethostname()}


@app.post("/ask")
def ask(body: Question) -> dict:
    try:
        return {"answer": ask_model(body.question), "model": MODEL}
    except httpx.HTTPError as err:
        return {"answer": None, "error": f"LLM not reachable at {BASE_URL}: {err}"}


def demo() -> None:
    from fastapi.testclient import TestClient

    client = TestClient(app)
    print("Settings read from environment:")
    print(f"  BASE_URL={BASE_URL}\n  MODEL={MODEL}\n  APP_ENV={APP_ENV}\n")
    print("/health ->", client.get("/health").json())
    print("/ask    ->", client.post("/ask", json={"question": "Say hi"}).json())
    print("\nNext: docker compose up --build")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)   # 0.0.0.0 so Docker can reach it
    else:
        demo()
