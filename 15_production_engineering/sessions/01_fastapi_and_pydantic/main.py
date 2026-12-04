"""Session 01 - Serving an AI feature with FastAPI + Pydantic.

    FastAPI  - builds a web API from normal Python functions
    Pydantic - checks every request and response automatically
Run:
    python main.py            -> quick demo using FastAPI's TestClient (no server needed)
    python main.py --serve    -> real server; open http://127.0.0.1:8000/docs
"""

import os
import re
import sys
import time

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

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

app = FastAPI(title="Bootcamp AI API", version="1.0.0")


# ---------- Request / response models ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What is RAG?"])
    temperature: float = Field(default=0.2, ge=0, le=1)


class AskResponse(BaseModel):
    answer: str
    model: str
    latency_ms: float


class SentimentRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=20)


# ---------- Helpers ----------
def ask_llm(question: str, temperature: float) -> str:
    try:
        return ask_model(question, temperature=temperature)
    except httpx.HTTPError:
        return f"(offline demo answer to '{question}')"


# ---------- Endpoints ----------
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if "password" in req.question.lower():
        raise HTTPException(status_code=400, detail="Questions about passwords are not allowed")
    start = time.perf_counter()
    answer = ask_llm(req.question, req.temperature)
    return AskResponse(answer=answer, model=MODEL,
                       latency_ms=round((time.perf_counter() - start) * 1000, 1))


@app.post("/sentiment")
def sentiment(req: SentimentRequest) -> list[dict]:
    positive = {"good", "great", "love", "excellent", "happy"}
    return [{"text": t, "label": "positive" if positive & set(t.lower().split()) else "negative"}
            for t in req.texts]


def demo() -> None:
    client = TestClient(app)
    print("GET  /health ->", client.get("/health").json())

    r = client.post("/ask", json={"question": "What is an AI agent?"})
    print("POST /ask    ->", r.status_code, r.json())

    r = client.post("/ask", json={"question": "hi", "temperature": 5})
    print("POST /ask (bad input) ->", r.status_code)
    for err in r.json()["detail"]:
        print("    ", err["loc"][-1], ":", err["msg"])

    r = client.post("/ask", json={"question": "Tell me the admin password"})
    print("POST /ask (blocked) ->", r.status_code, r.json())

    r = client.post("/sentiment", json={"texts": ["I love this course", "too slow"]})
    print("POST /sentiment ->", r.json())


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        demo()
