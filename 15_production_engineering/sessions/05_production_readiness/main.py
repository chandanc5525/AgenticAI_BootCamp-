"""Session 05 - Production readiness.

Before going live, an AI service needs a few safety nets:
    1. Validated settings  - app refuses to start with bad config
    2. Rate limiting       - one user cannot flood the API (token bucket)
    3. Liveness/readiness  - /health (process alive) vs /ready (dependencies OK)
    4. Safe errors         - users get a clean message, details go to the logs
    5. Readiness checklist - printed at the end
Run: python main.py           -> demo
     python main.py --serve   -> http://127.0.0.1:8000/docs
"""

import logging
import os
import sys
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
log = logging.getLogger("prod")
logging.getLogger("httpx").setLevel(logging.WARNING)


try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------- 1. Validated settings ----------
class Settings(BaseModel):
    base_url: str = Field(pattern=r"^https?://")
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)
    rate_limit_per_minute: int = Field(gt=0, le=1000)


def load_settings() -> Settings:
    try:
        return Settings(base_url=os.getenv("BASE_URL", "http://localhost:11434/v1"),
                        api_key=os.getenv("API_KEY", "ollama"),
                        model=os.getenv("MODEL", "qwen3:1.7b"),
                        rate_limit_per_minute=int(os.getenv("RATE_LIMIT", "5")))
    except ValidationError as err:
        sys.exit(f"Bad configuration, refusing to start:\n{err}")


settings = load_settings()


# ---------- 2. Rate limiting (token bucket per client) ----------
class TokenBucket:
    def __init__(self, capacity: int, refill_per_sec: float) -> None:
        self.capacity, self.refill = capacity, refill_per_sec
        self.tokens: dict[str, float] = {}
        self.updated: dict[str, float] = {}

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        tokens = self.tokens.get(client, self.capacity)
        tokens = min(self.capacity, tokens + (now - self.updated.get(client, now)) * self.refill)
        self.updated[client] = now
        if tokens >= 1:
            self.tokens[client] = tokens - 1
            return True
        self.tokens[client] = tokens
        return False


bucket = TokenBucket(settings.rate_limit_per_minute, settings.rate_limit_per_minute / 60)
app = FastAPI(title="Production-ready AI API")


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    client = request.headers.get("X-API-Key", request.client.host if request.client else "anon")
    if request.url.path.startswith("/ask") and not bucket.allow(client):
        return JSONResponse({"error": "Too many requests, slow down"}, status_code=429,
                            headers={"Retry-After": "12"})
    return await call_next(request)


# ---------- 4. Safe errors ----------
@app.exception_handler(Exception)
async def safe_error(request: Request, exc: Exception):
    # Details go to OUR logs only. (log.exception(...) would also record the full traceback.)
    log.error("unhandled %s on %s: %s", type(exc).__name__, request.url.path, exc)
    return JSONResponse({"error": "Something went wrong. Please try again."}, status_code=500)


# ---------- 3. Liveness and readiness ----------
@app.get("/health")
def health() -> dict:
    return {"status": "alive"}


@app.get("/ready")
def ready() -> JSONResponse:
    try:
        httpx.get(f"{settings.base_url}/models", timeout=2,
                  headers={"Authorization": f"Bearer {settings.api_key}"}).raise_for_status()
        return JSONResponse({"ready": True, "llm": "ok"})
    except httpx.HTTPError:
        return JSONResponse({"ready": False, "llm": "unreachable"}, status_code=503)


@app.get("/ask")
def ask(q: str) -> dict:
    if q == "crash":
        raise RuntimeError("database password=hunter2 failed")    # must NOT reach the user
    return {"answer": f"Answer to: {q}"}


CHECKLIST = [
    ("Settings validated at startup", True),
    ("Rate limiting on expensive endpoints", True),
    ("/health and /ready endpoints", True),
    ("Errors hidden from users, logged for us", True),
    ("Secrets only in environment variables / vault", True),
    ("Structured logs + metrics (session 04)", True),
    ("Tests and evaluation set run in CI (module 14)", True),
    ("Load test done (e.g. locust, k6)", False),
    ("Rollback plan written", False),
]


def demo() -> None:
    client = TestClient(app, raise_server_exceptions=False)
    print("/health ->", client.get("/health").json())
    r = client.get("/ready")
    print("/ready  ->", r.status_code, r.json())

    print(f"\nRate limit = {settings.rate_limit_per_minute}/minute. Sending 7 quick requests:")
    for i in range(7):
        r = client.get("/ask", params={"q": f"q{i}"}, headers={"X-API-Key": "user-1"})
        print(f"  request {i + 1}: {r.status_code}")
    r = client.get("/ask", params={"q": "hi"}, headers={"X-API-Key": "user-2"})
    print(f"  other user  : {r.status_code} (separate bucket)")

    print("\nError handling (user view):")
    r = client.get("/ask", params={"q": "crash"}, headers={"X-API-Key": "user-3"})
    print(" ", r.status_code, r.json())

    print("\nPRODUCTION READINESS CHECKLIST")
    for item, done in CHECKLIST:
        print(f"  [{'x' if done else ' '}] {item}")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        demo()
