"""Session 04 - CI/CD, logging and monitoring.

    Logging    - JSON logs with a request id, so you can search them later
    Monitoring - a /metrics endpoint (Prometheus format): request counts,
                 errors, latency, and LLM token usage
    CI/CD      - see ci_example.yml: lint + test on every push
                 (copy it to .github/workflows/ci.yml to enable it)
Run: python main.py           -> demo
     python main.py --serve   -> server; then open http://127.0.0.1:8000/metrics
"""

import json
import logging
import sys
import time
import uuid
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient


# ---------- Structured JSON logging ----------
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": time.strftime("%H:%M:%S"), "level": record.levelname,
                 "message": record.getMessage()}
        entry.update(getattr(record, "extra_fields", {}))
        return json.dumps(entry)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
log = logging.getLogger("ai-api")
log.addHandler(handler)
log.setLevel(logging.INFO)


# ---------- Metrics store ----------
METRICS = {"requests": defaultdict(int), "errors": defaultdict(int),
           "latency_sum": defaultdict(float), "tokens": 0}

app = FastAPI()


@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    path = request.url.path
    METRICS["requests"][path] += 1
    METRICS["latency_sum"][path] += ms
    if response.status_code >= 400:
        METRICS["errors"][path] += 1
    log.info("request", extra={"extra_fields": {
        "request_id": request_id, "path": path, "status": response.status_code,
        "ms": round(ms, 1)}})
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/summarize")
def summarize(text: str) -> dict:
    if not text.strip():
        return PlainTextResponse("empty text", status_code=400)
    tokens = len(text.split())
    METRICS["tokens"] += tokens
    return {"summary": text.split(".")[0] + ".", "tokens": tokens}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines = ["# Prometheus-style metrics"]
    for path, count in METRICS["requests"].items():
        avg = METRICS["latency_sum"][path] / count
        lines += [f'http_requests_total{{path="{path}"}} {count}',
                  f'http_errors_total{{path="{path}"}} {METRICS["errors"][path]}',
                  f'http_latency_ms_avg{{path="{path}"}} {avg:.2f}']
    lines.append(f"llm_tokens_total {METRICS['tokens']}")
    return "\n".join(lines)


def demo() -> None:
    client = TestClient(app)
    print("--- logs (one JSON line per request) ---")
    client.get("/summarize", params={"text": "Agents plan. Then they act."})
    client.get("/summarize", params={"text": "LangGraph adds state. It loops."})
    client.get("/summarize", params={"text": "   "})
    print("\n--- /metrics ---")
    print(client.get("/metrics").text)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        demo()
