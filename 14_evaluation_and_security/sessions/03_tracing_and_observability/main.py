"""Session 03 - Tracing and observability.

When an agent gives a wrong answer, you need to see WHAT happened inside:
which steps ran, with what inputs, how long each took, and where it failed.
A "trace" is a tree of "spans" (one span per step).
We build a tiny tracer with a decorator - the same idea as LangSmith,
Langfuse or OpenTelemetry.
Run: python main.py
"""

import contextvars
import functools
import json
import time
import uuid
from pathlib import Path

TRACE_FILE = Path(__file__).parent / "traces.jsonl"
_current_parent = contextvars.ContextVar("parent", default=None)
SPANS: list[dict] = []


def traced(func):
    """Decorator: record name, inputs, output, duration, errors and parent span."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        span = {"id": uuid.uuid4().hex[:6], "parent": _current_parent.get(),
                "name": func.__name__, "input": repr(args)[:60], "status": "ok"}
        token = _current_parent.set(span["id"])
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            span["output"] = repr(result)[:60]
            return result
        except Exception as err:
            span["status"], span["error"] = "error", str(err)
            raise
        finally:
            span["ms"] = round((time.perf_counter() - start) * 1000, 1)
            _current_parent.reset(token)
            SPANS.append(span)
            with TRACE_FILE.open("a") as f:
                f.write(json.dumps(span) + "\n")
    return wrapper


# ---------- A small agent to observe ----------
@traced
def retrieve(query: str) -> list[str]:
    time.sleep(0.05)
    return ["Annual leave is 24 days."] if "leave" in query else []


@traced
def call_llm(prompt: str) -> str:
    time.sleep(0.12)                       # the slowest step - traces make this visible
    return "You get 24 days of annual leave."


@traced
def answer(question: str) -> str:
    docs = retrieve(question)
    if not docs:
        raise LookupError("no documents found")
    return call_llm(f"Context: {docs}\nQ: {question}")


def print_tree(parent=None, depth=0) -> None:
    for s in [s for s in SPANS if s["parent"] == parent]:
        mark = "OK " if s["status"] == "ok" else "ERR"
        print(f"{'   ' * depth}[{mark}] {s['name']:10} {s['ms']:7.1f} ms  "
              f"{s.get('error') or s.get('output', '')}")
        print_tree(s["id"], depth + 1)


def main() -> None:
    TRACE_FILE.unlink(missing_ok=True)
    for q in ["How much leave do I get?", "What is the dress code?"]:
        SPANS.clear()
        print(f"\nTRACE for: {q}")
        try:
            answer(q)
        except LookupError:
            pass
        print_tree()

    print(f"\nAll spans saved to {TRACE_FILE.name} (one JSON per line).")
    print("To use LangSmith instead, set: LANGSMITH_TRACING=true and LANGSMITH_API_KEY=...")
    TRACE_FILE.unlink()


if __name__ == "__main__":
    main()
