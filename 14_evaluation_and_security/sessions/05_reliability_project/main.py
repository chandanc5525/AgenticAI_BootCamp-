"""Session 05 - Project: make an unreliable AI service reliable.

The "LLM API" below fails randomly, is sometimes slow, and sometimes returns
broken JSON - just like real life. We add, one by one:
    retries with backoff, timeouts, a fallback model, output validation,
    a circuit breaker and a cache
...then run 50 requests ("chaos test") and compare success rates.
Run: python main.py
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

random.seed(42)
POOL = ThreadPoolExecutor(max_workers=4)


# ---------- An unreliable service ----------
def primary_llm(prompt: str) -> str:
    roll = random.random()
    if roll < 0.25:
        raise ConnectionError("503 service unavailable")
    if roll < 0.35:
        time.sleep(0.3)                                  # too slow
    if roll < 0.45:
        return "{'answer': broken json"                 # bad output
    return json.dumps({"answer": f"Reply to {prompt}"})


def backup_llm(prompt: str) -> str:
    """Smaller, more stable model used when the primary keeps failing."""
    return json.dumps({"answer": f"(backup) Reply to {prompt}"})


# ---------- Reliability building blocks ----------
def with_timeout(func, prompt: str, seconds: float = 0.2) -> str:
    future = POOL.submit(func, prompt)
    try:
        return future.result(timeout=seconds)
    except FutureTimeout:
        raise TimeoutError("took too long")


def validate(raw: str) -> dict:
    data = json.loads(raw)                               # raises on broken JSON
    if "answer" not in data:
        raise ValueError("missing 'answer'")
    return data


class CircuitBreaker:
    """After N failures in a row, stop calling the primary for a while."""

    def __init__(self, threshold: int = 5, cooldown: float = 0.1) -> None:
        self.threshold, self.cooldown = threshold, cooldown
        self.failures, self.opened_at = 0, 0.0

    def is_open(self) -> bool:
        return self.failures >= self.threshold and time.time() - self.opened_at < self.cooldown

    def record(self, success: bool) -> None:
        if success:
            self.failures = 0
        else:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.time()


class ReliableClient:
    def __init__(self) -> None:
        self.breaker = CircuitBreaker()
        self.cache: dict[str, dict] = {}
        self.stats = {"cache": 0, "primary": 0, "backup": 0, "failed": 0}

    def ask(self, prompt: str, retries: int = 2) -> dict | None:
        if prompt in self.cache:
            self.stats["cache"] += 1
            return self.cache[prompt]
        if not self.breaker.is_open():
            for attempt in range(retries + 1):
                try:
                    result = validate(with_timeout(primary_llm, prompt))
                    self.breaker.record(True)
                    self.stats["primary"] += 1
                    self.cache[prompt] = result
                    return result
                except (ConnectionError, TimeoutError, ValueError):
                    self.breaker.record(False)
                    time.sleep(0.01 * 2 ** attempt)      # backoff
        try:
            result = validate(backup_llm(prompt))        # fallback model
            self.stats["backup"] += 1
            return result
        except ValueError:
            self.stats["failed"] += 1
            return None


def naive_ask(prompt: str) -> dict | None:
    try:
        return validate(with_timeout(primary_llm, prompt))
    except Exception:
        return None


def main() -> None:
    prompts = [f"question {i % 30}" for i in range(50)]      # some repeats -> cache hits

    naive_ok = sum(naive_ask(p) is not None for p in prompts)
    client = ReliableClient()
    reliable_ok = sum(client.ask(p) is not None for p in prompts)

    print("CHAOS TEST: 50 requests to a service that fails about 45% of the time\n")
    print(f"  naive client   : {naive_ok}/50 succeeded ({naive_ok / 50:.0%})")
    print(f"  reliable client: {reliable_ok}/50 succeeded ({reliable_ok / 50:.0%})")
    print("\n  where the reliable answers came from:", client.stats)
    POOL.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
