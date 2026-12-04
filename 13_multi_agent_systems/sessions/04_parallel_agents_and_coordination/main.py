"""Session 04 - Parallel agents and coordination.

When sub-tasks do not depend on each other, run the agents AT THE SAME TIME.
    1. asyncio.gather  - plain Python, run agents concurrently
    2. Voting          - several agents answer, majority wins (more reliable)
    3. LangGraph Send  - fan-out to parallel workers, then fan-in (map-reduce)
Run: python main.py
"""

import asyncio
import operator
import time
from collections import Counter
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


# ---------- 1. Parallel with asyncio ----------
async def agent(name: str, task: str, seconds: float) -> str:
    await asyncio.sleep(seconds)                    # pretend this is an LLM / API call
    return f"{name} finished '{task}'"


async def run_parallel() -> None:
    jobs = [("news-agent", "scan news", 1.0), ("price-agent", "check prices", 1.0),
            ("review-agent", "read reviews", 1.0)]
    start = time.perf_counter()
    for name, task, sec in jobs:                     # one after another
        await agent(name, task, sec)
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    results = await asyncio.gather(*(agent(n, t, s) for n, t, s in jobs))   # together
    parallel = time.perf_counter() - start
    for r in results:
        print("  ", r)
    print(f"   sequential: {sequential:.1f}s | parallel: {parallel:.1f}s")


# ---------- 2. Voting ----------
def voting() -> None:
    votes = {"agent_1": "spam", "agent_2": "not spam", "agent_3": "spam"}
    winner, count = Counter(votes.values()).most_common(1)[0]
    print(f"   votes: {votes}\n   decision: {winner} ({count}/{len(votes)} agents agree)")


# ---------- 3. LangGraph map-reduce with Send ----------
class State(TypedDict):
    reviews: list[str]
    sentiments: Annotated[list[str], operator.add]    # parallel results are merged
    report: str


def fan_out(state: State) -> list[Send]:
    return [Send("analyse", {"review": r}) for r in state["reviews"]]   # one worker each


def analyse(worker_state: dict) -> dict:
    text = worker_state["review"].lower()
    mood = "positive" if any(w in text for w in ("love", "great", "good")) else "negative"
    return {"sentiments": [mood]}


def summarise(state: State) -> dict:
    counts = Counter(state["sentiments"])
    return {"report": f"{counts['positive']} positive, {counts['negative']} negative"}


def map_reduce() -> None:
    g = StateGraph(State)
    g.add_node("analyse", analyse)
    g.add_node("summarise", summarise)
    g.add_conditional_edges(START, fan_out, ["analyse"])
    g.add_edge("analyse", "summarise")
    g.add_edge("summarise", END)
    app = g.compile()
    reviews = ["Love it", "Too slow", "Great support", "Bad packaging", "Good value"]
    result = app.invoke({"reviews": reviews, "sentiments": []})
    print(f"   {len(reviews)} parallel workers -> {result['report']}")


def main() -> None:
    print("1. asyncio.gather")
    asyncio.run(run_parallel())
    print("\n2. Majority voting")
    voting()
    print("\n3. LangGraph Send (map-reduce)")
    map_reduce()


if __name__ == "__main__":
    main()
