"""Session 02 - Supervisor and workers (LangGraph).

A SUPERVISOR agent looks at the shared state and decides which WORKER
should act next. Workers report back to the supervisor. When the job is done,
the supervisor says FINISH.

            +--> researcher --+
supervisor -+--> writer ------+--> back to supervisor
            +--> reviewer ----+
Run: python main.py
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    task: str
    notes: str
    draft: str
    review: str
    log: Annotated[list[str], operator.add]


def supervisor(state: State) -> dict:
    return {"log": ["supervisor checked progress"]}


def next_worker(state: State) -> Literal["researcher", "writer", "reviewer", "__end__"]:
    """The supervisor's decision. With an LLM you would ask it to pick one name."""
    if not state.get("notes"):
        choice = "researcher"
    elif not state.get("draft"):
        choice = "writer"
    elif not state.get("review"):
        choice = "reviewer"
    elif "needs work" in state["review"]:
        choice = "writer"
    else:
        choice = END
    print(f"[supervisor] next -> {choice if choice != END else 'FINISH'}")
    return choice


def researcher(state: State) -> dict:
    notes = "Ollama runs LLMs locally; no data leaves the laptop; models are free."
    print(f"[researcher] {notes}")
    return {"notes": notes, "log": ["researcher added notes"]}


def writer(state: State) -> dict:
    if state.get("review"):                         # second attempt uses feedback
        draft = ("Run AI privately: Ollama keeps your data on your laptop and its "
                 "models are free. Try it today!")
    else:
        draft = "Ollama is a tool."
    print(f"[writer]     {draft}")
    return {"draft": draft, "review": "", "log": ["writer wrote a draft"]}


def reviewer(state: State) -> dict:
    review = "approved" if len(state["draft"].split()) > 8 else "needs work: too short"
    print(f"[reviewer]   {review}")
    return {"review": review, "log": [f"reviewer: {review}"]}


def build_graph():
    g = StateGraph(State)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("reviewer", reviewer)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", next_worker)
    for worker in ("researcher", "writer", "reviewer"):
        g.add_edge(worker, "supervisor")            # every worker reports back
    return g.compile()


def main() -> None:
    app = build_graph()
    result = app.invoke({"task": "Write a short promo line for Ollama", "log": []})
    print("\nFINAL DRAFT:", result["draft"])
    print("\nActivity log:")
    for i, entry in enumerate(result["log"], 1):
        print(f"  {i:2}. {entry}")


if __name__ == "__main__":
    main()
