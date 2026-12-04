"""Session 01 - LangGraph basics: State, Nodes, Edges.

    State - a shared dictionary every step can read and update
    Node  - a plain Python function: takes state, returns the fields it changes
    Edge  - which node runs next
We build a 3-step text pipeline:  clean -> count words -> summarize
Setup: pip install langgraph
Run:   python main.py
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    text: str
    cleaned: str
    word_count: int
    summary: str


def clean(state: State) -> dict:
    cleaned = " ".join(state["text"].split()).strip()
    print(f"[clean]     {cleaned!r}")
    return {"cleaned": cleaned}                     # only return what changed


def count_words(state: State) -> dict:
    n = len(state["cleaned"].split())
    print(f"[count]     {n} words")
    return {"word_count": n}


def summarize(state: State) -> dict:
    first_sentence = state["cleaned"].split(".")[0] + "."
    summary = f"{first_sentence} ({state['word_count']} words total)"
    print(f"[summarize] {summary}")
    return {"summary": summary}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("clean", clean)
    graph.add_node("count", count_words)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "clean")
    graph.add_edge("clean", "count")
    graph.add_edge("count", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


def main() -> None:
    app = build_graph()
    print("Graph structure (Mermaid - paste into mermaid.live to see it):")
    print(app.get_graph().draw_mermaid())

    final_state = app.invoke({"text": "  LangGraph builds   agents as graphs.   Each step is a node.  "})
    print("\nFinal state:")
    for key, value in final_state.items():
        print(f"  {key:10}: {value!r}")


if __name__ == "__main__":
    main()
