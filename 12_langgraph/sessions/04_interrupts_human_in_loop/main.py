"""Session 04 - Interrupts: human in the loop.

Some actions are too risky to run without a person saying "yes"
(sending emails, payments, deleting data). LangGraph can PAUSE the graph
with interrupt(), wait for a human, then RESUME with Command(resume=...).
Flow: draft email -> [pause for approval] -> send OR revise
Run: python main.py          (asks you in the terminal)
     python main.py --auto   (approves automatically, for demos)
"""

import sys
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    request: str
    draft: str
    status: str


def write_draft(state: State) -> dict:
    draft = f"Hi team,\n{state['request']}\nRegards,\nBootcamp Bot"
    print("[draft] written")
    return {"draft": draft}


def human_approval(state: State) -> dict:
    # Execution STOPS here. The value we pass is shown to the human.
    decision = interrupt({"question": "Send this email?", "draft": state["draft"]})
    return {"status": "approved" if decision == "yes" else "rejected"}


def send_email(state: State) -> dict:
    print("[send] email sent (pretend)")
    return {"status": "sent"}


def after_approval(state: State) -> str:
    return "send" if state["status"] == "approved" else END


def build_graph():
    g = StateGraph(State)
    g.add_node("draft", write_draft)
    g.add_node("approval", human_approval)
    g.add_node("send", send_email)
    g.add_edge(START, "draft")
    g.add_edge("draft", "approval")
    g.add_conditional_edges("approval", after_approval, {"send": "send", END: END})
    g.add_edge("send", END)
    return g.compile(checkpointer=InMemorySaver())   # interrupts need a checkpointer


def main() -> None:
    auto = "--auto" in sys.argv or not sys.stdin.isatty()
    app = build_graph()
    config = {"configurable": {"thread_id": "email-1"}}

    result = app.invoke({"request": "The Friday class moves to 11am."}, config)
    pause = result["__interrupt__"][0].value
    print("\n--- GRAPH PAUSED ---")
    print(pause["question"])
    print(pause["draft"])

    answer = "yes" if auto else input("\nType yes to approve: ").strip().lower()
    print(f"Human says: {answer}\n")

    final = app.invoke(Command(resume=answer), config)   # continue from the pause
    print("Final status:", final["status"])


if __name__ == "__main__":
    main()
