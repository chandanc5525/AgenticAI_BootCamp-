"""Session 02 - Conditional routing and cycles.

    Conditional edge - a function looks at the state and decides the next node
    Cycle            - an edge can point back, so the graph can loop (like an agent)
Example: a support bot that ROUTES a message (billing / tech / other),
then a "write -> check -> rewrite" LOOP until the reply passes a quality check.
Run: python main.py
"""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    message: str
    category: str
    reply: str
    attempts: int


def classify(state: State) -> dict:
    text = state["message"].lower()
    if any(w in text for w in ("refund", "charge", "invoice")):
        category = "billing"
    elif any(w in text for w in ("error", "crash", "login")):
        category = "tech"
    else:
        category = "other"
    print(f"[classify] -> {category}")
    return {"category": category, "attempts": 0}


def route(state: State) -> Literal["billing", "tech", "other"]:
    return state["category"]                       # name of the next node


def billing(state: State) -> dict:
    drafts = ["Refund noted.", "Sorry about the charge. Your refund will arrive in 5 days."]
    reply = drafts[min(state["attempts"], 1)]
    print(f"[billing]  draft {state['attempts'] + 1}: {reply}")
    return {"reply": reply, "attempts": state["attempts"] + 1}


def tech(state: State) -> dict:
    reply = "Please clear the app cache and log in again. Tell us if the error continues."
    print(f"[tech]     {reply}")
    return {"reply": reply, "attempts": state["attempts"] + 1}


def other(state: State) -> dict:
    return {"reply": "Thanks! A team member will get back to you.", "attempts": 1}


def quality_ok(state: State) -> Literal["done", "retry"]:
    good = len(state["reply"].split()) >= 8 or state["attempts"] >= 3
    print(f"[check]    {'pass' if good else 'too short, retry'}")
    return "done" if good else "retry"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("classify", classify), ("billing", billing), ("tech", tech),
                     ("other", other)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route)                 # branch
    g.add_conditional_edges("billing", quality_ok,
                            {"done": END, "retry": "billing"})  # loop back
    g.add_edge("tech", END)
    g.add_edge("other", END)
    return g.compile()


def main() -> None:
    app = build_graph()
    for msg in ["I was charged twice, need a refund", "App shows login error", "Love your app!"]:
        print(f"\nUSER: {msg}")
        result = app.invoke({"message": msg})
        print(f"BOT:  {result['reply']}")


if __name__ == "__main__":
    main()
