"""Session 03 - Persistence and checkpointing.

A checkpointer saves the state after every step, per conversation "thread".
That gives you:
    - chat memory across calls (same thread_id = same conversation)
    - separate users (different thread_id)
    - history / time travel (look at earlier states)
Run: python main.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    # operator.add means: new messages are APPENDED instead of replacing the list
    messages: Annotated[list[str], operator.add]


def chatbot(state: State) -> dict:
    last = state["messages"][-1]
    name = next((m.split("my name is ")[1] for m in state["messages"]
                 if "my name is " in m.lower()), None)
    if "my name" in last.lower() and "?" in last:
        reply = f"Your name is {name}." if name else "I don't know your name yet."
    else:
        reply = f"Noted: '{last}'. I have {len(state['messages'])} messages in memory."
    return {"messages": [f"bot: {reply}"]}


def build_graph():
    g = StateGraph(State)
    g.add_node("chatbot", chatbot)
    g.add_edge(START, "chatbot")
    g.add_edge("chatbot", END)
    return g.compile(checkpointer=InMemorySaver())   # SqliteSaver / PostgresSaver in production


def say(app, thread: str, text: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    result = app.invoke({"messages": [text]}, config)
    print(f"[{thread}] user: {text}\n[{thread}] {result['messages'][-1]}")


def main() -> None:
    app = build_graph()

    print("=== Thread 'asha' ===")
    say(app, "asha", "hello, my name is Asha")
    say(app, "asha", "I am learning LangGraph")
    say(app, "asha", "what is my name?")

    print("\n=== Thread 'ravi' (separate memory) ===")
    say(app, "ravi", "what is my name?")

    print("\n=== Saved checkpoints for 'asha' (newest first) ===")
    config = {"configurable": {"thread_id": "asha"}}
    for snapshot in app.get_state_history(config):
        print(f"  step {snapshot.metadata['step']:2}: {len(snapshot.values.get('messages', []))} "
              f"messages, next={snapshot.next}")


if __name__ == "__main__":
    main()
