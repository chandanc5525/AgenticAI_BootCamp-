"""Session 05 - Project: a tool-using agent built with LangGraph.

The classic agent graph:
        +--------+   tool call?   +-------+
START ->| agent  |--------------->| tools |
        +--------+ <--------------+-------+
             | no tool call
             v
            END
The agent node asks the LLM what to do. If it wants a tool, the tools node
runs it and loops back. Memory comes from the checkpointer.
Uses Ollama if running; otherwise a simple rule-based "LLM" so it always runs.
Run: python main.py
"""

import json
import operator
import os
import re
from typing import Annotated, TypedDict

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---- LLM settings: any OpenAI-compatible server (default: local Ollama) ----
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "qwen3:1.7b")


def chat_completion(messages: list[dict], **options) -> dict:
    """Call POST {BASE_URL}/chat/completions and return the assistant message."""
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=120,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "messages": messages, **options})
    r.raise_for_status()
    message = r.json()["choices"][0]["message"]
    # qwen3 may wrap its reasoning in <think>...</think>; keep only the answer
    text = message.get("content") or ""
    message["content"] = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return message


def ask_model(prompt: str, **options) -> str:
    """One user prompt -> answer text."""
    return chat_completion([{"role": "user", "content": prompt}], **options)["content"]
MAX_TOOL_CALLS = 4


# ---------- Tools ----------
def get_course_fee(course: str) -> str:
    fees = {"agentic ai": 45000, "python": 15000, "data science": 35000}
    fee = fees.get(course.lower().strip())
    return f"{course} costs {fee} rupees" if fee else f"No course called {course}"


def apply_discount(amount: str, percent: str) -> str:
    value = float(amount) * (1 - float(percent) / 100)
    return f"After {percent}% discount: {value:.0f} rupees"


TOOLS = {"get_course_fee": get_course_fee, "apply_discount": apply_discount}
TOOL_SPECS = [
    {"type": "function", "function": {"name": "get_course_fee",
     "description": "Get the fee of a course by name",
     "parameters": {"type": "object", "properties": {"course": {"type": "string"}},
                    "required": ["course"]}}},
    {"type": "function", "function": {"name": "apply_discount",
     "description": "Apply a percentage discount to an amount",
     "parameters": {"type": "object", "properties": {"amount": {"type": "string"},
                    "percent": {"type": "string"}}, "required": ["amount", "percent"]}}},
]


# ---------- State ----------
class State(TypedDict):
    messages: Annotated[list[dict], operator.add]
    tool_calls: int


# ---------- LLM ----------
def rule_based_llm(messages: list[dict]) -> dict:
    """Stand-in for an LLM so the graph runs without Ollama."""
    last = messages[-1]
    user_text = next(m["content"] for m in reversed(messages) if m["role"] == "user").lower()
    if last["role"] == "user":
        course = next((c for c in ("agentic ai", "data science", "python") if c in user_text), None)
        if course:
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_course_fee",
                                                 "arguments": {"course": course}}}]}
    if last["role"] == "tool" and "costs" in last["content"]:
        percent = re.search(r"(\d+)\s*%", user_text)
        if percent:
            amount = re.search(r"costs (\d+)", last["content"]).group(1)
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "apply_discount",
                                    "arguments": {"amount": amount,
                                                  "percent": percent.group(1)}}}]}
    if last["role"] == "tool":
        return {"role": "assistant", "content": f"Here you go: {last['content']}."}
    return {"role": "assistant", "content": "I can help with course fees and discounts."}


def call_llm(messages: list[dict]) -> dict:
    try:
        return chat_completion(messages, tools=TOOL_SPECS)
    except httpx.HTTPError:
        return rule_based_llm(messages)


# ---------- Nodes ----------
def agent(state: State) -> dict:
    reply = call_llm(state["messages"])
    if reply.get("tool_calls"):
        fn = reply["tool_calls"][0]["function"]
        print(f"   [agent] wants {fn['name']}({fn['arguments']})")
    return {"messages": [reply]}


def tools(state: State) -> dict:
    results = []
    for call in state["messages"][-1]["tool_calls"]:
        fn = call["function"]
        args = fn["arguments"]
        if isinstance(args, str):                 # OpenAI format sends arguments as JSON text
            args = json.loads(args)
        output = TOOLS[fn["name"]](**args)
        print(f"   [tools] {output}")
        results.append({"role": "tool", "content": output, "tool_call_id": call.get("id", "")})
    return {"messages": results, "tool_calls": state.get("tool_calls", 0) + 1}


def should_continue(state: State) -> str:
    if state["messages"][-1].get("tool_calls") and state.get("tool_calls", 0) < MAX_TOOL_CALLS:
        return "tools"
    return END


def build_graph():
    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")                          # the loop
    return g.compile(checkpointer=InMemorySaver())


def main() -> None:
    app = build_graph()
    config = {"configurable": {"thread_id": "student-1"}}
    for question in ["What is the fee for the Agentic AI course?",
                     "What would Data Science cost with a 20% discount?",
                     "Thanks!"]:
        print(f"\nUSER: {question}")
        state = app.invoke({"messages": [{"role": "user", "content": question}],
                            "tool_calls": 0}, config)
        print("BOT: ", state["messages"][-1]["content"])


if __name__ == "__main__":
    main()
