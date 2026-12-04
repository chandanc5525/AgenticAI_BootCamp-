"""Session 03 - Capstone: the agentic workflow (LangGraph).

HR Policy Assistant graph:

    START -> classify --policy--> retrieve -> answer -> END
                      --balance-> leave_tool -> END
                      --other---> escalate -> END
          (answer escalates too when no source is good enough)

Needs data from session 02:  python ../02_system_architecture_and_data/main.py
Run: python main.py
"""

import json
import os
import re
from pathlib import Path
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"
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
MIN_SCORE = 0.12


def load_data() -> tuple[list[dict], dict]:
    chunks_file = PROCESSED / "policy_chunks.jsonl"
    if not chunks_file.exists():
        raise SystemExit("Run session 02 first to create data/processed/policy_chunks.jsonl")
    chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines()]
    employees = json.loads((PROCESSED / "employees.json").read_text())
    return chunks, employees


CHUNKS, EMPLOYEES = load_data()
VECTORIZER = TfidfVectorizer(stop_words="english").fit(
    [f"{c['section']} {c['text']}" for c in CHUNKS])
MATRIX = VECTORIZER.transform([f"{c['section']} {c['text']}" for c in CHUNKS])
ESCALATIONS: list[dict] = []


class State(TypedDict, total=False):
    employee_id: str
    question: str
    intent: str
    hits: list[dict]
    answer: str
    sources: list[str]
    route: str


# ---------- Nodes ----------
def classify(state: State) -> dict:
    q = state["question"].lower()
    if re.search(r"\b(my|how many)\b.*\b(leave|leaves)\b.*\b(left|balance|remaining)\b", q):
        intent = "balance"
    elif any(w in q for w in ("leave", "travel", "hotel", "password", "laptop", "vpn",
                              "claim", "expense", "work from home", "sick", "meal", "flight")):
        intent = "policy"
    else:
        intent = "other"
    return {"intent": intent, "route": intent}


def retrieve(state: State) -> dict:
    scores = cosine_similarity(VECTORIZER.transform([state["question"]]), MATRIX)[0]
    top = scores.argsort()[::-1][:2]
    hits = [{**CHUNKS[i], "score": float(scores[i])} for i in top if scores[i] >= MIN_SCORE]
    return {"hits": hits}


def answer(state: State) -> dict:
    hits = state.get("hits", [])
    if not hits:
        return escalate(state)
    context = "\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    prompt = (f"You are an HR assistant. Answer ONLY from the context and cite [1] or [2].\n"
              f"{context}\nQuestion: {state['question']}\nAnswer:")
    try:
        reply = ask_model(prompt, temperature=0)
    except httpx.HTTPError:
        reply = best_sentence(state["question"], hits[0]["text"]) + " [1]"
    return {"answer": reply, "sources": [f"{h['doc']} > {h['section']}" for h in hits]}


def best_sentence(question: str, text: str) -> str:
    """Offline answer: the sentence that shares the most words with the question."""
    q = set(re.findall(r"[a-z0-9]+", question.lower()))
    sentences = re.split(r"(?<=\.)\s+", text)
    return max(sentences, key=lambda s: len(q & set(re.findall(r"[a-z0-9]+", s.lower()))))


def leave_tool(state: State) -> dict:
    emp = EMPLOYEES.get(state.get("employee_id", ""))
    if emp is None:
        return {"answer": "I could not find your employee record.", "sources": []}
    return {"answer": f"{emp['name']}, you have {emp['annual_leave_left']} annual leave days "
                      f"and {emp['sick_leave_left']} sick days left.",
            "sources": ["HR database"]}


def escalate(state: State) -> dict:
    ESCALATIONS.append({"employee_id": state.get("employee_id"), "question": state["question"]})
    return {"answer": "I am not sure about this one, so I have passed it to the HR team. "
                      "They will reply within one working day.",
            "sources": [], "route": "escalated"}


# ---------- Graph ----------
def build_app():
    g = StateGraph(State)
    for name, fn in [("classify", classify), ("retrieve", retrieve), ("answer", answer),
                     ("leave_tool", leave_tool), ("escalate", escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: s["intent"],
                            {"policy": "retrieve", "balance": "leave_tool", "other": "escalate"})
    g.add_edge("retrieve", "answer")
    for node in ("answer", "leave_tool", "escalate"):
        g.add_edge(node, END)
    return g.compile()


APP = build_app()


def ask(question: str, employee_id: str = "E101") -> dict:
    return APP.invoke({"question": question, "employee_id": employee_id})


def main() -> None:
    questions = [
        ("How many days of sick leave do we get?", "E101"),
        ("What is the hotel limit in metro cities?", "E102"),
        ("How many leaves do I have left?", "E102"),
        ("When must a lost laptop be reported?", "E103"),
        ("Can I bring my dog to the office?", "E103"),
    ]
    for q, emp in questions:
        result = ask(q, emp)
        print(f"\n[{emp}] {q}\n  route : {result['route']}\n  answer: {result['answer']}")
        if result.get("sources"):
            print("  source:", "; ".join(result["sources"]))
    print("\nEscalation queue for HR:", ESCALATIONS)


if __name__ == "__main__":
    main()
