"""Session 05 - Project: a small research agent.

Goal: combine planning, tools, memory and reflection.
    1. Plan:    split the topic into sub-questions
    2. Search:  look each one up (local knowledge base = our "web")
    3. Notes:   store findings with their source
    4. Write:   produce a Markdown report with citations
    5. Check:   make sure every sub-question was answered
Run: python main.py ["your topic"]
"""

import os
import re
import sys
from pathlib import Path

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
REPORT = Path(__file__).parent / "research_report.md"

KNOWLEDGE_BASE = {
    "wiki/ai_agent": "Definition: an AI agent is a program that uses a language model to "
                     "decide actions, call tools and observe results until a goal is reached.",
    "wiki/react": "How agents work: the ReAct loop mixes reasoning and actions. The model "
                  "thinks, calls a tool, reads the observation and repeats.",
    "blog/agent_risks": "Risks of AI agents include prompt injection, runaway loops, high cost "
                        "and unsafe tool use. Guardrails and step limits reduce these risks.",
    "blog/agent_uses": "Uses of AI agents include customer support, research assistants, "
                       "coding help and data analysis.",
    "news/frameworks": "Popular agent frameworks include LangGraph, CrewAI and AutoGen.",
}


def llm(prompt: str) -> str | None:
    try:
        return ask_model(prompt)
    except httpx.HTTPError:
        return None


def plan(topic: str) -> list[str]:
    reply = llm(f"List 4 short research sub-questions about: {topic}. One per line.")
    if reply:
        return [q.strip("-*0123456789. ") for q in reply.splitlines() if q.strip()][:4]
    return [f"Definition of {topic}", f"How do {topic} work?",
            f"Uses of {topic}", f"Risks of {topic}"]


def simple_tokens(text: str) -> list[str]:
    """Lowercase words with a plural 's' removed, so 'agents' matches 'agent'."""
    words = re.findall(r"[a-z]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]


class SearchTool:
    def __init__(self, kb: dict) -> None:
        self.ids = list(kb)
        self.texts = list(kb.values())
        self.vec = TfidfVectorizer(tokenizer=simple_tokens, token_pattern=None,
                                   stop_words=["what", "is", "the", "of", "do", "ai"]).fit(self.texts)
        self.matrix = self.vec.transform(self.texts)

    def __call__(self, query: str) -> tuple[str, str] | None:
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        best = scores.argmax()
        return (self.ids[best], self.texts[best]) if scores[best] > 0.05 else None


def write_report(topic: str, notes: list[dict]) -> str:
    sources = sorted({n["source"] for n in notes if n["source"]})
    lines = [f"# Research report: {topic}", ""]
    for n in notes:
        lines.append(f"## {n['question']}")
        if n["source"]:
            lines.append(f"{n['finding']} [{sources.index(n['source']) + 1}]")
        else:
            lines.append("_No reliable source found._")
        lines.append("")
    lines.append("## Sources")
    lines += [f"{i}. {s}" for i, s in enumerate(sources, 1)]
    return "\n".join(lines)


def main() -> None:
    topic = sys.argv[1] if len(sys.argv) > 1 else "AI agents"
    print("TOPIC:", topic)

    questions = plan(topic)
    print("\n1. PLAN")
    for q in questions:
        print("   -", q)

    search = SearchTool(KNOWLEDGE_BASE)
    notes = []
    print("\n2. SEARCH + 3. NOTES")
    for q in questions:
        hit = search(q)
        notes.append({"question": q, "source": hit[0] if hit else None,
                      "finding": hit[1] if hit else ""})
        print(f"   {q[:45]:45} -> {hit[0] if hit else 'nothing found'}")

    report = write_report(topic, notes)
    REPORT.write_text(report)

    print("\n4. REPORT\n")
    print(report)

    missing = [n["question"] for n in notes if not n["source"]]
    print("\n5. CHECK:", "all questions answered" if not missing else f"unanswered: {missing}")
    print(f"\nSaved to {REPORT.name}")


if __name__ == "__main__":
    main()
