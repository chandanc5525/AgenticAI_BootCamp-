"""Session 02 - Capstone: system architecture and data.

1. Describe the architecture as data and generate a Mermaid diagram (ARCHITECTURE.md).
2. Build the data pipeline: raw policy docs -> clean chunks with metadata ->
   data/processed/policy_chunks.jsonl (used by sessions 03-05).
3. Create the employee "database" used by the leave-balance tool.
Run: python main.py
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw" / "sample_docs"
PROCESSED = REPO / "data" / "processed"
HERE = Path(__file__).parent

COMPONENTS = {
    "user": "Employee (web / Slack)",
    "api": "FastAPI service",
    "guard": "Guardrails (injection + PII)",
    "agent": "LangGraph agent",
    "rag": "Policy retriever",
    "tool": "Leave balance tool",
    "llm": "LLM (Ollama)",
    "hr": "HR escalation queue",
    "store": "Chunk store (JSONL)",
}
FLOWS = [("user", "api"), ("api", "guard"), ("guard", "agent"), ("agent", "rag"),
         ("agent", "tool"), ("agent", "hr"), ("rag", "store"), ("agent", "llm")]

EMPLOYEES = {
    "E101": {"name": "Asha", "annual_leave_left": 14, "sick_leave_left": 8},
    "E102": {"name": "Ravi", "annual_leave_left": 3, "sick_leave_left": 10},
    "E103": {"name": "Meera", "annual_leave_left": 21, "sick_leave_left": 6},
}


def architecture_markdown() -> str:
    lines = ["# Architecture", "", "```mermaid", "flowchart LR"]
    lines += [f'    {key}["{label}"]' for key, label in COMPONENTS.items()]
    lines += [f"    {a} --> {b}" for a, b in FLOWS]
    lines += ["```", "", "## Components"]
    lines += [f"- **{label}** (`{key}`)" for key, label in COMPONENTS.items()]
    return "\n".join(lines) + "\n"


def build_chunks() -> list[dict]:
    chunks = []
    for path in sorted(RAW.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").split("(")[0].strip()
        for block in re.split(r"\n(?=## )", text):
            lines = block.strip().splitlines()
            if not lines[0].startswith("## "):
                continue
            body = " ".join(line.strip() for line in lines[1:] if line.strip())
            chunks.append({"id": f"{path.stem}#{len(chunks)}", "doc": title,
                           "section": lines[0][3:].strip(), "source": path.name,
                           "text": body})
    return chunks


def main() -> None:
    (HERE / "ARCHITECTURE.md").write_text(architecture_markdown())
    print("1. Wrote ARCHITECTURE.md (open it on GitHub to see the diagram)")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks()
    with (PROCESSED / "policy_chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"2. Wrote {len(chunks)} chunks to data/processed/policy_chunks.jsonl")
    for c in chunks[:3]:
        print(f"     {c['id']:22} [{c['section']}] {c['text'][:50]}...")

    (PROCESSED / "employees.json").write_text(json.dumps(EMPLOYEES, indent=2))
    print(f"3. Wrote {len(EMPLOYEES)} employees to data/processed/employees.json")

    print("\nData quality checks:")
    print("   empty chunks :", sum(1 for c in chunks if not c["text"]))
    print("   longest chunk:", max(len(c["text"]) for c in chunks), "characters")
    print("   unique ids   :", len({c["id"] for c in chunks}) == len(chunks))


if __name__ == "__main__":
    main()
