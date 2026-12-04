"""Session 04 - Evaluating a RAG system.

Goal: measure RAG quality with numbers instead of "looks good to me".
    Retrieval metrics:  Hit rate@k, MRR (Mean Reciprocal Rank)
    Answer metrics:     Faithfulness  - is every claim supported by the context?
                        Answer relevance - does the answer address the question?
We code simple versions by hand. RAGAS and DeepEval compute the same ideas
with an LLM as the judge (see the note at the bottom).
Run: python main.py
"""

import re

STOP = {"the", "a", "is", "of", "in", "and", "to", "are", "per", "for", "do", "i", "how",
        "many", "what", "get", "must", "be"}

# A small evaluation set: question, id of the correct chunk, what our system did
EVAL_SET = [
    {"question": "How many days of annual leave do employees get?",
     "relevant_id": "leave-1", "retrieved_ids": ["leave-1", "leave-2", "travel-1"],
     "context": "Employees get 24 days of paid annual leave per year.",
     "answer": "Employees get 24 days of paid annual leave."},
    {"question": "What is the hotel limit in metro cities?",
     "relevant_id": "travel-2", "retrieved_ids": ["travel-1", "travel-2", "it-1"],
     "context": "The hotel limit is 6,000 rupees per night in metro cities.",
     "answer": "The hotel limit is 6,000 rupees per night, and flights are business class."},
    {"question": "How long must passwords be?",
     "relevant_id": "it-1", "retrieved_ids": ["leave-1", "travel-3", "it-3"],
     "context": "Expense claims must be submitted within 30 days.",
     "answer": "Passwords should be long."},
]


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9,]+", text.lower()) if w not in STOP}


def hit_rate(rows: list[dict], k: int = 3) -> float:
    return sum(r["relevant_id"] in r["retrieved_ids"][:k] for r in rows) / len(rows)


def mrr(rows: list[dict]) -> float:
    total = 0.0
    for r in rows:
        if r["relevant_id"] in r["retrieved_ids"]:
            total += 1 / (r["retrieved_ids"].index(r["relevant_id"]) + 1)
    return total / len(rows)


def faithfulness(answer: str, context: str) -> float:
    """Share of answer words that also appear in the context."""
    a = words(answer)
    return len(a & words(context)) / len(a) if a else 0.0


def answer_relevance(answer: str, question: str) -> float:
    """Share of question keywords that the answer mentions."""
    q = words(question)
    return len(q & words(answer)) / len(q) if q else 0.0


def main() -> None:
    print(f"Hit rate@3: {hit_rate(EVAL_SET):.2f}")
    print(f"MRR:        {mrr(EVAL_SET):.2f}\n")

    print(f"{'question':45} {'faithful':>9} {'relevant':>9}")
    for r in EVAL_SET:
        f = faithfulness(r["answer"], r["context"])
        rel = answer_relevance(r["answer"], r["question"])
        flag = "  <- check!" if f < 0.7 or rel < 0.5 else ""
        print(f"{r['question'][:44]:45} {f:9.2f} {rel:9.2f}{flag}")

    print("\nRow 2 adds a claim (business class) not in the context -> lower faithfulness.")
    print("Row 3 retrieved the wrong chunk -> the answer cannot be grounded.")

    print("\nSame idea with RAGAS (needs an LLM judge configured):")
    print("  from ragas import evaluate")
    print("  from ragas.metrics import faithfulness, answer_relevancy, context_recall")
    print("  evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_recall])")


if __name__ == "__main__":
    main()
