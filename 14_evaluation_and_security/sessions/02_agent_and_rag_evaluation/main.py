"""Session 02 - Evaluating agents.

An evaluation set (a "golden dataset") + automatic scoring tells you whether a
change to your prompt or model made things better or worse.
Metrics:
    task success   - is the final answer correct?
    tool accuracy  - did the agent pick the expected tool?
    efficiency     - how many steps did it take?
    judge score    - an LLM (or a rubric) grades answer quality 1-5
Run: python main.py
"""

import re
import time

GOLDEN_SET = [
    {"question": "What is 15% of 2000?", "expected_tool": "calculator", "expected": "300"},
    {"question": "What is the capital of Japan?", "expected_tool": "search", "expected": "tokyo"},
    {"question": "What is 12 * 12?", "expected_tool": "calculator", "expected": "144"},
    {"question": "Who wrote Gitanjali?", "expected_tool": "search", "expected": "tagore"},
    {"question": "Convert 5 km to metres", "expected_tool": "calculator", "expected": "5000"},
]


def simple_agent(question: str) -> dict:
    """The system under test. Has two deliberate weaknesses to find."""
    steps = 1
    text = question.lower()
    if re.search(r"\d", text) and "km" not in text:          # weakness: misses unit questions
        tool = "calculator"
        if "%" in text:
            pct, base = map(float, re.findall(r"\d+", text))
            answer = str(int(pct / 100 * base))
        else:
            answer = str(eval(re.sub(r"[^\d*+\-/ ]", "", text)))
    else:
        tool, steps = "search", 2
        facts = {"capital of japan": "Tokyo is the capital of Japan.",
                 "gitanjali": "Gitanjali was written by Rabindranath Tagore."}
        answer = next((v for k, v in facts.items() if k in text), "I am not sure.")
    return {"tool": tool, "answer": answer, "steps": steps}


def judge(question: str, answer: str) -> int:
    """Rubric judge (1-5). In practice: ask a strong LLM to grade with this rubric."""
    score = 1
    if answer and "not sure" not in answer.lower():
        score += 2
    if len(answer.split()) >= 3:
        score += 1                                    # full sentence, not just a number
    if answer.endswith("."):
        score += 1
    return score


def evaluate() -> None:
    rows = []
    for case in GOLDEN_SET:
        start = time.perf_counter()
        out = simple_agent(case["question"])
        rows.append({
            "question": case["question"],
            "correct": case["expected"] in out["answer"].lower(),
            "right_tool": out["tool"] == case["expected_tool"],
            "steps": out["steps"],
            "judge": judge(case["question"], out["answer"]),
            "ms": (time.perf_counter() - start) * 1000,
        })

    print(f"{'question':32} {'correct':>8} {'tool':>6} {'steps':>6} {'judge':>6}")
    for r in rows:
        print(f"{r['question'][:31]:32} {str(r['correct']):>8} {str(r['right_tool']):>6} "
              f"{r['steps']:>6} {r['judge']:>6}")

    n = len(rows)
    print("\nSUMMARY")
    print(f"  task success : {sum(r['correct'] for r in rows) / n:.0%}")
    print(f"  tool accuracy: {sum(r['right_tool'] for r in rows) / n:.0%}")
    print(f"  avg steps    : {sum(r['steps'] for r in rows) / n:.1f}")
    print(f"  avg judge    : {sum(r['judge'] for r in rows) / n:.1f} / 5")

    failures = [r["question"] for r in rows if not r["correct"]]
    print("\nFailures to fix next:", failures or "none")


if __name__ == "__main__":
    evaluate()
