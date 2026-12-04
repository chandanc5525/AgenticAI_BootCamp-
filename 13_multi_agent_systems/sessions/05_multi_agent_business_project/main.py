"""Session 05 - Project: multi-agent sales assistant.

A small team of agents processes incoming sales leads:
    1. qualifier  - scores each lead (budget, need, timeline)
    2. researcher - collects facts about qualified companies
    3. writer     - drafts a personalised proposal email
    4. compliance - checks the email (no unrealistic promises, no discounts > 15%)
    5. manager    - human-style approval; sends back to writer if compliance fails
Built with LangGraph. Output: proposals saved in output/.
Run: python main.py
"""

import operator
import re
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

OUTPUT = Path(__file__).parent / "output"

LEADS = [
    {"company": "FinServe Ltd", "budget": 800000, "need": "customer support chatbot",
     "timeline_weeks": 8},
    {"company": "TinyCafe", "budget": 20000, "need": "website", "timeline_weeks": 2},
    {"company": "MediCare Labs", "budget": 1500000, "need": "report summarisation agent",
     "timeline_weeks": 12},
]
COMPANY_FACTS = {
    "FinServe Ltd": "Mid-size NBFC, 200 support agents, high call volume.",
    "MediCare Labs": "Diagnostics chain with 40 labs, many PDF reports daily.",
}


class State(TypedDict):
    lead: dict
    score: int
    facts: str
    email: str
    issues: list[str]
    revisions: int
    log: Annotated[list[str], operator.add]


def qualifier(state: State) -> dict:
    lead = state["lead"]
    score = (40 if lead["budget"] >= 500000 else 0) + \
            (30 if "agent" in lead["need"] or "chatbot" in lead["need"] else 0) + \
            (30 if lead["timeline_weeks"] >= 6 else 0)
    return {"score": score, "revisions": 0, "log": [f"qualifier: score {score}/100"]}


def is_qualified(state: State) -> str:
    return "researcher" if state["score"] >= 70 else END


def researcher(state: State) -> dict:
    facts = COMPANY_FACTS.get(state["lead"]["company"], "No public information.")
    return {"facts": facts, "log": ["researcher: facts collected"]}


def writer(state: State) -> dict:
    lead = state["lead"]
    discount = "25%" if state["revisions"] == 0 else "10%"       # first draft breaks a rule
    promise = "guaranteed 100% accuracy" if state["revisions"] == 0 else "high accuracy"
    email = (f"Subject: {lead['need'].title()} for {lead['company']}\n\n"
             f"Hello {lead['company']} team,\n"
             f"We read that you are: {state['facts']}\n"
             f"We can deliver a {lead['need']} in {lead['timeline_weeks']} weeks with "
             f"{promise}. As a launch offer we can give a {discount} discount.\n\n"
             f"Best regards,\nNova AI Solutions")
    return {"email": email, "revisions": state["revisions"] + 1,
            "log": [f"writer: draft v{state['revisions'] + 1}"]}


def compliance(state: State) -> dict:
    issues = []
    for d in re.findall(r"(\d+)% discount", state["email"]):
        if int(d) > 15:
            issues.append(f"discount {d}% is above the 15% limit")
    if "guaranteed" in state["email"].lower():
        issues.append("no guarantees allowed")
    return {"issues": issues, "log": [f"compliance: {issues or 'ok'}"]}


def manager(state: State) -> str:
    if not state["issues"]:
        return "save"
    if state["revisions"] < 3:
        return "writer"          # send back with feedback
    return END                   # still failing after 3 tries: stop, a human must look


def save(state: State) -> dict:
    OUTPUT.mkdir(exist_ok=True)
    name = state["lead"]["company"].lower().replace(" ", "_")
    (OUTPUT / f"{name}_proposal.txt").write_text(state["email"])
    return {"log": [f"manager: approved and saved {name}_proposal.txt"]}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("qualifier", qualifier), ("researcher", researcher), ("writer", writer),
                     ("compliance", compliance), ("save", save)]:
        g.add_node(name, fn)
    g.add_edge(START, "qualifier")
    g.add_conditional_edges("qualifier", is_qualified, {"researcher": "researcher", END: END})
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "compliance")
    g.add_conditional_edges("compliance", manager,
                            {"writer": "writer", "save": "save", END: END})
    g.add_edge("save", END)
    return g.compile()


def main() -> None:
    app = build_graph()
    for lead in LEADS:
        print(f"\n=== {lead['company']} ===")
        result = app.invoke({"lead": lead, "log": []})
        for entry in result["log"]:
            print("  ", entry)
        if result.get("email"):
            print("\n" + "\n".join("   | " + line for line in result["email"].splitlines()))


if __name__ == "__main__":
    main()
