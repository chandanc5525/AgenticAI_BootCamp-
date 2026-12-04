# 16 · Capstone Project

**Agentic AI BootCamp**

## Module outcome
Plan, build, evaluate, secure, deploy and present one complete agentic AI system, using everything from modules 01-15.

## Worked example: HR Policy Assistant
The session code builds one small project end to end, so learners can see every stage before doing their own:
an agent that answers HR policy questions with citations, looks up leave balances, escalates what it cannot answer, and blocks prompt-injection attempts.

| # | Session | Output |
|---|---|---|
| 01 | [Problem Definition and Requirements](sessions/01_problem_definition_and_requirements/) | `PROJECT_CHARTER.md` (validated) |
| 02 | [System Architecture and Data](sessions/02_system_architecture_and_data/) | `ARCHITECTURE.md` + `data/processed/` chunks |
| 03 | [Agentic Workflow Implementation](sessions/03_agentic_workflow_implementation/) | LangGraph agent: RAG + tool + escalation |
| 04 | [Evaluation, Security and Deployment](sessions/04_evaluation_security_and_deployment/) | Eval vs targets, red-team tests, FastAPI |
| 05 | [Final Demo and Documentation](sessions/05_final_demo_and_documentation/) | Scripted demo + generated README |

Run the sessions in order (02 creates the data that 03-05 use):
```bash
cd 16_capstone/sessions
python 01_problem_definition_and_requirements/main.py
python 02_system_architecture_and_data/main.py
python 03_agentic_workflow_implementation/main.py
python 04_evaluation_security_and_deployment/main.py
python 05_final_demo_and_documentation/main.py
```

## Module deliverable
- Your own capstone repo with charter, architecture, working agent, evaluation report, Docker deployment and a 10-minute demo.

## Review questions
1. Which success metric is hardest for your project to meet, and why?
2. Where does your agent escalate to a human, and is that the right place?
3. Which attack did your guardrails miss first, and how did you fix it?

## Suggested capstone: Agentic Business Intelligence Platform

A user asks a business question. A supervisor agent coordinates:
- Research agent: gathers approved external/internal context.
- Data analyst agent: analyses supplied structured data with controlled tools.
- Knowledge agent: retrieves internal documents using RAG.
- Reporting agent: produces an evidence-backed report.

Include source attribution, human approval for consequential actions, evaluation, logging, authentication, and deployment.
