"""Session 01 - Unit and integration testing for AI apps.

LLM answers change from run to run, so we test in layers:
    Unit tests        - test tools and helper functions (fully predictable)
    Integration tests - test the agent flow with a FAKE LLM (mock), so the
                        test is fast, free and gives the same result every time
Run: python main.py        (runs the tests below with pytest)
     pytest main.py -v     (same thing)
"""

import json
import re

import pytest


# =============== The application code ===============
def calculator(expression: str) -> float:
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        raise ValueError("unsafe expression")
    return eval(expression)


def parse_tool_call(llm_output: str) -> tuple[str, dict]:
    data = json.loads(llm_output)
    return data["tool"], data["args"]


TOOLS = {"calculator": calculator}


def run_agent(question: str, llm) -> str:
    """llm is any function: prompt -> text. In production it calls a real model."""
    decision = llm(f"Pick a tool for: {question}")
    tool, args = parse_tool_call(decision)
    if tool not in TOOLS:
        return "Sorry, I cannot do that."
    result = TOOLS[tool](**args)
    return llm(f"Question: {question}\nTool result: {result}\nWrite the answer.")


# =============== Unit tests ===============
def test_calculator_adds():
    assert calculator("2 + 3") == 5


@pytest.mark.parametrize("expr, expected", [("10 / 4", 2.5), ("(1 + 2) * 3", 9)])
def test_calculator_many_cases(expr, expected):
    assert calculator(expr) == expected


def test_calculator_blocks_code_injection():
    with pytest.raises(ValueError):
        calculator("__import__('os').system('rm -rf /')")


def test_parse_tool_call():
    assert parse_tool_call('{"tool": "calculator", "args": {"expression": "1+1"}}') == \
        ("calculator", {"expression": "1+1"})


def test_parse_tool_call_bad_json():
    with pytest.raises(json.JSONDecodeError):
        parse_tool_call("I think you should use the calculator")


# =============== Integration tests with a fake LLM ===============
class FakeLLM:
    """Returns scripted replies and records every prompt it received."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = iter(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return next(self.replies)


def test_agent_uses_tool_result():
    llm = FakeLLM(['{"tool": "calculator", "args": {"expression": "6 * 7"}}', "The answer is 42."])
    assert run_agent("What is 6 times 7?", llm) == "The answer is 42."
    assert "Tool result: 42" in llm.prompts[1]          # the tool output reached the LLM


def test_agent_refuses_unknown_tool():
    llm = FakeLLM(['{"tool": "send_email", "args": {}}'])
    assert run_agent("Email my boss", llm) == "Sorry, I cannot do that."
    assert len(llm.prompts) == 1                         # stopped early, no second call


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
