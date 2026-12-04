"""Session 03 - Tools and tool selection.

Goal:
    1. Register tools with a @tool decorator.
    2. Build the JSON schema automatically from the function signature + docstring.
    3. Pick the right tool for a request (LLM if available, else description matching).
    4. Validate arguments before running the tool.
Run: python main.py
"""

import inspect
import json
from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOOL_REGISTRY: dict[str, dict] = {}
PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool(func):
    """Decorator: add the function to the registry with an auto-built schema."""
    params = inspect.signature(func).parameters
    TOOL_REGISTRY[func.__name__] = {
        "function": func,
        "schema": {
            "name": func.__name__,
            "description": (func.__doc__ or "").strip(),
            "parameters": {
                "type": "object",
                "properties": {n: {"type": PY_TO_JSON[p.annotation]} for n, p in params.items()},
                "required": [n for n, p in params.items() if p.default is inspect.Parameter.empty],
            },
        },
    }
    return func


@tool
def convert_currency(amount: float, to_currency: str) -> str:
    """Convert an amount of money in Indian rupees to another currency like USD or EUR."""
    rates = {"USD": 0.012, "EUR": 0.011, "GBP": 0.0095}
    rate = rates.get(to_currency.upper())
    return f"{amount} INR = {amount * rate:.2f} {to_currency.upper()}" if rate else "Unknown currency"


@tool
def days_until(target_date: str) -> str:
    """Count how many days are left until a calendar date given as YYYY-MM-DD."""
    delta = date.fromisoformat(target_date) - date.today()
    return f"{delta.days} days until {target_date}"


@tool
def word_count(text: str) -> str:
    """Count the number of words in a piece of text or sentence."""
    return f"{len(text.split())} words"


def select_tool(request: str) -> str:
    """Pick the tool whose description is most similar to the request.
    (An LLM with function-calling does this much better - see Module 07.)"""
    names = list(TOOL_REGISTRY)
    descriptions = [TOOL_REGISTRY[n]["schema"]["description"] for n in names]
    vec = TfidfVectorizer(stop_words="english").fit(descriptions + [request])
    scores = cosine_similarity(vec.transform([request]), vec.transform(descriptions))[0]
    return names[scores.argmax()]


def validate_and_run(name: str, args: dict) -> str:
    schema = TOOL_REGISTRY[name]["schema"]["parameters"]
    missing = [p for p in schema["required"] if p not in args]
    if missing:
        return f"Error: missing arguments {missing}"
    func = TOOL_REGISTRY[name]["function"]
    hints = inspect.signature(func).parameters
    try:
        typed = {k: hints[k].annotation(v) for k, v in args.items()}   # cast types
    except (ValueError, KeyError) as err:
        return f"Error: bad argument - {err}"
    return func(**typed)


def main() -> None:
    print("Auto-generated schema for convert_currency:")
    print(json.dumps(TOOL_REGISTRY["convert_currency"]["schema"], indent=2))

    requests = [
        ("How much is 5000 rupees in USD money?", {"amount": "5000", "to_currency": "usd"}),
        ("How many days left until the date 2027-01-01?", {"target_date": "2027-01-01"}),
        ("Count the words in this sentence please", {"text": "agents use tools to act"}),
        ("Convert rupees to EUR currency", {"to_currency": "EUR"}),       # missing amount
    ]
    print()
    for request, args in requests:
        name = select_tool(request)
        print(f"{request}\n   tool: {name} -> {validate_and_run(name, args)}\n")


if __name__ == "__main__":
    main()
