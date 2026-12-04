"""Session 04 - Tool / function calling.

Goal: the LLM does not run code itself. It REPLIES with which function to call
and with what arguments; OUR code runs the function and returns the result.
Flow: user question -> LLM picks tool -> we execute -> LLM writes final answer.
Run: python main.py
"""

import json
import os
import re

import httpx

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


# ---- 1. Real Python functions (the tools) ----
def get_weather(city: str) -> str:
    fake_data = {"mumbai": "31°C, humid", "delhi": "18°C, foggy", "pune": "24°C, clear"}
    return fake_data.get(city.lower(), "No data for that city")


def calculate(expression: str) -> str:
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "Only numbers and + - * / ( ) are allowed"
    return str(eval(expression))  # safe here because of the check above


TOOLS = {"get_weather": get_weather, "calculate": calculate}

# ---- 2. Tool descriptions the LLM reads ----
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "calculate", "description": "Evaluate a maths expression",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
]


def choose_tool(question: str) -> dict | None:
    """Ask the LLM which tool to use. Falls back to simple rules when offline."""
    try:
        message = chat_completion([{"role": "user", "content": question}], tools=TOOL_SPECS)
        calls = message.get("tool_calls")
        if calls:
            fn = calls[0]["function"]
            return {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
        return None
    except httpx.HTTPError:
        if "weather" in question.lower():
            city = question.rstrip("?").split()[-1]
            return {"name": "get_weather", "arguments": {"city": city}}
        maths = re.search(r"[\d\s+\-*/().]{3,}", question)
        if maths:
            return {"name": "calculate", "arguments": {"expression": maths.group().strip()}}
        return None


def answer(question: str) -> str:
    call = choose_tool(question)
    if call is None:
        return "No tool needed - the LLM would answer directly."
    print(f"   LLM wants: {call['name']}({json.dumps(call['arguments'])})")
    result = TOOLS[call["name"]](**call["arguments"])   # WE run the function
    print(f"   Tool result: {result}")
    return f"The answer is: {result}"


def main() -> None:
    for q in ["What is the weather in Pune?", "What is 125 * 4 + 10?", "Tell me a joke"]:
        print(f"\nUser: {q}")
        print("Bot: ", answer(q))


if __name__ == "__main__":
    main()
