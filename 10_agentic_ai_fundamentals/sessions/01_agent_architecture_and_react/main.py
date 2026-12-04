"""Session 01 - Agent architecture and the ReAct loop.

An agent = LLM (brain) + tools (hands) + a loop.
ReAct = Reason + Act. Each turn the LLM writes:
    Thought: what should I do next?
    Action: tool_name[input]
We run the tool and give back:
    Observation: the result
...until the LLM writes "Final Answer: ...".
Run: python main.py   (Ollama optional - a scripted brain is used when offline)
"""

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
MAX_STEPS = 5


# ---------- Tools ----------
def search(query: str) -> str:
    facts = {
        "population of india": "India's population is about 1.43 billion (2023).",
        "population of japan": "Japan's population is about 125 million (2023).",
        "capital of france": "The capital of France is Paris.",
    }
    for key, value in facts.items():
        if key in query.lower():
            return value
    return "No result found."


def calculator(expression: str) -> str:
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "Invalid expression"
    return str(round(eval(expression), 2))


TOOLS = {"search": search, "calculator": calculator}

SYSTEM_PROMPT = """You are an agent. Solve the question step by step.
Available tools:
  search[query]          - look up a fact
  calculator[expression] - do maths, e.g. calculator[2 * 3]
Use this exact format:
Thought: <your reasoning>
Action: <tool>[<input>]
When you know the answer write:
Final Answer: <answer>
"""


# ---------- Brain ----------
SCRIPT = iter([
    "Thought: I need India's population.\nAction: search[population of India]",
    "Thought: Now I need Japan's population.\nAction: search[population of Japan]",
    "Thought: Divide 1430 million by 125 million.\nAction: calculator[1430 / 125]",
    "Thought: I have the ratio.\nFinal Answer: India has about 11.44 times Japan's population.",
])


def llm(prompt: str) -> str:
    try:
        return ask_model(prompt, temperature=0, stop=["Observation:"])
    except httpx.HTTPError:
        return next(SCRIPT)


# ---------- The ReAct loop ----------
def run_agent(question: str) -> str:
    transcript = f"{SYSTEM_PROMPT}\nQuestion: {question}\n"
    for step in range(1, MAX_STEPS + 1):
        output = llm(transcript)
        print(f"\n--- step {step} ---\n{output}")
        transcript += output + "\n"

        if "Final Answer:" in output:
            return output.split("Final Answer:")[-1].strip()

        match = re.search(r"Action:\s*(\w+)\[(.*?)\]", output)
        if not match:
            observation = "Error: use the format Action: tool[input]"
        elif match.group(1) not in TOOLS:
            observation = f"Error: unknown tool {match.group(1)}"
        else:
            observation = TOOLS[match.group(1)](match.group(2))
        print(f"Observation: {observation}")
        transcript += f"Observation: {observation}\n"
    return "Stopped: too many steps."


def main() -> None:
    question = "How many times bigger is India's population than Japan's?"
    print("Question:", question)
    answer = run_agent(question)
    print("\n==> ANSWER:", answer)


if __name__ == "__main__":
    main()
