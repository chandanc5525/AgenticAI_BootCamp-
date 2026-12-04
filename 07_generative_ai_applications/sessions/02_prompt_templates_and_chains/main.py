"""Session 02 - Prompt templates and chains.

Goal:
    1. Build a reusable PromptTemplate (fill in variables).
    2. Chain steps: output of one LLM call becomes input of the next.
       article -> summary -> tweet -> hashtags
This is exactly what LangChain's PromptTemplate and "|" chains do under the hood.
Run: python main.py
"""

import os
import re
import string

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

ARTICLE = (
    "Agentic AI systems combine a language model with tools, memory and planning. "
    "Instead of answering once, an agent can search the web, call APIs and check its "
    "own work in a loop until the task is finished. Companies use agents for research, "
    "customer support and data analysis."
)


class PromptTemplate:
    def __init__(self, template: str) -> None:
        self.template = template
        self.variables = [v for _, v, _, _ in string.Formatter().parse(template) if v]

    def format(self, **kwargs) -> str:
        missing = set(self.variables) - kwargs.keys()
        if missing:
            raise ValueError(f"Missing variables: {missing}")
        return self.template.format(**kwargs)


def ask_llm(prompt: str) -> str:
    try:
        return ask_model(prompt)
    except httpx.HTTPError:
        return f"[offline reply for: {prompt.splitlines()[0][:50]}]"


summary_prompt = PromptTemplate("Summarize in 2 sentences:\n{text}")
tweet_prompt = PromptTemplate("Turn this into a catchy tweet under 200 characters:\n{summary}")
hashtag_prompt = PromptTemplate("Suggest 3 hashtags for this tweet:\n{tweet}")


def run_chain(article: str) -> dict:
    summary = ask_llm(summary_prompt.format(text=article))
    tweet = ask_llm(tweet_prompt.format(summary=summary))
    hashtags = ask_llm(hashtag_prompt.format(tweet=tweet))
    return {"summary": summary, "tweet": tweet, "hashtags": hashtags}


def main() -> None:
    print("Template variables:", summary_prompt.variables)
    print("Filled template:\n", summary_prompt.format(text="Hello world"), "\n")

    try:
        tweet_prompt.format()
    except ValueError as err:
        print("Validation works ->", err, "\n")

    result = run_chain(ARTICLE)
    for step, output in result.items():
        print(f"--- {step} ---\n{output}\n")


if __name__ == "__main__":
    main()
