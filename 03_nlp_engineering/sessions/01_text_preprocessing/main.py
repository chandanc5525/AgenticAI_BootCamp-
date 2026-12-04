"""Session 01 - Text preprocessing.

Goal: clean raw text step by step - lowercase, remove punctuation,
tokenize, remove stopwords and apply simple stemming.
Run: python main.py
"""

import re
import string

STOPWORDS = {"the", "is", "a", "an", "and", "to", "of", "in", "on", "for", "it", "this", "was", "i"}

RAW_TEXT = """Hello!! This is   an EXAMPLE of raw text, scraped from <b>a website</b>.
Visit https://example.com for MORE details... Prices start at $99 in 2026!"""


def lowercase(text: str) -> str:
    return text.lower()


def remove_html(text: str) -> str:
    return re.sub(r"<.*?>", "", text)


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+", "", text)


def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans("", "", string.punctuation))


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


def simple_stem(word: str) -> str:
    """Very simple stemmer: cut common endings. (Real projects use nltk/spaCy.)"""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


def preprocess(text: str) -> list[str]:
    for step in (lowercase, remove_html, remove_urls, remove_punctuation, normalize_spaces):
        text = step(text)
    tokens = remove_stopwords(tokenize(text))
    return [simple_stem(t) for t in tokens]


def main() -> None:
    print("RAW:\n", RAW_TEXT, "\n")
    text = RAW_TEXT
    for step in (lowercase, remove_html, remove_urls, remove_punctuation, normalize_spaces):
        text = step(text)
        print(f"after {step.__name__:18}: {text}")

    tokens = tokenize(text)
    print("\ntokens:          ", tokens)
    tokens = remove_stopwords(tokens)
    print("no stopwords:    ", tokens)
    print("stemmed:         ", [simple_stem(t) for t in tokens])

    print("\nFull pipeline on a new sentence:")
    print(preprocess("The cats were PLAYING in the gardens!"))


if __name__ == "__main__":
    main()
