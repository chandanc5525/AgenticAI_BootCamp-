"""Session 05 - NLP project: support ticket router.

Goal: combine preprocessing + TF-IDF + a classifier to route
customer messages to the right team (billing, technical, delivery).
Run: python main.py
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

TICKETS = [
    ("I was charged twice for my order", "billing"),
    ("Please refund my payment", "billing"),
    ("My invoice amount is wrong", "billing"),
    ("How do I update my credit card", "billing"),
    ("Why is there an extra fee on my bill", "billing"),
    ("The subscription price increased without notice", "billing"),
    ("The app crashes when I log in", "technical"),
    ("I cannot reset my password", "technical"),
    ("The website shows an error 500", "technical"),
    ("Login page is not loading", "technical"),
    ("The app is very slow on my phone", "technical"),
    ("I get an error when uploading files", "technical"),
    ("The app stopped working after the update", "technical"),
    ("Error message appears on the screen", "technical"),
    ("Payment page shows a double charge", "billing"),
    ("Order arrived late and the box was open", "delivery"),
    ("My package has not arrived yet", "delivery"),
    ("Where is my order, tracking shows nothing", "delivery"),
    ("The parcel was delivered to the wrong address", "delivery"),
    ("Delivery is late by a week", "delivery"),
    ("Courier did not come today", "delivery"),
    ("I received a damaged box", "delivery"),
]


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    texts = [clean(t) for t, _ in TICKETS]
    labels = [label for _, label in TICKETS]

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.33, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    x_train_vec = vectorizer.fit_transform(x_train)       # learn vocab on train only
    x_test_vec = vectorizer.transform(x_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_vec, y_train)

    print("=== Evaluation on held-out tickets ===")
    print(classification_report(y_test, model.predict(x_test_vec), zero_division=0))

    print("=== Route new tickets ===")
    new_tickets = [
        "I need a refund for the double charge",
        "error message after update",
        "my order is still not delivered",
    ]
    for ticket in new_tickets:
        team = model.predict(vectorizer.transform([clean(ticket)]))[0]
        print(f"{ticket!r:38} -> {team}")


if __name__ == "__main__":
    main()
