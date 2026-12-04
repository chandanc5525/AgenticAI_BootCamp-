"""Session 01 - The Hugging Face ecosystem.

Goal: use the three building blocks of Hugging Face:
    1. pipeline()      - one line to use a ready model
    2. AutoTokenizer   - text -> token ids
    3. AutoModel       - token ids -> predictions
Run: python main.py
(First run downloads small models from huggingface.co, roughly 250 MB.)
"""

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def pipeline_demo() -> None:
    from transformers import pipeline

    print("=== 1. pipeline() ===")
    classifier = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    for text in ["This bootcamp is amazing!", "The class was boring and too long."]:
        result = classifier(text)[0]
        print(f"{text!r:40} -> {result['label']} ({result['score']:.2f})")


def tokenizer_and_model_demo() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print("\n=== 2. AutoTokenizer ===")
    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    text = "Agents use tools."
    encoded = tokenizer(text, return_tensors="pt")
    print("tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"][0]))
    print("ids:   ", encoded["input_ids"][0].tolist())

    print("\n=== 3. AutoModel ===")
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
    with torch.no_grad():
        logits = model(**encoded).logits
    probs = torch.softmax(logits, dim=-1)[0]
    for i, p in enumerate(probs):
        print(f"{model.config.id2label[i]:8}: {p:.3f}")


def main() -> None:
    try:
        pipeline_demo()
        tokenizer_and_model_demo()
    except ImportError:
        print("Install the library first:  pip install transformers torch")
    except OSError as err:
        print("Could not download the model (are you offline?).")
        print("Details:", str(err).splitlines()[0])


if __name__ == "__main__":
    main()
