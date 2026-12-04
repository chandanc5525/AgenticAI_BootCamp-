"""Session 02 - Chunking and metadata.

Goal: split long documents into small pieces ("chunks") the retriever can find.
We compare three strategies:
    1. fixed size with overlap
    2. by paragraph / section
    3. by sentence, packed up to a size limit
Each chunk keeps metadata (source, section, chunk id) for citations later.
Run: python main.py
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE = REPO_ROOT / "data" / "raw" / "sample_docs" / "leave_policy.md"


def fixed_size_chunks(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap                 # step back a little so ideas are not cut
    return chunks


def section_chunks(markdown: str) -> list[dict]:
    """Split on '## ' headings and remember the heading as metadata."""
    chunks = []
    for block in re.split(r"\n(?=## )", markdown):
        lines = block.strip().splitlines()
        heading = lines[0].lstrip("# ").strip()
        body = " ".join(lines[1:]).strip()
        if body:
            chunks.append({"section": heading, "text": body})
    return chunks


def sentence_chunks(text: str, max_chars: int = 250) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) > max_chars and current:
            chunks.append(current.strip())
            current = ""
        current += sentence + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks


def main() -> None:
    text = SAMPLE.read_text(encoding="utf-8")
    print(f"Document: {SAMPLE.name} ({len(text)} characters)\n")

    fixed = fixed_size_chunks(text)
    print(f"1. Fixed size: {len(fixed)} chunks. Example of a cut mid-word:")
    print(f"   ...{fixed[1][-40:]!r}\n")

    sections = section_chunks(text)
    print(f"2. By section: {len(sections)} chunks")
    for c in sections:
        print(f"   [{c['section']}] {c['text'][:60]}...")

    sentences = sentence_chunks(text)
    print(f"\n3. Sentence packing: {len(sentences)} chunks, sizes:",
          [len(c) for c in sentences])

    print("\nFinal chunks with metadata (what we store in the vector DB):")
    records = [
        {"id": f"{SAMPLE.stem}-{i}", "source": SAMPLE.name, "section": c["section"],
         "text": c["text"]}
        for i, c in enumerate(sections)
    ]
    for r in records[:2]:
        print("  ", r)


if __name__ == "__main__":
    main()
