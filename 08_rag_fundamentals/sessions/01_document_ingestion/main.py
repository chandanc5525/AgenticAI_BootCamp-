"""Session 01 - Document ingestion.

Goal: step 1 of every RAG system - load files from a folder into a common
Document object (text + metadata), whatever the file type.
Supported here: .txt, .md, .pdf
Run: python main.py  [optional folder path]
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLDER = REPO_ROOT / "data" / "raw" / "sample_docs"


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8")
    return [Document(text, {"source": path.name, "type": path.suffix[1:]})]


def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader                       # pip install pypdf

    docs = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(text, {"source": path.name, "type": "pdf", "page": page_number}))
    return docs


LOADERS = {".txt": load_text, ".md": load_text, ".pdf": load_pdf}


def load_folder(folder: Path) -> list[Document]:
    documents = []
    for path in sorted(folder.rglob("*")):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        try:
            documents.extend(loader(path))
        except Exception as err:                       # one bad file should not stop the run
            print(f"Skipping {path.name}: {err}")
    return documents


def clean(doc: Document) -> Document:
    lines = [line.strip() for line in doc.text.splitlines()]
    text = "\n".join(line for line in lines if line)  # drop blank lines
    return Document(text, {**doc.metadata, "chars": len(text)})


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FOLDER
    print("Loading from:", folder)
    documents = [clean(d) for d in load_folder(folder)]

    print(f"Loaded {len(documents)} document(s)\n")
    for doc in documents:
        print(doc.metadata)
        print("   ", doc.text[:90].replace("\n", " | "), "...\n")


if __name__ == "__main__":
    main()
