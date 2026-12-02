from pathlib import Path
from pypdf import PdfReader


def load_document_pages(file_path: str) -> list[dict]:
    """Return a list of {'page': int, 'text': str} dicts (1-indexed page numbers)."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    pages: list[dict] = []

    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8")
        if text.strip():
            pages.append({"page": 1, "text": text})

    elif path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            extracted_text = page.extract_text()
            if extracted_text and extracted_text.strip():
                pages.append({"page": page_num, "text": extracted_text})

    else:
        raise ValueError("Only PDF and TXT files are supported.")

    if not pages:
        raise ValueError(
            "No readable text found. The document may be empty "
            "or contain scanned pages that require OCR."
        )

    return pages


def load_document(file_path: str) -> str:
    pages = load_document_pages(file_path)
    return "\n".join(p["text"] for p in pages)