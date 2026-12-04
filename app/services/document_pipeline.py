import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from app.services.document_loader import load_document_pages
from app.services.text_splitter import split_text
from app.services.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
)

INGESTION_LOG_PATH = os.getenv("INGESTION_LOG_PATH", "logs/ingestion_audit.jsonl")


def _log_ingestion(record: dict) -> None:
    """Append structured JSONL ingestion audit metrics per uploaded document."""
    try:
        os.makedirs(os.path.dirname(INGESTION_LOG_PATH), exist_ok=True)
        with open(INGESTION_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def process_document(
    file_path: str,
    original_filename: str | None = None,
    max_retries: int = 2,
):
    start_time = time.perf_counter()
    path = Path(file_path)
    filename = original_filename or path.name

    try:
        # Step 1: Extract text page-by-page (1-indexed)
        pages = load_document_pages(file_path)
        full_text = "\n".join(p["text"] for p in pages)

        if not full_text.strip():
            raise ValueError("The document contains no extractable text.")

        # Step 2: Split each page into chunks while preserving exact page metadata
        chunks: list[str] = []
        metadatas: list[dict] = []

        for page_item in pages:
            page_num = page_item["page"]
            page_chunks = split_text(page_item["text"])
            for chunk in page_chunks:
                chunks.append(chunk)
                metadatas.append({"filename": filename, "page": page_num})

        if not chunks:
            raise ValueError("No text chunks were created.")

        # Step 3 & 4: Index & persist with automatic retry on transient I/O errors
        last_err = None
        vector_store = None
        for attempt in range(1, max_retries + 1):
            try:
                vector_store = load_vector_store()
                if vector_store is None:
                    vector_store = create_vector_store(chunks, filename, metadatas=metadatas)
                else:
                    vector_store.add_texts(texts=chunks, metadatas=metadatas)
                save_vector_store(vector_store)
                last_err = None
                break
            except Exception as err:
                last_err = err
                if attempt < max_retries:
                    time.sleep(0.5 * attempt)

        if last_err is not None:
            raise last_err

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        _log_ingestion({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "filename": filename,
            "status": "SUCCESS",
            "pages": len(pages),
            "chunks": len(chunks),
            "characters": len(full_text),
            "duration_ms": duration_ms,
        })

        return {
            "text": full_text,
            "chunks": chunks,
            "pages": len(pages),
            "duration_ms": duration_ms,
            "filename": filename,
            "vector_store": vector_store,
        }

    except Exception as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        _log_ingestion({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "filename": filename,
            "status": "FAILED",
            "error": str(exc),
            "duration_ms": duration_ms,
        })
        raise