from pathlib import Path

from app.services.document_loader import load_document_pages
from app.services.text_splitter import split_text
from app.services.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
)


def process_document(file_path: str, original_filename: str | None = None):
    path = Path(file_path)
    filename = original_filename or path.name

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

    # Step 3: Load existing index
    vector_store = load_vector_store()

    # Step 4: Create or update the index with filename + page metadata
    if vector_store is None:
        vector_store = create_vector_store(chunks, filename, metadatas=metadatas)
    else:
        vector_store.add_texts(texts=chunks, metadatas=metadatas)

    # Step 5: Save the index
    save_vector_store(vector_store)

    return {
        "text": full_text,
        "chunks": chunks,
        "filename": filename,
        "vector_store": vector_store,
    }