"""Run the offline pipeline: PDFs -> clean pages -> chunks -> embeddings -> FAISS.

Usage: python -m src.build_index
Run it again only when the PDFs, the cleaning rules or the chunk settings change.
"""

import pandas as pd

from src import config
from src.chunking import chunk_pages
from src.embeddings import embed
from src.extraction import extract_pages
from src.preprocessing import clean_pages
from src.vector_store import build_index, save_store


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_pages = extract_pages(config.RAW_DIR)
    pages = clean_pages(raw_pages)
    chunks = chunk_pages(pages, config.CHUNK_WORDS, config.CHUNK_OVERLAP)

    pd.DataFrame(raw_pages).drop(columns="layout_text").to_csv(
        config.PROCESSED_DIR / "extracted_pages.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pages).to_csv(
        config.PROCESSED_DIR / "cleaned_pages.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chunks).to_csv(
        config.PROCESSED_DIR / "chunks.csv", index=False, encoding="utf-8-sig")

    vectors = embed([c["search_text"] for c in chunks])
    save_store(config.VECTOR_DIR, build_index(vectors), chunks)

    print(f"Pages: {len(pages)}  with content: {sum(bool(p['text']) for p in pages)}")
    print(f"Chunks: {len(chunks)}  embedding size: {vectors.shape[1]}")
    print(f"Saved to {config.VECTOR_DIR}")


if __name__ == "__main__":
    main()
