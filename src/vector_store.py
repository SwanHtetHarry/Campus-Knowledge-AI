"""Build, save and load the FAISS index and the chunk records beside it."""

import json
from pathlib import Path

import faiss
import numpy as np

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"


def build_index(vectors: np.ndarray) -> faiss.Index:
    # Flat = exact search. With a few hundred chunks, approximate search
    # would add complexity without saving noticeable time.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_store(folder: Path, index: faiss.Index, chunks: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / INDEX_FILE))
    (folder / CHUNKS_FILE).write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")


def load_store(folder: Path) -> tuple[faiss.Index, list[dict]]:
    index_path, chunks_path = folder / INDEX_FILE, folder / CHUNKS_FILE
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            "The search index has not been built. Run: python -m src.build_index")
    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks do not match. Rebuild the index.")
    return index, chunks
