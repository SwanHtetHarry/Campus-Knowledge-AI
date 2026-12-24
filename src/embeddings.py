"""Turn text into vectors with a small CPU-friendly Sentence Transformer."""

from functools import lru_cache

import numpy as np

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_model():
    # Imported here because loading PyTorch takes several seconds.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    """Return unit-length vectors, so inner product equals cosine similarity."""
    vectors = get_model().encode(texts, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
    return vectors.astype("float32")
