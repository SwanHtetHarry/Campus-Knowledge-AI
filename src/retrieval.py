"""Find the passages most relevant to a question.

dense  = meaning (embeddings), good for paraphrases
bm25   = exact words, good for codes, names and acronyms
hybrid = both rankings merged with Reciprocal Rank Fusion
"""

import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.embeddings import embed

RRF_K = 60  # standard constant; dampens the advantage of the very top ranks
CANDIDATES = 30

STOPWORDS = set(
    "a an and any are as at be by can do does for from get have how i if in is it "
    "me my of on or that the their there these they this to was we what when where "
    "which who will with you your stamford university student students".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Retriever:
    def __init__(self, index: faiss.Index, chunks: list[dict]):
        self.index, self.chunks = index, chunks
        self.bm25 = BM25Okapi([tokenize(c["search_text"]) for c in chunks])

    def search(self, query: str, top_k: int, mode: str = "hybrid") -> list[dict]:
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if not query.strip():
            return []

        limit = min(max(CANDIDATES, top_k), len(self.chunks))
        scores: dict[int, float] = {}

        if mode in {"dense", "hybrid"}:
            values, ids = self.index.search(embed([query]), limit)
            for rank, (value, i) in enumerate(zip(values[0], ids[0]), start=1):
                scores[int(i)] = float(value) if mode == "dense" else 1 / (RRF_K + rank)

        if mode in {"bm25", "hybrid"}:
            values = self.bm25.get_scores(tokenize(query))
            ranked = [i for i in np.argsort(-values, kind="stable")[:limit] if values[i] > 0]
            for rank, i in enumerate(ranked, start=1):
                points = float(values[i]) if mode == "bm25" else 1 / (RRF_K + rank)
                scores[int(i)] = scores.get(int(i), 0.0) + points

        best = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [{**self.chunks[i], "score": scores[i]} for i in best]
