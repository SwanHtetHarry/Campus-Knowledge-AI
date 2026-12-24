"""Compare chunking strategies, search modes and top-k values.

Usage: python -m evaluation.evaluate_retrieval
Settings are chosen on the dev questions only. The test and holdout questions
are scored for the selected settings, to check the choice was not a lucky fit.
Relevance is judged at page level: a chunk is relevant if its page is.
"""

import json

import pandas as pd

from src import config
from src.chunking import chunk_pages
from src.embeddings import embed
from src.extraction import extract_pages
from src.preprocessing import clean_pages
from src.retrieval import Retriever
from src.vector_store import build_index

CHUNKINGS = {  # name: (words, overlap, section-aware)
    "60 words, overlap 15": (60, 15, True),
    "120 words, overlap 30": (120, 30, True),
    "120 words, no overlap": (120, 0, True),
    "120 words, overlap 30, no sections": (120, 30, False),
    "180 words, overlap 40": (180, 40, True),
}


def score(retriever: Retriever, questions: list[dict], mode: str, k: int) -> dict:
    hit = recall = precision = reciprocal = 0.0
    for q in questions:
        relevant = {tuple(r) for r in q["relevant"]}
        found = [(r["document"], r["page"]) for r in retriever.search(q["question"], k, mode)]
        matches = [page in relevant for page in found]
        hit += any(matches)
        recall += len(relevant & set(found)) / len(relevant)
        precision += sum(matches) / k
        reciprocal += 1 / (matches.index(True) + 1) if any(matches) else 0
    n = len(questions)
    return {"hit_rate": hit / n, "recall": recall / n, "precision": precision / n, "mrr": reciprocal / n}


def main() -> None:
    questions = [q for q in json.loads((config.EVAL_DIR / "questions.json").read_text("utf-8")) if q["answerable"]]
    dev = [q for q in questions if q["split"] == "dev"]
    pages = clean_pages(extract_pages(config.RAW_DIR))

    rows, retrievers = [], {}
    for name, (words, overlap, sections) in CHUNKINGS.items():
        chunks = chunk_pages(pages, words, overlap, sections)
        retrievers[name] = Retriever(build_index(embed([c["search_text"] for c in chunks])), chunks)
        for mode in ("dense", "bm25", "hybrid"):
            for k in (1, 3, 5, 8):
                rows.append({"split": "dev", "chunking": name, "chunks": len(chunks), "mode": mode, "k": k,
                             **score(retrievers[name], dev, mode, k)})

    chosen = f"{config.CHUNK_WORDS} words, overlap {config.CHUNK_OVERLAP}"
    for split in ("test", "holdout"):
        subset = [q for q in questions if q["split"] == split]
        for mode in ("dense", "bm25", "hybrid"):
            for k in (1, 3, 5, 8):
                rows.append({"split": split, "chunking": chosen, "chunks": len(retrievers[chosen].chunks),
                             "mode": mode, "k": k, **score(retrievers[chosen], subset, mode, k)})

    table = pd.DataFrame(rows).round(3)
    table.to_csv(config.EVAL_DIR / "retrieval_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(table[(table.split == "dev") & (table.k == 5)].to_string(index=False))
    print(table[(table.split != "dev") & (table.k == 5)].to_string(index=False))

    print("\nMisses in the top", config.TOP_K, "with the configured settings:")
    for q in questions:
        found = retrievers[chosen].search(q["question"], config.TOP_K, config.RETRIEVAL_MODE)
        pages_found = [(r["document"], r["page"]) for r in found]
        if not {tuple(r) for r in q["relevant"]} & set(pages_found):
            print(f"- [{q['split']}] {q['question']}\n    expected {q['relevant']}, got {pages_found}")


if __name__ == "__main__":
    main()
