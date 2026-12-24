"""Score generated answers, with and without retrieval.

Usage: python -m evaluation.evaluate_answers            (RAG)
       python -m evaluation.evaluate_answers --baseline (same model, no documents)

Checks are automatic and deliberately simple, so read the saved answers too:
  correct       every required fact appears in the answer, and it is not a refusal
  refused       the answer is the fixed "could not find" sentence
  cites_right   at least one cited page is an expected page
  grounded      every number, email and web address in the answer is in the
                retrieved passages (catches invented figures, not wrong wording)
Results are saved after every question, so an interrupted run can continue.
"""

import argparse
import json
import re
import time

import pandas as pd

from src import config
from src.pipeline import RagPipeline, Turn

BASELINE_PROMPT = (
    "You answer questions about Stamford International University in Bangkok, Thailand, for students. "
    "Be brief: one to four sentences. If you do not know the answer, say that you do not know.")
ADMITS_IGNORANCE = re.compile(
    r"do not know|don't know|do not have|don't have|not aware|unable to|cannot provide|can't provide|"
    r"could not find|no information|not sure|recommend checking|check (the|with)", re.I)


def has_facts(answer: str, facts: list[list[str]]) -> bool:
    text = " " + answer.lower().replace("’", "'") + " "
    return all(any(option in text for option in options) for options in facts)


def ungrounded_items(turn: Turn) -> list[str]:
    context = " ".join(p["search_text"] for p in turn.passages).lower() + " " + turn.search_query.lower()
    answer = re.sub(r"\[[\d,\s]+\]", " ", turn.answer.lower())
    answer = re.sub(r"(?m)^\s*\d+\.\s", " ", answer)  # list numbering
    items = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]*\w|www\.[\w./-]*\w|\d+(?:[.,:]\d+)*", answer)
    return [i for i in items if i not in context]


def evaluate(pipeline: RagPipeline, question: dict, baseline: bool) -> dict:
    start = time.perf_counter()
    turn, first_token = Turn(question["question"]), None
    if baseline:
        stream = pipeline.llm.stream(BASELINE_PROMPT, [{"role": "user", "content": turn.question}])
    else:
        turn = pipeline.prepare(question["question"])
        stream = pipeline.stream_answer(turn)
    pieces = []
    for piece in stream:
        first_token = first_token or time.perf_counter() - start
        pieces.append(piece)
    if baseline:
        turn.answer = "".join(pieces)

    expected = {tuple(r) for r in question["relevant"]}
    pages = [(p["document"], p["page"]) for p in turn.passages]
    cited = [pages[n - 1] for n in turn.cited]
    refused = bool(ADMITS_IGNORANCE.search(turn.answer)) if baseline else turn.refused
    missing = [] if baseline else ungrounded_items(turn)
    return {
        "id": question["id"], "split": question["split"], "answerable": question["answerable"],
        "question": question["question"], "answer": turn.answer,
        "refused": refused,
        "correct": question["answerable"] and not turn.refused and has_facts(turn.answer, question["facts"]),
        "retrieved": bool(expected & set(pages)), "has_citation": bool(cited),
        "cites_right": bool(expected & set(cited)),
        "grounded": not missing, "ungrounded_items": ", ".join(missing),
        "cited_pages": "; ".join(f"{d} p{p}" for d, p in cited),
        "first_token_s": round(first_token or 0, 2), "total_s": round(time.perf_counter() - start, 2),
    }


def summarise(rows: list[dict], baseline: bool) -> pd.DataFrame:
    table, out = pd.DataFrame(rows), []
    for split in ("dev", "test", "holdout"):
        part = table[table.split == split]
        yes, no = part[part.answerable], part[~part.answerable]
        if yes.empty or no.empty:
            continue
        row = {"split": split, "answerable": len(yes), "unanswerable": len(no),
               "correct": yes.correct.mean(), "wrongly_refused": yes.refused.mean(),
               "correctly_refused": no.refused.mean()}
        if not baseline:
            answered = part[~part.refused]
            row |= {"cites_right_page": yes[~yes.refused].cites_right.mean(),
                    "numbers_grounded": answered.grounded.mean()}
        row |= {"median_first_token_s": part.first_token_s.median(), "median_total_s": part.total_s.median()}
        out.append(row)
    return pd.DataFrame(out).round(3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--split", choices=["dev", "test", "holdout"])
    parser.add_argument("--fresh", action="store_true", help="ignore saved answers")
    args = parser.parse_args()

    name = "baseline" if args.baseline else "rag"
    path = config.EVAL_DIR / f"answers_{name}.json"
    rows = [] if args.fresh or not path.exists() else json.loads(path.read_text("utf-8"))
    done = {r["id"] for r in rows}

    questions = json.loads((config.EVAL_DIR / "questions.json").read_text("utf-8"))
    pipeline = RagPipeline.load()
    pipeline.retriever.search("warm up", 1)
    list(pipeline.llm.stream("Reply with OK.", [{"role": "user", "content": "Hi"}]))  # exclude model loading

    for q in questions:
        if q["id"] in done or (args.split and q["split"] != args.split):
            continue
        rows.append(evaluate(pipeline, q, args.baseline))
        rows.sort(key=lambda r: r["id"])
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        latest = next(r for r in rows if r["id"] == q["id"])
        print(q["id"], "refused" if latest["refused"] else "answered",
              "correct" if latest["correct"] else "-", latest["total_s"], flush=True)

    summary = summarise(rows, args.baseline)
    summary.insert(0, "model", pipeline.llm.name)
    summary.to_csv(config.EVAL_DIR / f"summary_{name}.csv", index=False)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
