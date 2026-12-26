"""Measure how well retrieval finds the right pages for a fixed set of questions.

Usage:
    python -m eval.run_eval "2_designing ml system.pdf"
    python -m eval.run_eval "2_designing ml system.pdf" --label reranker --refusals

For every question with known answer pages it calls the app's real `retrieve()` and
records the rank of the first *correct* chunk. A chunk is correct when it comes from an
answer page AND contains one of the question's `answer_contains` key phrases, i.e. it
actually holds the answer, not just a neighbouring paragraph. That gives:

    Hit@k  share of questions where a correct chunk is in the top k
    MRR    mean of 1/rank of the first correct chunk (1.0 = always ranked first)

A looser page-only score (right page, any part of it) is also reported for comparison.

These need no LLM calls. With --refusals, out-of-scope questions are also sent through
the full answer pipeline to check that the app says the document doesn't cover them.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
OUT_OF_SCOPE = "out-of-scope"


# ----------------------------------------------------------------- scoring (pure, tested)

def is_correct_page(chunk_page: Optional[int], expected: Sequence[int]) -> bool:
    """A chunk counts as on the right page if it starts on an answer page, or on the page
    just before one: chunks are stored with the page they *start* on, so a chunk starting
    near the bottom of page p-1 usually contains the top of page p."""
    if chunk_page is None:
        return False
    return chunk_page in expected or (chunk_page + 1) in expected


def _normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).lower()


def contains_answer(chunk_text: str, phrases: Sequence[str]) -> bool:
    """True if the chunk contains any key phrase (case, quotes and line breaks ignored).
    A question without key phrases accepts any chunk."""
    if not phrases:
        return True
    text = _normalize(chunk_text)
    return any(_normalize(p) in text for p in phrases)


def first_hit_rank(
    chunks: Sequence[Tuple[Optional[int], str]],
    expected: Sequence[int],
    phrases: Sequence[str] = (),
    strict: bool = True,
) -> Optional[int]:
    """1-based rank of the first correct chunk, or None. `chunks` is [(page, text), ...].
    strict=True also requires a key phrase; strict=False checks the page only."""
    for rank, (page, text) in enumerate(chunks, 1):
        if is_correct_page(page, expected) and (not strict or contains_answer(text, phrases)):
            return rank
    return None


def summarize_ranks(ranks: Sequence[Optional[int]], ks: Sequence[int]) -> Dict[str, float]:
    n = len(ranks)
    if n == 0:
        return {}
    summary = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    summary["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return summary


# ----------------------------------------------------------------- running

def load_questions(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(pdf: str, questions_path: Path, label: str, check_refusals: bool, save: bool) -> dict:
    # Imported here so `--help` works without loading torch/langchain.
    from src.config import RERANKER_MODEL, RETRIEVAL_MODE, TOP_K, USE_RERANKER
    from src.ingestion.ingest import ingest_document
    from src.retrieval.qa_chain import NOT_FOUND_MESSAGE, ask, retrieve

    questions = load_questions(questions_path)
    answerable = [q for q in questions if q["type"] != OUT_OF_SCOPE]
    out_of_scope = [q for q in questions if q["type"] == OUT_OF_SCOPE]

    print(f"Indexing {pdf} ...", flush=True)
    t0 = time.time()
    vectordb, _ = ingest_document(pdf)
    print(f"Indexed in {time.time() - t0:.0f}s. Running {len(answerable)} retrieval questions.\n")

    per_question = []
    t0 = time.time()
    for q in answerable:
        docs = retrieve(vectordb, q["question"])
        chunks = [(d.metadata.get("page"), d.page_content) for d in docs]
        phrases = q.get("answer_contains", [])
        per_question.append({
            **q,
            "retrieved_pages": [page for page, _ in chunks],
            "rank": first_hit_rank(chunks, q["pages"], phrases, strict=True),
            "page_rank": first_hit_rank(chunks, q["pages"], strict=False),
        })
    retrieval_seconds = time.time() - t0

    ks = sorted({1, 3, TOP_K})
    overall = summarize_ranks([r["rank"] for r in per_question], ks)
    page_only = summarize_ranks([r["page_rank"] for r in per_question], ks)

    by_type = defaultdict(list)
    for r in per_question:
        by_type[r["type"]].append(r["rank"])
    type_summary = {t: {**summarize_ranks(ranks, [TOP_K]), "n": len(ranks)} for t, ranks in by_type.items()}

    refusals = []
    if check_refusals:
        for q in out_of_scope:
            answer = "".join(ask(vectordb, q["question"]).tokens)
            refusals.append(
                {"id": q["id"], "question": q["question"], "refused": NOT_FOUND_MESSAGE.lower() in answer.lower(),
                 "answer": answer}
            )

    result = {
        "label": label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "pdf": Path(pdf).name,
        "retrieval_mode": RETRIEVAL_MODE,
        "reranker": RERANKER_MODEL if (USE_RERANKER and RETRIEVAL_MODE == "hybrid") else None,
        "top_k": TOP_K,
        "n_questions": len(per_question),
        "retrieval_seconds": round(retrieval_seconds, 2),
        "overall": overall,
        "page_only": page_only,
        "by_type": type_summary,
        "refusals": refusals,
        "questions": per_question,
    }
    print_report(result, ks)

    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{label}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out.relative_to(EVAL_DIR.parent)}")
    return result


def print_report(result: dict, ks: Sequence[int]) -> None:
    o, n = result["overall"], result["n_questions"]
    print(f"Setup: {result['label']}   (mode={result['retrieval_mode']}, reranker={result['reranker']}, {n} questions, top_k={result['top_k']}, "
          f"{result['retrieval_seconds'] / max(n, 1) * 1000:.0f} ms/question)")
    print("-" * 64)
    for k in ks:
        hits = round(o[f"hit@{k}"] * n)
        print(f"Hit@{k:<3} {o[f'hit@{k}']:6.1%}  ({hits}/{n})")
    print(f"MRR     {o['mrr']:.3f}")
    po, k = result["page_only"], result["top_k"]
    print(f"(page-only, looser: Hit@1 {po['hit@1']:.1%}  Hit@{k} {po[f'hit@{k}']:.1%}  MRR {po['mrr']:.3f})")

    print("\nBy question type:")
    k = result["top_k"]
    for t, s in sorted(result["by_type"].items()):
        print(f"  {t:<12} Hit@{k} {s[f'hit@{k}']:6.1%}   MRR {s['mrr']:.2f}   (n={s['n']})")

    misses = [q for q in result["questions"] if q["rank"] is None]
    if misses:
        print(f"\nMissed ({len(misses)}):")
        for q in misses:
            note = "  (right page, wrong part of it)" if q["page_rank"] else ""
            print(f"  {q['id']} {q['question']}{note}")
            print(f"       expected p.{q['pages']}  got p.{q['retrieved_pages']}")

    if result["refusals"]:
        refused = sum(r["refused"] for r in result["refusals"])
        print(f"\nRefusals: {refused}/{len(result['refusals'])} out-of-scope questions correctly refused")
        for r in result["refusals"]:
            if not r["refused"]:
                print(f"  NOT refused: {r['question']} -> {r['answer'][:120]!r}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", help="the document the questions were written for")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--label", default="baseline", help="name of the setup being measured")
    parser.add_argument("--refusals", action="store_true",
                        help="also check out-of-scope questions are refused (uses a few LLM calls)")
    parser.add_argument("--no-save", action="store_true", help="don't write a results JSON file")
    args = parser.parse_args(argv)

    if not Path(args.pdf).is_file():
        sys.exit(f"File not found: {args.pdf}")
    run(args.pdf, args.questions, args.label, args.refusals, save=not args.no_save)


if __name__ == "__main__":
    main()
