"""Run the question set against one PDF and save every answer to a CSV.

Usage: python eval/run_eval.py path/to/manual.pdf [--label baseline] [--offline]
auto_pass is a regex first pass (see questions.csv); always review answers by hand too.
"""
import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pdf_loader import extract_pages_from_pdf
from src.text_splitter import split_pages_into_chunks
from src.vector_store import EMBEDDING_MODEL, build_faiss_index, retrieve_chunks
from src.answer_generator import BACKEND, DEFAULT_MODEL, generate_answer

REFUSAL = (r"not (in the document|provide|mention|contain|include|specif|state|cover|describe)"
           r"|does(n't| not) (provide|mention|contain|include|say|specify|describe)|no information")


def check(answer, must_match, must_not_match):
    """Return the list of failed checks; empty means auto_pass."""
    failed = []
    # Models use no-break spaces and non-breaking hyphens ("up to\u202f6", "4\u2011digit").
    answer = re.sub(r"[\u2010\u2011\u2012\u2013]", "-", re.sub(r"\s", " ", answer))
    for pattern in filter(None, must_match.split(";")):
        if not re.search(REFUSAL if pattern == "<refusal>" else pattern, answer, re.I | re.S):
            failed.append(f"missing: {pattern}")
    for pattern in filter(None, must_not_match.split(";")):
        if re.search(pattern, answer, re.I | re.S):
            failed.append(f"forbidden: {pattern}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.csv")
    parser.add_argument("--label", default="run", help="Name for this run, used in the output filename")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--offline", action="store_true", help="Use only the cached embedding model")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=args.offline)
    chunks = split_pages_into_chunks(extract_pages_from_pdf(args.pdf))
    index = build_faiss_index(chunks, embedder)
    with args.questions.open(encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))

    output = ROOT / "eval" / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.label}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, passed = [], 0
    for q in questions:
        passages = retrieve_chunks(q["question"], chunks, index, embedder, top_k=args.top_k)
        started, answer, error = time.perf_counter(), "", ""
        for attempt in range(3):
            try:
                answer = generate_answer(q["question"], passages, model=args.model)
                error = ""
                break
            except RuntimeError as exc:
                error, answer = str(exc), getattr(exc, "raw_answer", "")
                if "status 429" not in error:
                    break
                time.sleep(20 * (attempt + 1))  # per-minute rate limit: wait and retry
        if "status 429" in error:
            sys.exit("Stopped: the LLM provider's rate limit is still reached (Groq free tier: "
                     "100 requests/day per model). Try again later; no results file was written.")
        failed = check(answer, q["must_match"], q["must_not_match"]) if not error else ["error"]
        passed += not failed
        rows.append({**q, "backend": BACKEND, "model": args.model, "embedding_model": EMBEDDING_MODEL, "answer": answer, "error": error,
                     "auto_pass": not failed, "failed_checks": "; ".join(failed),
                     "retrieved_pages": " ".join(f"{p['source_id']}:p{p['page']}" for p in passages),
                     "seconds": round(time.perf_counter() - started, 2), "manual_pass": ""})
        print(f"[{'PASS' if not failed else 'FAIL'}] {q['id']:>2} {q['question']}", flush=True)
        if failed:
            print(f"       {'; '.join(failed)}\n       answer: {answer or error}", flush=True)

    with output.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig so Excel shows ✓ and Arabic
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nauto_pass: {passed}/{len(rows)}  ({BACKEND}, {args.model})\nsaved: {output}")


if __name__ == "__main__":
    main()
