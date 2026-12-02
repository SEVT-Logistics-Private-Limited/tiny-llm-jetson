"""Measure how well Yodha finds the right manual section for a question.

1. make: sample sections from the knowledge base and have Gemini write, for each, one Telugu
   question a vehicle owner would ask that only that section answers (needs GEMINI_API_KEY).
   Read through the file and fix or delete poor questions: it becomes the test set.
2. score: ask every question through the same search the service uses and report how often
   the section that answers it is found (hit@1 and hit@k), how often it reaches the model
   (within the distance threshold), and how often a translation was needed.

    python voice-assistant/eval/retrieval.py make  --kb /path/to/kb --n 50 --out cases.jsonl
    python voice-assistant/eval/retrieval.py score --kb /path/to/kb --cases cases.jsonl

--kb is a local copy of the ChromaDB folder (the Azure Files share).
"""
import argparse
import json
import os
import random
import sys
import time

QUESTION_PROMPT = (
    "You write test questions for a Telugu voice assistant that answers from vehicle manuals.\n"
    "Write ONE short question, in natural spoken Telugu, that a vehicle owner might ask and that "
    "the passage below answers. Return only the question.\n\nPassage:\n{passage}")


def load_api(kb):
    """Import api.py with the knowledge base at `kb` and wait until it is loaded."""
    os.environ["KB_PATH"] = kb
    os.environ["KB_READY_FILE"] = ""
    os.environ.setdefault("GEMINI_API_KEY", "unused")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import api
    for _ in range(300):
        if api._manuals_collection is not None:
            return api
        time.sleep(0.5)
    sys.exit(f"The knowledge base at {kb} did not load (see the warning above).")


def score_case(case, hits, threshold):
    """hits: [(distance, passage, source), ...] best first, from api._search_manuals."""
    passages = [h[1] for h in hits]
    found = case["passage"] in passages
    rank = passages.index(case["passage"]) + 1 if found else None
    return {"hit1": rank == 1, "hitk": found,
            "used": found and hits[rank - 1][0] <= threshold,   # close enough to reach the model
            "direct_dist": hits[0][0] if hits else None}


def make(args):
    api = load_api(args.kb)
    col = api._manuals_collection
    ids = col.get(include=[])["ids"]
    random.Random(args.seed).shuffle(ids)
    got = col.get(ids=ids[:args.n], include=["documents", "metadatas"])
    with open(args.out, "w", encoding="utf-8") as out:
        for doc, meta in zip(got["documents"], got["metadatas"]):
            q, _ = api._llm_call_with_fallback(QUESTION_PROMPT.format(passage=doc[:1500]), 100, "eval_make")
            if q:
                out.write(json.dumps({"question": q.strip(), "passage": doc,
                                      "source": (meta or {}).get("source")}, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}. Review it before scoring.")


def score(args):
    api = load_api(args.kb)
    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    rows = []
    for c in cases:
        hits = api._search_manuals(c["question"])
        r = score_case(c, hits, api.RAG_DISTANCE_THRESHOLD)
        if not r["used"] and args.translate:   # what the service does next: translate and retry
            en = api.gemini_translate(c["question"], "Telugu", "English")
            r2 = score_case(c, api._search_manuals(en), api.RAG_DISTANCE_THRESHOLD)
            r["used_after_translation"] = r2["used"]
        rows.append(r)
    n = len(rows)
    report = {"cases": n,
              "hit@1": round(sum(r["hit1"] for r in rows) / n, 3),
              f"hit@{api.RAG_TOP_K}": round(sum(r["hitk"] for r in rows) / n, 3),
              "reaches_model_direct": round(sum(r["used"] for r in rows) / n, 3)}
    if args.translate:
        report["reaches_model_with_translation"] = round(
            sum(r["used"] or r.get("used_after_translation", False) for r in rows) / n, 3)
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--kb", required=True); m.add_argument("--n", type=int, default=50)
    m.add_argument("--out", required=True); m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score"); s.add_argument("--kb", required=True); s.add_argument("--cases", required=True)
    s.add_argument("--translate", action="store_true", help="also try the translation fallback (needs GEMINI_API_KEY)")
    args = ap.parse_args()
    (make if args.cmd == "make" else score)(args)


if __name__ == "__main__":
    main()
