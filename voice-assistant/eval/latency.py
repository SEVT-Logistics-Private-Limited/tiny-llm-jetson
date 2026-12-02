"""Measure Yodha's reply speed against a deployed service, the way the page experiences it.

For each question: POST /converse_text_stream and time the first answer piece and the whole
answer, then POST /tts with that first piece and time it. "first audio" = first piece + its
speech, the wait before the user hears anything (browser speech recognition not included).

    YODHA_PASSWORD=... python voice-assistant/eval/latency.py \\
        --url https://<app>.azurecontainerapps.io --email you@example.com

The password is read from YODHA_PASSWORD only, never from the command line.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import requests


def percentile(values, p):
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    ordered = sorted(values)
    k = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[k - 1]


def read_events(lines):
    """Yield the JSON events of a Server-Sent Events stream, given its text lines."""
    for line in lines:
        if line and line.startswith("data: "):
            yield json.loads(line[len("data: "):])


def ask(session, url, question, timeout=60):
    """One question: seconds to the first piece, to the whole answer, and to speak the first piece."""
    t0 = time.monotonic()
    first, first_text = None, None
    with session.post(f"{url}/converse_text_stream", json={"text": question, "history": []},
                      stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for ev in read_events(r.iter_lines(decode_unicode=True)):
            if ev["type"] == "chunk" and first is None:
                first, first_text = time.monotonic() - t0, ev["text"]
            if ev["type"] == "error":
                raise RuntimeError(ev.get("msg"))
    total = time.monotonic() - t0
    t1 = time.monotonic()
    session.post(f"{url}/tts", json={"text": first_text}, timeout=timeout).raise_for_status()
    return {"first_piece_s": first, "total_s": total, "tts_s": time.monotonic() - t1}


def summary(rows):
    out = {}
    for key in ("first_piece_s", "first_audio_s", "total_s"):
        vals = [r[key] for r in rows]
        out[key] = {"p50": round(statistics.median(vals), 2), "p95": round(percentile(vals, 95), 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--email", required=True)
    ap.add_argument("--questions", default=os.path.join(os.path.dirname(__file__), "questions_te.txt"))
    ap.add_argument("--runs", type=int, default=1, help="times to ask each question")
    args = ap.parse_args()
    password = os.environ.get("YODHA_PASSWORD")
    if not password:
        sys.exit("Set YODHA_PASSWORD")
    url = args.url.rstrip("/")
    questions = [q.strip() for q in open(args.questions, encoding="utf-8") if q.strip() and not q.startswith("#")]
    s = requests.Session()
    r = s.post(f"{url}/auth/login", json={"email": args.email, "password": password}, timeout=30)
    r.raise_for_status()
    s.headers["Authorization"] = f"Bearer {r.json()['token']}"
    rows = []
    for _ in range(args.runs):
        for q in questions:
            m = ask(s, url, q)
            m["first_audio_s"] = m["first_piece_s"] + m["tts_s"]
            rows.append(m)
            print(f"{m['first_piece_s']:5.2f} s first piece · {m['first_audio_s']:5.2f} s first audio · "
                  f"{m['total_s']:5.2f} s whole answer · {q}")
    print(json.dumps(summary(rows), indent=2))


if __name__ == "__main__":
    main()
