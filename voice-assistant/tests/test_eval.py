"""Tests for the evaluation scripts' arithmetic and parsing (no network, no knowledge base)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))

import latency  # noqa: E402
import retrieval  # noqa: E402


def test_percentile_nearest_rank():
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert latency.percentile(vals, 50) == 5 and latency.percentile(vals, 95) == 10
    assert latency.percentile([3.2], 95) == 3.2


def test_reads_server_sent_events():
    lines = ['data: {"type": "transcript", "text": "q"}', "", 'data: {"type": "chunk", "text": "జవాబు"}', ": ping"]
    assert [e["type"] for e in latency.read_events(lines)] == ["transcript", "chunk"]


def test_summary_reports_median_and_p95():
    rows = [{"first_piece_s": s, "first_audio_s": s + 0.5, "total_s": s + 2} for s in (0.4, 0.6, 0.8)]
    out = latency.summary(rows)
    assert out["first_piece_s"] == {"p50": 0.6, "p95": 0.8} and out["first_audio_s"]["p50"] == 1.1


def test_score_case_ranks_and_threshold():
    case = {"passage": "B"}
    hits = [(0.2, "A", "m"), (0.3, "B", "m"), (0.6, "C", "m")]
    assert retrieval.score_case(case, hits, 0.35) == {"hit1": False, "hitk": True, "used": True, "direct_dist": 0.2}
    assert retrieval.score_case(case, hits, 0.25)["used"] is False          # found, but too far to use
    assert retrieval.score_case({"passage": "Z"}, hits, 0.35)["hitk"] is False
