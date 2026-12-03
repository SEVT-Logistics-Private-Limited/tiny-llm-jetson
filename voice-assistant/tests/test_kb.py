"""Tests for loading the knowledge base: the copy to local disk, the wait, and multi-section retrieval."""
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("GEMINI_API_KEY", "test-key")

import pytest  # noqa: E402
import api  # noqa: E402
import start  # noqa: E402

UID, GID = os.getuid(), os.getgid()


# ── start.py: copy the share to local disk ───────────────────────────────────
def test_copy_kb_copies_and_marks_ready(tmp_path):
    src = tmp_path / "share"
    (src / "index").mkdir(parents=True)
    (src / "chroma.sqlite3").write_bytes(b"db")
    (src / "index" / "data.bin").write_bytes(b"x" * 10)
    dst, ready, failed = tmp_path / "local" / "kb", tmp_path / "local" / "kb.ready", tmp_path / "local" / "kb.failed"
    assert start.copy_kb(str(src), str(dst), UID, GID, str(ready), str(failed))
    assert (dst / "chroma.sqlite3").read_bytes() == b"db" and (dst / "index" / "data.bin").exists()
    assert ready.exists() and not failed.exists() and not (tmp_path / "local" / "kb.tmp").exists()


def test_copy_kb_replaces_an_old_copy(tmp_path):
    src, dst = tmp_path / "share", tmp_path / "kb"
    src.mkdir(); (src / "new.txt").write_text("new")
    dst.mkdir(); (dst / "old.txt").write_text("old")
    assert start.copy_kb(str(src), str(dst), UID, GID, str(tmp_path / "r"), str(tmp_path / "f"))
    assert sorted(os.listdir(dst)) == ["new.txt"]


@pytest.mark.parametrize("make_src", [lambda p: None, lambda p: p.mkdir()])   # missing, or empty
def test_copy_kb_records_why_it_failed(tmp_path, make_src):
    src = tmp_path / "share"
    make_src(src)
    ready, failed = tmp_path / "kb.ready", tmp_path / "kb.failed"
    ready.write_text("stale from an earlier start")
    assert not start.copy_kb(str(src), str(tmp_path / "kb"), UID, GID, str(ready), str(failed))
    assert not ready.exists() and "missing or empty" in failed.read_text()


def test_start_as_normal_user_runs_the_server_without_copying(monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("checks the non-root path")
    seen = {}
    monkeypatch.setattr(start, "_copy_in_background", lambda *a: pytest.fail("must not copy without root"))
    monkeypatch.setattr(start.os, "execvp", lambda f, args: seen.update(args=args))
    start.main()
    assert seen["args"][:2] == ["uvicorn", "api:app"]


# ── api.py: wait for the copy ────────────────────────────────────────────────
def test_wait_returns_when_copy_is_ready(tmp_path, monkeypatch):
    ready = tmp_path / "kb.ready"; ready.write_text("ok")
    monkeypatch.setattr(api, "KB_READY_FILE", str(ready))
    monkeypatch.setattr(api, "KB_FAILED_FILE", str(tmp_path / "kb.failed"))
    assert api._wait_for_kb_copy()


def test_wait_stops_when_copy_failed(tmp_path, monkeypatch, capsys):
    (tmp_path / "kb.failed").write_text("FileNotFoundError: /mnt/vehicledata is missing or empty")
    monkeypatch.setattr(api, "KB_READY_FILE", str(tmp_path / "kb.ready"))
    monkeypatch.setattr(api, "KB_FAILED_FILE", str(tmp_path / "kb.failed"))
    assert not api._wait_for_kb_copy()
    assert "missing or empty" in capsys.readouterr().out


def test_no_wait_without_a_ready_file(monkeypatch):
    monkeypatch.setattr(api, "KB_READY_FILE", "")
    assert api._wait_for_kb_copy()


# ── Retrieval: several matching sections ─────────────────────────────────────
class MultiCollection:
    def __init__(self, hits):
        self.hits, self.n = hits, None

    def query(self, query_embeddings, n_results, where=None):
        self.n = n_results
        hits = self.hits[:n_results]
        return {"documents": [[h[1] for h in hits]], "distances": [[h[0] for h in hits]],
                "metadatas": [[{"source": h[2]} for h in hits]]}


@pytest.fixture
def kb(monkeypatch):
    def setup(hits):
        col = MultiCollection(hits)
        monkeypatch.setattr(api, "_manuals_collection", col)
        monkeypatch.setattr(api, "_embed_model", SimpleNamespace(encode=lambda t: SimpleNamespace(tolist=lambda: [[0.0]])))
        monkeypatch.setattr(api, "gemini_translate", lambda *a: pytest.fail("no translation for a direct hit"))
        return col
    return setup


def test_close_sections_are_all_used_best_first(kb):
    col = kb([(0.20, "Oil capacity 3.5 L", "a.pdf"), (0.30, "Change oil every 10,000 km", "b.pdf"),
              (0.50, "Tyre pressure 32 psi", "a.pdf")])
    ctx = api.retrieve_manual_context("ఆయిల్?")
    assert col.n == api.RAG_TOP_K
    assert ctx["passage"] == "Oil capacity 3.5 L\n\nChange oil every 10,000 km"   # the 0.50 one is too far
    assert ctx["source"] == "a.pdf, b.pdf"


def test_context_stays_within_its_budget_and_has_no_repeats(kb, monkeypatch):
    monkeypatch.setattr(api, "RAG_CONTEXT_CHARS", 2000)
    long = "x" * 1500
    kb([(0.10, long, "a.pdf"), (0.15, long, "a.pdf"), (0.20, "y" * 400, "c.pdf")])
    ctx = api.retrieve_manual_context("q")
    assert ctx["passage"] == long[:1200] + "\n\n" + "y" * 400   # repeat skipped, total ≤ 2000
    assert ctx["source"] == "a.pdf, c.pdf"


def test_start_as_root_copies_then_serves_as_the_unprivileged_user(tmp_path):
    """The container path: copy as root, then run the server as SERVICE_USER (here: nobody)."""
    if os.geteuid() != 0:
        pytest.skip("needs root, like the container's entry point")
    import subprocess
    src = tmp_path / "share"; src.mkdir(); (src / "chroma.sqlite3").write_bytes(b"db")
    import tempfile
    from pathlib import Path
    out = Path(tempfile.mkdtemp(dir="/tmp")); os.chmod(out, 0o777)   # pytest's own folders are root-only
    env = dict(os.environ, SERVICE_USER="nobody", KB_SOURCE=str(src), KB_PATH=str(tmp_path / "kb"),
               KB_READY_FILE=str(tmp_path / "kb.ready"), KB_FAILED_FILE=str(tmp_path / "kb.failed"))
    code = ("import start; start.SERVER = ['sh', '-c', 'id -u > %s/uid']; start.main()" % out)
    subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(HERE), env=env, check=True, timeout=30)
    import pwd
    nobody = pwd.getpwnam("nobody").pw_uid
    for _ in range(50):
        if (tmp_path / "kb.ready").exists():
            break
        import time; time.sleep(0.1)
    assert (out / "uid").read_text().strip() == str(nobody)          # the server is not root
    assert (tmp_path / "kb.ready").exists()
    assert os.stat(tmp_path / "kb" / "chroma.sqlite3").st_uid == nobody   # and owns its copy
