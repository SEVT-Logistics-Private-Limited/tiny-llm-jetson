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


# ── start.py: copy the share to local disk ───────────────────────────────────
def test_copy_kb_copies_and_marks_ready(tmp_path):
    src = tmp_path / "share"
    (src / "index").mkdir(parents=True)
    (src / "chroma.sqlite3").write_bytes(b"db")
    (src / "index" / "data.bin").write_bytes(b"x" * 10)
    dst, ready, failed = tmp_path / "local" / "kb", tmp_path / "local" / "kb.ready", tmp_path / "local" / "kb.failed"
    assert start.copy_kb(str(src), str(dst), str(ready), str(failed))
    assert (dst / "chroma.sqlite3").read_bytes() == b"db" and (dst / "index" / "data.bin").exists()
    assert ready.exists() and not failed.exists() and not (tmp_path / "local" / "kb.tmp").exists()


def test_copy_kb_makes_a_read_only_share_writable_for_its_owner(tmp_path):
    """Production mounts the share with dir_mode=0550, file_mode=0440; ChromaDB must write the copy."""
    src = tmp_path / "share"
    (src / "index").mkdir(parents=True)
    (src / "chroma.sqlite3").write_bytes(b"db")
    (src / "index" / "data.bin").write_bytes(b"x")
    for f in (src / "chroma.sqlite3", src / "index" / "data.bin"):
        os.chmod(f, 0o440)
    for d in (src / "index", src):
        os.chmod(d, 0o550)
    try:
        dst = tmp_path / "kb"
        assert start.copy_kb(str(src), str(dst), str(tmp_path / "r"), str(tmp_path / "f"))
        for path in (dst, dst / "index"):
            assert os.stat(path).st_mode & 0o777 == 0o750
        for path in (dst / "chroma.sqlite3", dst / "index" / "data.bin"):
            assert os.stat(path).st_mode & 0o777 == 0o640
    finally:
        for d in (src, src / "index"):
            os.chmod(d, 0o750)


def test_copy_kb_replaces_an_old_copy(tmp_path):
    src, dst = tmp_path / "share", tmp_path / "kb"
    src.mkdir(); (src / "new.txt").write_text("new")
    dst.mkdir(); (dst / "old.txt").write_text("old")
    assert start.copy_kb(str(src), str(dst), str(tmp_path / "r"), str(tmp_path / "f"))
    assert sorted(os.listdir(dst)) == ["new.txt"]


@pytest.mark.parametrize("make_src", [lambda p: None, lambda p: p.mkdir()])   # missing, or empty
def test_copy_kb_records_why_it_failed(tmp_path, make_src):
    src = tmp_path / "share"
    make_src(src)
    ready, failed = tmp_path / "kb.ready", tmp_path / "kb.failed"
    ready.write_text("stale from an earlier start")
    assert not start.copy_kb(str(src), str(tmp_path / "kb"), str(ready), str(failed))
    assert not ready.exists() and "missing or empty" in failed.read_text()


def _fake_exec(monkeypatch, seen):
    monkeypatch.setattr(start.os, "execvp", lambda f, args: seen.update(args=args))


def test_start_without_kb_source_runs_the_server_without_copying(monkeypatch):
    seen = {}
    monkeypatch.setattr(start.os, "geteuid", lambda: 10001)
    monkeypatch.setattr(start, "KB_SOURCE", "")
    monkeypatch.setattr(start, "_copy_in_background", lambda: pytest.fail("no KB_SOURCE, no copy"))
    _fake_exec(monkeypatch, seen)
    start.main()
    assert seen["args"][:2] == ["uvicorn", "api:app"]


def test_start_copies_as_the_service_user_then_runs_the_server(monkeypatch):
    seen, copies = {}, []
    monkeypatch.setattr(start.os, "geteuid", lambda: 10001)
    monkeypatch.setattr(start, "KB_SOURCE", "/mnt/share")
    monkeypatch.setattr(start, "_copy_in_background", lambda: copies.append(1))
    _fake_exec(monkeypatch, seen)
    start.main()
    assert copies == [1] and seen["args"][:2] == ["uvicorn", "api:app"]


def test_start_refuses_to_run_as_root(monkeypatch):
    monkeypatch.setattr(start.os, "geteuid", lambda: 0)
    monkeypatch.setattr(start, "_copy_in_background", lambda: pytest.fail("no copy as root"))
    monkeypatch.setattr(start.os, "execvp", lambda *a: pytest.fail("must not start the server as root"))
    with pytest.raises(SystemExit) as e:
        start.main()
    assert "root" in str(e.value)


def test_start_never_changes_user():
    """The privilege drop is gone: nothing in start.py can switch users."""
    src = open(start.__file__).read()
    for call in ("setuid", "setgid", "setgroups", "chown", "pwd"):
        assert call not in src, call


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


def test_start_end_to_end_as_an_unprivileged_user():
    """The container path, for real: an unprivileged process copies the share and starts the server."""
    import pwd
    import shutil
    import subprocess
    import tempfile
    import time
    from pathlib import Path
    python, user = sys.executable, None
    if os.geteuid() == 0:   # some test containers run as root: drop to nobody, as the image does
        python, user = shutil.which("python3"), pwd.getpwnam("nobody").pw_uid
    base = Path(tempfile.mkdtemp(dir="/tmp"))   # world-traversable, unlike pytest's tmp_path as root
    try:
        share, state = base / "share", base / "state"
        share.mkdir(); state.mkdir()
        (share / "chroma.sqlite3").write_bytes(b"db")
        shutil.copy(start.__file__, base / "start.py")
        for path, mode in ((base, 0o755), (share, 0o755), (share / "chroma.sqlite3", 0o644), (state, 0o777),
                           (base / "start.py", 0o644)):
            os.chmod(path, mode)
        env = dict(os.environ, KB_SOURCE=str(share), KB_PATH=str(state / "kb"),
                   KB_READY_FILE=str(state / "kb.ready"), KB_FAILED_FILE=str(state / "kb.failed"))
        code = f"import start; start.SERVER = ['sh', '-c', 'id -u > {state}/uid']; start.main()"
        subprocess.run([python, "-c", code], cwd=base, env=env, check=True, timeout=30, user=user)
        for _ in range(50):
            if (state / "kb.ready").exists() or (state / "kb.failed").exists():
                break
            time.sleep(0.1)
        assert (state / "kb.ready").exists(), (state / "kb.failed").read_text()
        assert (state / "uid").read_text().strip() == str(user if user is not None else os.geteuid())
        assert (state / "uid").read_text().strip() != "0"
        assert (state / "kb" / "chroma.sqlite3").read_bytes() == b"db"
    finally:
        shutil.rmtree(base, ignore_errors=True)
