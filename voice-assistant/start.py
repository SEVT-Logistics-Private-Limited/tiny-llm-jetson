"""Container entry point. Runs entirely as the unprivileged service user (uid 10001).

The vehicle-manual knowledge base lives on an Azure Files share mounted at KB_SOURCE. SQLite
(which ChromaDB uses) is unreliable on network file systems, so:

1. a background process copies the share to local disk (KB_PATH) and writes KB_READY_FILE
   (or KB_FAILED_FILE with the reason);
2. the service starts at once and loads the copy as soon as it is ready (api.py waits for
   KB_READY_FILE).

The share is mounted with uid/gid 10001 (deploy.yml sets its mount options), so no root step
is needed: the image declares USER yodha and this script refuses to run as root.

KB_SOURCE is set by the Dockerfile; without it (tests, a laptop) the copy is skipped.
"""
import os
import shutil
import sys
import time

KB_SOURCE = os.environ.get("KB_SOURCE", "")
KB_PATH = os.environ.get("KB_PATH", "/var/lib/yodha/kb")
KB_READY_FILE = os.environ.get("KB_READY_FILE", "/var/lib/yodha/kb.ready")
KB_FAILED_FILE = os.environ.get("KB_FAILED_FILE", "/var/lib/yodha/kb.failed")
# 0.0.0.0 is required inside the container: ingress reaches the app over the container network.
SERVER = ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]  # nosec B104


def _make_writable(path):
    """The share is mounted read-only (dirs 0550, files 0440) and copytree keeps those modes.
    ChromaDB opens its SQLite file read-write and adds journal files, so the local copy must
    be writable by its owner (the service user); nobody else needs any access."""
    os.chmod(path, 0o700)
    for root, dirs, files in os.walk(path):
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o700)
        for name in files:
            os.chmod(os.path.join(root, name), 0o600)


def copy_kb(src, dst, ready_file, failed_file):
    """Copy src to dst atomically (via dst.tmp) and record the outcome. Returns True on success."""
    for marker in (ready_file, failed_file):
        if os.path.exists(marker):
            os.remove(marker)
    os.makedirs(os.path.dirname(ready_file), exist_ok=True)
    try:
        if not os.path.isdir(src) or not os.listdir(src):
            raise FileNotFoundError(f"{src} is missing or empty: is the Azure Files share mounted?")
        t0 = time.monotonic()
        tmp = dst + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        _make_writable(tmp)
        shutil.rmtree(dst, ignore_errors=True)
        os.rename(tmp, dst)
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs)
        with open(ready_file, "w") as f:
            f.write(dst)
        print(f"kb: copied {src} to {dst} ({size / 1e6:.1f} MB, {time.monotonic() - t0:.1f} s)", flush=True)
        return True
    except Exception as e:
        with open(failed_file, "w") as f:
            f.write(f"{type(e).__name__}: {e}")
        print(f"kb: copy failed, the knowledge base stays disabled ({type(e).__name__}: {e})", flush=True)
        return False


def _copy_in_background():
    """Double fork, so the copy runs on while the service starts and leaves no zombie behind."""
    if os.fork():
        os.wait()
        return
    if os.fork():
        os._exit(0)
    ok = copy_kb(KB_SOURCE, KB_PATH, KB_READY_FILE, KB_FAILED_FILE)
    os._exit(0 if ok else 1)


def main():
    if os.geteuid() == 0:
        # The image runs as uid 10001; root here means the runtime overrode USER. Refuse rather
        # than serve with full privileges.
        sys.exit("start: refusing to run as root. Run the image as its default user (uid 10001).")
    if KB_SOURCE:
        _copy_in_background()
    sys.stdout.flush()
    os.execvp(SERVER[0], SERVER)


if __name__ == "__main__":
    main()
