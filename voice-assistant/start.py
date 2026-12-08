"""Container entry point.

The vehicle-manual knowledge base lives on an Azure Files share mounted at KB_SOURCE. Read
straight from the share, it only loaded while the service ran as root, and SQLite (which
ChromaDB uses) is unreliable on network file systems anyway. So, as root:

1. a background process copies the share to local disk (KB_PATH), gives the copy to the
   service's own user, and writes KB_READY_FILE (or KB_FAILED_FILE with the reason);
2. the service itself starts at once as the unprivileged user (uid 10001) and loads the
   copy as soon as it is ready (api.py waits for KB_READY_FILE).

Run as a normal user (tests, a laptop), it skips the copy and starts the service unchanged.
"""
import os
import pwd
import shutil
import sys
import time

SERVICE_USER = os.environ.get("SERVICE_USER", "yodha")
KB_SOURCE = os.environ.get("KB_SOURCE", "/mnt/vehicledata")
KB_PATH = os.environ.get("KB_PATH", "/var/lib/yodha/kb")
KB_READY_FILE = os.environ.get("KB_READY_FILE", "/var/lib/yodha/kb.ready")
KB_FAILED_FILE = os.environ.get("KB_FAILED_FILE", "/var/lib/yodha/kb.failed")
# 0.0.0.0 is required inside the container: ingress reaches the app over the container network.
SERVER = ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]  # nosec B104


def _chown_tree(path, uid, gid):
    os.chown(path, uid, gid)
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.chown(os.path.join(root, name), uid, gid, follow_symlinks=False)


def copy_kb(src, dst, uid, gid, ready_file, failed_file):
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
        _chown_tree(tmp, uid, gid)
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


def _copy_in_background(uid, gid):
    """Double fork, so the copy runs on while the service starts and leaves no zombie behind."""
    if os.fork():
        os.wait()
        return
    if os.fork():
        os._exit(0)
    ok = copy_kb(KB_SOURCE, KB_PATH, uid, gid, KB_READY_FILE, KB_FAILED_FILE)
    os._exit(0 if ok else 1)


def main():
    if os.geteuid() == 0:
        user = pwd.getpwnam(SERVICE_USER)
        _copy_in_background(user.pw_uid, user.pw_gid)
        os.setgroups([])
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)
        os.environ["HOME"] = user.pw_dir
    sys.stdout.flush()
    os.execvp(SERVER[0], SERVER)


if __name__ == "__main__":
    main()
