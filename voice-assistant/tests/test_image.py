"""The image is built from an allow-list .dockerignore: every file the Dockerfile copies must be on it."""
import fnmatch
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def test_every_copied_path_is_allowed_by_dockerignore():
    allowed = [l[1:].strip() for l in open(os.path.join(ROOT, ".dockerignore")) if l.startswith("!")]
    dockerfile = open(os.path.join(ROOT, "voice-assistant", "Dockerfile")).read()
    sources = []
    for line in re.findall(r"^COPY\s+(.+)$", dockerfile, re.M):
        parts = [p for p in line.split() if not p.startswith("--")]
        sources += parts[:-1]                      # the last one is the destination
    assert sources
    for src in sources:
        assert os.path.exists(os.path.join(ROOT, src)), f"{src} does not exist"
        assert any(src == a or src.startswith(a.rstrip("/") + "/") or fnmatch.fnmatch(src, a) for a in allowed), \
            f"{src} is copied by the Dockerfile but excluded by .dockerignore"


def test_image_runs_as_non_root_and_ci_enforces_the_hardened_runtime():
    dockerfile = open(os.path.join(ROOT, "voice-assistant", "Dockerfile")).read()
    users = re.findall(r"^USER\s+(\S+)", dockerfile, re.M)
    assert users and users[-1] == "10001:10001"                    # the last USER wins
    assert dockerfile.rstrip().splitlines()[-1].startswith("CMD")   # and nothing after it re-roots
    scan = open(os.path.join(ROOT, ".github", "workflows", "image-scan.yml")).read()
    assert ".github/scripts/image_smoke_test.sh" in scan
    smoke = open(os.path.join(ROOT, ".github", "scripts", "image_smoke_test.sh")).read()
    for flag in ("--read-only", "--cap-drop ALL", "no-new-privileges", "--network none", "--user 0"):
        assert flag in smoke, flag
