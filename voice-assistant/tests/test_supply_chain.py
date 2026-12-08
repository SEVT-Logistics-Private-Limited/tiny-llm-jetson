"""Guards for the supply-chain controls in SECURITY.md, so they cannot silently regress."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
LOCK = ROOT / "voice-assistant" / "requirements.txt"
DOCKERFILE = ROOT / "voice-assistant" / "Dockerfile"


def test_workflows_found():
    assert WORKFLOWS, "no workflow files found"


def test_actions_pinned_to_commit_sha():
    unpinned = []
    for wf in WORKFLOWS:
        for n, line in enumerate(wf.read_text().splitlines(), 1):
            m = re.search(r"^\s*-?\s*uses:\s*(\S+)", line)
            if not m or m.group(1).startswith("./"):   # local reusable workflows are fine
                continue
            if not re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", m.group(1)):
                unpinned.append(f"{wf.name}:{n}: {m.group(1)}")
    assert not unpinned, "actions must be pinned to a full commit SHA:\n" + "\n".join(unpinned)


def test_checkouts_do_not_persist_credentials():
    for wf in WORKFLOWS:
        text = wf.read_text()
        assert text.count("actions/checkout@") == text.count("persist-credentials: false"), wf.name


def test_lock_file_hashes_every_package():
    text = LOCK.read_text()
    packages = re.findall(r"^([A-Za-z0-9._-]+(?:\[[^\]]+\])?==\S+)", text, re.M)
    assert len(packages) > 50, "requirements.txt does not look like the full lock"
    for block in re.split(r"\n(?=[A-Za-z0-9])", text):
        if re.match(r"[A-Za-z0-9._-]+(\[[^\]]+\])?==", block):
            assert "--hash=sha256:" in block, f"no hash for: {block.splitlines()[0]}"


def test_lock_installs_cpu_only_torch():
    text = LOCK.read_text()
    assert re.search(r"^torch==[0-9.]+\+cpu ", text, re.M), "torch must be the +cpu build"
    assert not re.search(r"^(nvidia-|triton==)", text, re.M), "CUDA packages must not be in the lock"


def test_docker_install_requires_hashes_and_base_is_digest_pinned():
    text = DOCKERFILE.read_text()
    assert re.search(r"^FROM \S+@sha256:[0-9a-f]{64}\s*$", text, re.M), "base image must be pinned by digest"
    installs = [l for l in text.splitlines() if "pip install" in l]
    assert installs and all("--require-hashes" in l for l in installs), installs


def test_deploy_pushes_only_immutable_tags():
    text = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
    pushed = re.findall(r"--image\s+(telugu-voice-ai:[^\\\n]*?)\s*\\?$", text, re.M)
    assert pushed == ["telugu-voice-ai:${{ github.sha }}"], pushed
