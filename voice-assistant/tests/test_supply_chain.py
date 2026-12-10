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


def test_every_local_module_the_service_imports_is_in_the_image():
    """A module missing from the Dockerfile COPY or the .dockerignore allow-list builds fine
    and then crashes the container at start-up."""
    app_dir = ROOT / "voice-assistant"
    local = {p.stem for p in app_dir.glob("*.py")}
    needed, todo = set(), ["api", "start"]
    while todo:
        mod = todo.pop()
        if mod in needed:
            continue
        needed.add(mod)
        src = (app_dir / f"{mod}.py").read_text()
        todo += [m for m in re.findall(r"^\s*(?:import|from)\s+(\w+)", src, re.M) if m in local]
    copied = set(re.findall(r"voice-assistant/(\w+)\.py", DOCKERFILE.read_text()))
    allowed = set(re.findall(r"^!voice-assistant/(\w+)\.py$", (ROOT / ".dockerignore").read_text(), re.M))
    assert needed <= copied, f"not copied into the image: {needed - copied}"
    assert needed <= allowed, f"excluded by .dockerignore: {needed - allowed}"


def test_branch_ruleset_requires_checks_that_exist_and_always_run():
    """A required check that is renamed, or only runs for some paths, blocks every merge."""
    import json
    import yaml
    ruleset = json.loads((ROOT / ".github" / "rulesets" / "main.json").read_text())
    rules = {r["type"]: r.get("parameters", {}) for r in ruleset["rules"]}
    assert {"deletion", "non_fast_forward", "pull_request", "required_status_checks"} <= set(rules)
    assert rules["pull_request"]["required_approving_review_count"] >= 1
    assert all(a["bypass_mode"] == "pull_request" for a in ruleset["bypass_actors"])   # never direct pushes
    required = {c["context"] for c in rules["required_status_checks"]["required_status_checks"]}
    always_run = {"CodeQL"}                       # GitHub's default CodeQL setup reports this check
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        wf = yaml.safe_load(path.read_text())
        on = wf.get(True, wf.get("on"))
        pr = on.get("pull_request", "absent") if isinstance(on, dict) else "absent"
        if pr == "absent" or (isinstance(pr, dict) and pr.get("paths")):
            continue                               # not run on every pull request
        always_run |= {job.get("name", key) for key, job in wf["jobs"].items()}
    assert required and required <= always_run, required - always_run


def test_deploy_logs_in_with_oidc_only():
    """No long-lived Azure credential may come back into the deploy workflow."""
    deploy = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
    assert "AZURE_CREDENTIALS" not in deploy and "creds:" not in deploy
    assert "client-id: ${{ secrets.AZURE_CLIENT_ID }}" in deploy
    assert "id-token: write" in deploy
