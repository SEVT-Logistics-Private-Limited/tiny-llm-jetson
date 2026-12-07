"""Check the experiments/ folder before it is merged.

Run:  python experiments/check_experiments.py        (exit code 1 on any problem)

Rules (see experiments/README.md):
  * one folder per experiment, named YYYY-MM-short-name (lowercase, digits, hyphens)
  * every experiment folder has a README.md with the template's required sections
  * notebooks are valid JSON and at most MAX_NOTEBOOK_MB
  * no model weights (they go to Hugging Face) and no file over MAX_FILE_MB
  * no API keys or tokens anywhere, including notebook outputs

Standard library only, so it runs anywhere (CI, Colab, a laptop).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MAX_NOTEBOOK_MB = 10
MAX_FILE_MB = 25

# Files in experiments/ itself that are not experiments.
TOP_LEVEL_FILES = {"README.md", "TEMPLATE.md", "check_experiments.py"}
TOP_LEVEL_DIRS = {"tests", "__pycache__", ".pytest_cache"}

FOLDER_NAME = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-[a-z0-9]+(-[a-z0-9]+)*$")

REQUIRED_SECTIONS = ("## Goal", "## Data", "## Setup", "## Result", "## Weights")

WEIGHT_SUFFIXES = {".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".gguf", ".onnx", ".h5", ".npz"}

# Shapes of leaked access keys, labelled by provider. Only the file path and the provider label are
# ever printed, never the matched text.
LEAK_PATTERNS = (
    ("Hugging Face", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("GitHub", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}|\bgithub_pat_[A-Za-z0-9_]{50,}")),
    ("Google", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}")),
    ("OpenAI/Anthropic", re.compile(r"\bsk-(ant-)?[A-Za-z0-9_\-]{20,}")),
    ("AWS", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("PEM", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".toml", ".sh", ".csv", ".log"}


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT.parent))
    except ValueError:   # a folder outside the repo (tests)
        return str(path)


def check_leaks(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return [f"{_rel(path)}: cannot read ({e})"]
    return [
        f"{_rel(path)}: contains what looks like a {provider} access key. "
        "Revoke it first, then remove it and use Colab Secrets instead"
        for provider, pattern in LEAK_PATTERNS
        if pattern.search(text)
    ]


def check_notebook(path: Path) -> list[str]:
    problems = []
    size_mb = path.stat().st_size / 1e6
    if size_mb > MAX_NOTEBOOK_MB:
        problems.append(
            f"{_rel(path)}: {size_mb:.1f} MB is over {MAX_NOTEBOOK_MB} MB. "
            "Clear the big outputs (images, long logs) and keep the final numbers in README.md"
        )
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        problems.append(f"{_rel(path)}: not a valid notebook ({e})")
        return problems
    if not isinstance(nb, dict) or "cells" not in nb:
        problems.append(f"{_rel(path)}: not a valid notebook (no 'cells')")
    return problems


def check_readme(folder: Path) -> list[str]:
    readme = folder / "README.md"
    if not readme.is_file():
        return [f"{_rel(folder)}: missing README.md (copy experiments/TEMPLATE.md)"]
    text = readme.read_text(encoding="utf-8", errors="replace")
    missing = [s for s in REQUIRED_SECTIONS if not re.search(rf"^{re.escape(s)}\b", text, re.M)]
    return [f"{_rel(readme)}: missing section(s) {', '.join(missing)}"] if missing else []


def check_file(path: Path) -> list[str]:
    problems = []
    suffix = path.suffix.lower()
    if suffix in WEIGHT_SUFFIXES:
        problems.append(f"{_rel(path)}: model weights do not go in git. Upload to Hugging Face and link it in README.md")
    elif path.stat().st_size / 1e6 > MAX_FILE_MB and suffix != ".ipynb":
        problems.append(f"{_rel(path)}: over {MAX_FILE_MB} MB. Large files (data, weights) belong on Hugging Face")
    if suffix == ".ipynb":
        problems += check_notebook(path)
    if suffix in TEXT_SUFFIXES:
        problems += check_leaks(path)
    return problems


def check(root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(".") or entry.name in TOP_LEVEL_DIRS:
            continue
        if entry.is_file():
            if entry.name not in TOP_LEVEL_FILES:
                problems.append(f"{_rel(entry)}: put files inside an experiment folder (experiments/YYYY-MM-name/)")
            continue
        if not FOLDER_NAME.match(entry.name):
            problems.append(f"{_rel(entry)}: folder name must look like 2026-12-tiny-llm-500m (YYYY-MM-name, lowercase)")
        problems += check_readme(entry)
        for path in sorted(entry.rglob("*")):
            if path.is_file() and ".ipynb_checkpoints" not in path.parts:
                problems += check_file(path)
    return problems


def main() -> int:
    problems = check()
    for p in problems:
        print(f"✗ {p}")
    if problems:
        print(f"\n{len(problems)} problem(s). See experiments/README.md for the rules.")
        return 1
    print("experiments/: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
