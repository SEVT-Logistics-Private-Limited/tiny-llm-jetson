import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_experiments as ce  # noqa: E402

TEMPLATE = (Path(ce.__file__).parent / "TEMPLATE.md").read_text(encoding="utf-8")
NOTEBOOK = json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def make(root: Path, name="2026-12-tiny-llm-500m", readme=TEMPLATE, files=None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    if readme is not None:
        (folder / "README.md").write_text(readme, encoding="utf-8")
    for rel, content in (files or {}).items():
        p = folder / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content) if isinstance(content, bytes) else p.write_text(content, encoding="utf-8")
    return folder


def test_repository_folder_passes():
    assert ce.check() == []


def test_good_experiment_passes(tmp_path):
    make(tmp_path, files={"notebook.ipynb": NOTEBOOK, "train.py": "print('hi')\n"})
    (tmp_path / "README.md").write_text("index")
    assert ce.check(tmp_path) == []


def test_template_has_every_required_section():
    for section in ce.REQUIRED_SECTIONS:
        assert f"\n{section}\n" in TEMPLATE


@pytest.mark.parametrize("name", ["tiny-llm", "2026-13-x", "2026-12-Tiny", "2026-12-a_b", "2026-12-"])
def test_bad_folder_name(tmp_path, name):
    make(tmp_path, name=name)
    assert any("folder name" in p for p in ce.check(tmp_path))


def test_missing_readme(tmp_path):
    make(tmp_path, readme=None)
    assert any("missing README.md" in p for p in ce.check(tmp_path))


def test_missing_section(tmp_path):
    make(tmp_path, readme=TEMPLATE.replace("## Weights", "## Weight"))
    problems = ce.check(tmp_path)
    assert len(problems) == 1 and "## Weights" in problems[0]


@pytest.mark.parametrize("name", ["model.pt", "model.safetensors", "sub/adapter.bin"])
def test_weights_rejected(tmp_path, name):
    make(tmp_path, files={name: b"\0"})
    assert any("Hugging Face" in p for p in ce.check(tmp_path))


def test_invalid_notebook(tmp_path):
    make(tmp_path, files={"notebook.ipynb": "{not json"})
    assert any("not a valid notebook" in p for p in ce.check(tmp_path))


def test_large_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "MAX_NOTEBOOK_MB", 0.0001)
    make(tmp_path, files={"notebook.ipynb": NOTEBOOK + " " * 500})
    assert any("over" in p and "MB" in p for p in ce.check(tmp_path))


@pytest.mark.parametrize("leaked", [
    "hf_" + "a1B2" * 9,
    "ghp_" + "x" * 36,
    "AIza" + "B" * 35,
    "sk-ant-" + "k" * 30,
    "-----BEGIN RSA PRIVATE KEY-----",
])
def test_leaked_key_in_notebook_output(tmp_path, leaked):
    nb = {"cells": [{"cell_type": "code", "source": [], "outputs": [{"text": [f"value={leaked}"]}]}]}
    make(tmp_path, files={"notebook.ipynb": json.dumps(nb)})
    assert any("Revoke" in p for p in ce.check(tmp_path))


def test_colab_secrets_usage_is_fine(tmp_path):
    make(tmp_path, files={"train.py": 'HF_TOKEN = userdata.get("HF_TOKEN")\nprint("hf_hub ok")\n'})
    assert ce.check(tmp_path) == []


def test_stray_top_level_file(tmp_path):
    (tmp_path / "notebook.ipynb").write_text(NOTEBOOK)
    assert any("inside an experiment folder" in p for p in ce.check(tmp_path))


def test_checkpoints_folder_ignored(tmp_path):
    make(tmp_path, files={".ipynb_checkpoints/notebook-checkpoint.ipynb": "{bad"})
    assert ce.check(tmp_path) == []
