"""Repository-wide rules for loading models and data (security Phase 6).

- torch.load always passes weights_only=True: a full unpickle runs code from the file.
- no trust_remote_code=True: it runs Python shipped inside a Hub repo.
- no pickle / joblib / numpy allow_pickle loads.
- every Hub download (from_pretrained, hf_hub_download, load_dataset, SentenceTransformer)
  passes revision=, unless it loads a local folder.
"""
import ast
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}
HUB_LOADERS = {"from_pretrained", "hf_hub_download", "load_dataset", "SentenceTransformer", "snapshot_download"}
# First arguments that are local folders made by the scripts themselves, not Hub repo names.
LOCAL_PATH_NAMES = {"base_dir", "local_dir"}   # never a generic name like `path`


def python_files():
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def calls(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            yield name, node


def kw(node, name):
    return next((k.value for k in node.keywords if k.arg == name), None)


def rel(path, node):
    return f"{os.path.relpath(path, ROOT)}:{node.lineno}"


def is_local_path(arg):
    if isinstance(arg, ast.Call):                       # os.path.join(...), Path(...)
        return True
    return isinstance(arg, ast.Name) and arg.id in LOCAL_PATH_NAMES


FILES = list(python_files())


def test_scan_covers_the_ml_code():
    names = {os.path.relpath(p, ROOT) for p in FILES}
    assert "compression/ternary_qat_3b.py" in names and "research/scaling/test_tiny_llm_big.py" in names


def test_torch_load_is_always_weights_only():
    bad = [rel(p, n) for p in FILES for name, n in calls(p)
           if name == "load" and isinstance(n.func, ast.Attribute) and getattr(n.func.value, "id", "") == "torch"
           and not (isinstance(kw(n, "weights_only"), ast.Constant) and kw(n, "weights_only").value is True)]
    assert not bad, f"torch.load without weights_only=True: {bad}"


def test_no_remote_code_and_no_pickle_loads():
    bad = []
    for p in FILES:
        for name, n in calls(p):
            trc = kw(n, "trust_remote_code")
            if trc is not None and not (isinstance(trc, ast.Constant) and trc.value is False):
                bad.append(f"trust_remote_code at {rel(p, n)}")
            if name in ("load", "loads") and getattr(getattr(n.func, "value", None), "id", "") in ("pickle", "joblib", "dill"):
                bad.append(f"unpickle at {rel(p, n)}")
            ap = kw(n, "allow_pickle")
            if ap is not None and not (isinstance(ap, ast.Constant) and ap.value is False):
                bad.append(f"allow_pickle at {rel(p, n)}")
    assert not bad, bad


def test_hub_downloads_are_pinned_to_a_revision():
    unpinned = []
    for p in FILES:
        if os.sep + "tests" + os.sep in p or os.path.basename(p).startswith("test_finetune") \
                or os.path.basename(p).startswith("test_ternary"):
            continue   # tests build tiny local models
        for name, n in calls(p):
            target = n.args[0] if n.args else None
            if getattr(getattr(n.func, "value", None), "id", "") == "PeftModel" and len(n.args) > 1:
                target = n.args[1]                      # PeftModel.from_pretrained(model, adapter)
            if name in HUB_LOADERS and target is not None and not is_local_path(target) \
                    and kw(n, "revision") is None:
                unpinned.append(rel(p, n))
    assert not unpinned, f"Hub download without revision=: {unpinned}"


@pytest.mark.parametrize("path", ["compression/finetune_telugu_3b.py", "compression/ternary_qat_3b.py",
                                  "research/scaling/test_tiny_llm_big.py", "research/telugu/tiny_llm_telugu.py",
                                  "voice-assistant/api.py", "voice-assistant/Dockerfile"])
def test_pins_are_full_commit_hashes(path):
    text = open(os.path.join(ROOT, path), encoding="utf-8").read()
    pins = re.findall(r"""(?:revision=|REVISION=|REVISION", |": )["']?([0-9a-f]{7,64})["']?""", text)
    assert pins, f"no pinned revision in {path}"
    assert all(len(pin) == 40 for pin in pins), pins   # a full SHA-1, not a branch, tag or short hash


def test_image_and_api_pin_the_same_embedding_model_commit():
    dockerfile = open(os.path.join(ROOT, "voice-assistant", "Dockerfile")).read()
    api_src = open(os.path.join(ROOT, "voice-assistant", "api.py")).read()
    image_pin = re.search(r"ENV EMBED_MODEL_REVISION=([0-9a-f]{40})", dockerfile).group(1)
    assert f'"EMBED_MODEL_REVISION", "{image_pin}"' in api_src


def _load_script(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("script", ["compression/finetune_telugu_3b.py", "compression/ternary_qat_3b.py"])
def test_compression_scripts_refuse_unpinned_hub_repos(script, tmp_path):
    torch = pytest.importorskip("torch")   # noqa: F841  (the scripts import it)
    mod = _load_script(script)
    assert mod.hub_revision("meta-llama/Llama-3.2-3B-Instruct") == mod.PINNED_REVISIONS["meta-llama/Llama-3.2-3B-Instruct"]
    assert mod.hub_revision("someone/other-model", "a" * 40) == "a" * 40
    assert mod.hub_revision(str(tmp_path)) is None                       # a local folder
    with pytest.raises(SystemExit, match="not pinned"):
        mod.hub_revision("someone/other-model")


def test_checkpoints_in_the_formats_the_scripts_save_load_weights_only(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    model(torch.randn(2, 4)).sum().backward(); opt.step(); sched.step()
    shapes = {
        "research": {"model": model.state_dict(), "stoi": {"a": 0}, "itos": {0: "a"},
                     "config": dict(block_size=8, n_embd=4, n_head=1, n_layer=1, vocab_size=1)},
        "train_state": {"weights": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()},
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "step": 3,
                        "cfg": {"lr": 1e-4, "steps": 10}},
        "packed": {"packed": {"w": {"codes": torch.zeros(4, dtype=torch.uint8), "scale": torch.ones(1),
                                    "shape": torch.Size([2, 2]), "n": 4}},
                   "other": {"b": torch.zeros(2)}, "group": 64, "teacher": "meta-llama/x"},
    }
    for name, obj in shapes.items():
        torch.save(obj, tmp_path / f"{name}.pt")
        torch.load(tmp_path / f"{name}.pt", map_location="cpu", weights_only=True)

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    torch.save({"x": Evil()}, tmp_path / "evil.pt")
    with pytest.raises(Exception):
        torch.load(tmp_path / "evil.pt", map_location="cpu", weights_only=True)
