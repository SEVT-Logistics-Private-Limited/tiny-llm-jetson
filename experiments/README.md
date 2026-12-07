# Experiments

Every model-training run lives here: the Colab notebook as it was run, plus a short write-up, so anyone joining the team can see what was tried, with what data, and what happened.

- **Code that has grown up** (reused, tested, imported) moves to `research/` or `compression/`. The experiment folder keeps the original notebook and links to it.
- **Weights and datasets never go in git.** Weights go to [Hugging Face](https://huggingface.co/RishikUttejSasanala); datasets are linked by name and version.

## Folder layout

```
experiments/
├── README.md                  ← this file: rules + index of every experiment
├── TEMPLATE.md                ← copy to <folder>/README.md
├── check_experiments.py       ← runs on every pull request that touches experiments/
└── 2026-12-tiny-llm-500m/     ← one folder per experiment: YYYY-MM-short-name
    ├── README.md              ← required: goal, data, setup, result, weights
    ├── notebook.ipynb         ← the Colab notebook, outputs included
    └── train.py               ← optional: clean script version
```

## Adding an experiment from Colab

**1. Create a branch on GitHub** (Colab cannot create one).
On the repo page, open the branch menu (shows `main`), type e.g. `exp/tiny-llm-500m`, click **Create branch**.

**2. Train in Colab as usual.**
- Save checkpoints to Google Drive (`from google.colab import drive; drive.mount('/content/drive')`): Colab disconnects.
- Keys (Hugging Face, Gemini, GitHub) go in the 🔑 **Secrets** panel on the left, never in a cell:
  ```python
  from google.colab import userdata
  HF_TOKEN = userdata.get("HF_TOKEN")
  ```
- Print the final loss and a sample output; that is your result.

**3. Push the notebook to the branch.**
Colab menu → **File → Save a copy in GitHub**:
- Repository: `SEVT-Logistics-Private-Limited/tiny-llm-jetson` (tick **Include private repos**)
- Branch: the one from step 1
- File path: `experiments/2026-12-tiny-llm-500m/notebook.ipynb`
- Untick **Include a link to Colaboratory** if you prefer a clean notebook

First time only: Colab asks to connect your GitHub account. If the repository does not show up, an organization owner must approve the **Colaboratory** app (GitHub → organization **Settings → Third-party access**).

No Colab access to GitHub? **File → Download → Download .ipynb**, then on GitHub open the branch, **Add file → Upload files** into the experiment folder.

**4. Write the README.**
On GitHub (branch from step 1): **Add file → Create new file** → `experiments/2026-12-tiny-llm-500m/README.md`, paste [`TEMPLATE.md`](TEMPLATE.md), fill it in.

**5. Upload the weights to Hugging Face** (if worth keeping) and put the link in the README's **Weights** section.

**6. Open a pull request** into `main`, add a row to the index below, and ask someone to review. The **Experiments** check must pass before merging.

## Rules (checked automatically)

| Rule | Why |
|---|---|
| Folder name `YYYY-MM-short-name`, lowercase | Sorted by date, easy to find |
| `README.md` with sections Goal, Data, Setup, Result, Weights | Results survive even if the notebook is unreadable |
| Notebook ≤ 10 MB, valid JSON | Big image/log outputs make the repo slow; clear them and keep numbers in the README |
| No weight files (`.pt`, `.safetensors`, `.bin`, …), no file > 25 MB | Weights go to Hugging Face |
| No API keys or tokens, including in cell outputs | A key pushed once is public to everyone with access, forever. If the check finds one: **revoke the key first**, then remove it |

Run the check yourself: `python experiments/check_experiments.py`

Not checked, but expected:
- Record the seed and library versions (`pip freeze | grep torch`) so the run can be repeated.
- Failed and abandoned runs get a folder too. What did not work is worth knowing.
- One experiment per pull request.

## Index

Newest first. Status: ✅ complete in repo · ⚠️ code in repo, notebook/logs missing · ❌ not in repo.

| Date | Experiment | Status | Where | Weights |
|---|---|---|---|---|
| — | Vehicle-manual knowledge base build (PDF → ChromaDB `vehicle_manuals_db`) | ❌ | Not in repo: the live assistant reads a pre-built database from Azure Files | n/a |
| — | Telugu conversational fine-tune (maya-research/IndicVault, 93,028 samples, loss 2.17 → 0.76) | ❌ | Not in repo | [tiny-llm-telugu-conv](https://huggingface.co/RishikUttejSasanala/tiny-llm-telugu-conv) |
| — | 3B ternary compression (6.4 GB → ~1.1 GB) | ⚠️ | [`compression/ternary_qat_3b.py`](../compression/ternary_qat_3b.py), [guide](../compression/README.md) | — |
| — | 3B Telugu LoRA fine-tune | ⚠️ | [`compression/finetune_telugu_3b.py`](../compression/finetune_telugu_3b.py) | — |
| — | Rung 9: Telugu GPT from scratch, 25M (ai4bharat/samanantar) | ⚠️ | [`research/telugu/`](../research/telugu/), [card](../docs/model-cards/tiny-llm-telugu.md) | [tiny-llm-telugu](https://huggingface.co/RishikUttejSasanala/tiny-llm-telugu) |
| — | Rungs 1–8: scaling ladder, 984 → 3.07B (one repeated sentence) | ⚠️ | [`research/scaling/`](../research/scaling/), [cards](../docs/model-cards/); check rungs 5–8 with `test_tiny_llm_big.py` | Rungs 1–6 in repo (Git LFS); [3B](https://huggingface.co/RishikUttejSasanala/tiny-llm-3b), [3.07B](https://huggingface.co/RishikUttejSasanala/tiny-llm-5b) |

**Recovering old work:** if you still have one of these notebooks in Colab / Google Drive, push it as a new experiment folder (dated when the run happened), link it from the row above, and update the status.
