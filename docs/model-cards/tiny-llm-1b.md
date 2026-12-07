# Model Card: tiny-llm-1b (Rung 5 — Colab Pro A100-80GB)

## Architecture
- Parameters: ~998,529,040
- n_embd: 1520 | n_layer: 36 | n_head: 16
- block_size: 128 | vocab: 13 | weight tying: yes

## Training
- Optimizer: AdamW lr=2e-4 | Steps: 5000 | Batch: 8
- Precision: bf16 AMP + gradient checkpointing + grad clipping (1.0)
- Hardware: Google Colab Pro A100-SXM4-80GB
- Corpus: "to be or not to be that is the question " x200

## Results
- Not recorded at training time (Colab output lost). Run the Verify step below for the current loss and samples.

## Verify
```bash
cd research/scaling && python test_tiny_llm_big.py 1b
```
Rebuilds the model from the checkpoint config, checks the parameter count, loads every weight, prints the loss on the training sentence and four sample generations. Checkpoint: Git LFS: `git lfs pull --include='research/scaling/tiny_llm_1b.pt'`. Needs ~2 GB of GPU memory in bf16 (CPU works, slowly).
