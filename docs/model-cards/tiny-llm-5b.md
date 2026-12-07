# Model Card: tiny-llm-5b (Rung 8 MAX — Colab Pro A100-80GB)

> **Name note:** "5b" in the file, card and Hugging Face names is historical. This model has **3.07B** parameters.

## Architecture
- Parameters: 3,072,828,000
- n_embd: 4000 | n_layer: 16 | n_head: 32
- block_size: 128 | vocab: 13 | weight tying: yes

## Training
- Optimizer: AdamW lr=3e-5 | Steps: 5000 | Batch: 4
- Precision: bf16 AMP + gradient checkpointing + grad clipping
- Hardware: Google Colab Pro A100-SXM4-80GB (85GB VRAM)
- This is the maximum parameter count achievable on this hardware

## Results
- Initial loss: 2243.88
- Best loss (step 2500): 0.0977
- Final loss (step 4500): 0.2073
- Sample: "to be that is the question to be or not to be that is the question to be or not to be"

## Checkpoint
6.15GB checkpoint on HuggingFace:
https://huggingface.co/RishikUttejSasanala/tiny-llm-5b

## Files (this repo)
- research/scaling/tiny_llm_5b.py — training script
- research/scaling/test_tiny_llm_big.py — load-and-generate check (`python test_tiny_llm_big.py 5b`)
- docs/model-cards/tiny-llm-5b.md — this file

## Verify
```bash
cd research/scaling && python test_tiny_llm_big.py 5b
```
Rebuilds the model from the checkpoint config, checks the parameter count, loads every weight, prints the loss on the training sentence and four sample generations. Checkpoint: downloaded from Hugging Face automatically if not present (`pip install huggingface_hub`). Needs ~6 GB of GPU memory in bf16 (CPU works, slowly).
