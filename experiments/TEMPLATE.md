# <Experiment name, e.g. tiny-llm-500m>

> Copy this file to `experiments/YYYY-MM-short-name/README.md` and fill in every section.
> The sections starting with `##` are required: the pull-request check fails without them.
> Write "n/a" or "unknown" rather than deleting a section.

| | |
|---|---|
| **Who** | Name(s) |
| **When** | YYYY-MM-DD → YYYY-MM-DD |
| **Status** | running · finished · failed · abandoned |
| **Notebook** | `notebook.ipynb` (or Colab link) |

## Goal
What question this run answers, in one or two sentences.
Example: "Can a 500M model train on a Colab T4 with bf16 and gradient checkpointing?"

## Data
- Dataset: name and version/split (e.g. `ai4bharat/samanantar`, `te`, first 1M lines), or the inline text
- Size: number of samples / tokens
- Pre-processing: tokenizer, cleaning, filtering
- Do **not** commit the dataset; link it.

## Setup
- Model: parameters, `n_layer`, `n_embd`, `n_head`, `block_size`, vocabulary
- Training: optimizer, learning rate, batch size, steps / epochs, precision (fp32 / bf16), tricks (gradient checkpointing, LoRA, …)
- Hardware: e.g. Colab Pro A100-80GB, Jetson Orin Nano Super
- Software: `torch` version, other key libraries (`pip freeze | grep -E "torch|transformers|peft"`)
- Seed: e.g. `1337`
- Time: wall-clock hours

## Result
- Loss: start → best (step) → final
- Sample output (copy a few lines)
- What worked, what did not, and why you think so
- Failed attempts count too: write down what broke (e.g. out-of-memory at batch 16) and what fixed it

## Weights
- Hugging Face link, or "not saved"
- Size on disk and format (fp32 / bf16 / 4-bit)

## Next steps
What the next run should try.
