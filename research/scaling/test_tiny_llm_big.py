# test_tiny_llm_big.py — reload and check the billion-scale checkpoints (rungs 5–8).
#
#   python test_tiny_llm_big.py 1b            # tiny_llm_1b.pt  (Git LFS: git lfs pull)
#   python test_tiny_llm_big.py 2b            # tiny_llm_2b.pt  (Git LFS)
#   python test_tiny_llm_big.py 3b            # tiny_llm_3b.pt  (Hugging Face, downloaded if missing)
#   python test_tiny_llm_big.py 5b            # tiny_llm_5b.pt  (Hugging Face; 3.07B parameters)
#   python test_tiny_llm_big.py 3b --ckpt /content/drive/MyDrive/tiny_llm_3b.pt
#
# Checks: the config rebuilds the exact parameter count the training script reported, every
# weight loads, the loss on the training sentence is finite, and generation runs.
# Memory: the model is built without weights and filled straight from the memory-mapped file,
# then run in bf16 on a GPU (3B ≈ 6 GB of VRAM; Colab T4 or better). CPU works but is slow.
import argparse, math, os, sys
import torch, torch.nn as nn
from torch.nn import functional as F

SIZES = {   # rung: (checkpoint file, parameters reported by the training run, Hugging Face repo)
    "1b": ("tiny_llm_1b.pt", 998_529_040,   None),
    "2b": ("tiny_llm_2b.pt", 2_006_267_232, None),
    "3b": ("tiny_llm_3b.pt", 2_999_532_432, "RishikUttejSasanala/tiny-llm-3b"),
    "5b": ("tiny_llm_5b.pt", 3_072_828_000, "RishikUttejSasanala/tiny-llm-5b"),
}
# Downloads are pinned to a commit, so a changed repo cannot swap the weights under the same name.
HUB_REVISIONS = {
    "RishikUttejSasanala/tiny-llm-3b": "14b1c07094bd3bb31d311195c973ddd6d0129f9f",
    "RishikUttejSasanala/tiny-llm-5b": "86463d931972d180bc40617291545b24d2d5d03a",
}
TRAIN_TEXT = "to be or not to be that is the question " * 200   # the corpus every scaling rung used
SEEDS = ["to be", "that i", "questi", "be or "]

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True, bias=False)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4*n_embd, bias=False), nn.GELU(),
                                 nn.Linear(4*n_embd, n_embd, bias=False))
    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):   # same module names as the training scripts, so state_dict keys match
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok.weight   # weight tying
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for b in self.blocks: x = b(x)
        return self.head(self.ln_f(x))
    @torch.no_grad()
    def generate(self, idx, n):
        for _ in range(n):
            probs = F.softmax(self(idx[:, -self.block_size:])[:, -1].float(), dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

def find_checkpoint(rung, path):
    filename, _, repo = SIZES[rung]
    path = path or filename
    if os.path.isfile(path):
        if os.path.getsize(path) < 1024:   # a Git LFS pointer, not the weights
            sys.exit(f"{path} is a Git LFS pointer. Run: git lfs pull --include='research/scaling/{filename}'")
        return path
    if repo is None:
        sys.exit(f"{path} not found. It is tracked with Git LFS: git lfs pull --include='research/scaling/{filename}'")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit(f"{path} not found. pip install huggingface_hub, or download it from https://huggingface.co/{repo}")
    print(f"downloading {filename} from https://huggingface.co/{repo} ...")
    return hf_hub_download(repo, filename, revision=HUB_REVISIONS[repo])

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rung", choices=SIZES)
    ap.add_argument("--ckpt", help="checkpoint path (default: the rung's file here, else Hugging Face)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=60, help="characters to generate per seed")
    args = ap.parse_args(argv)

    torch.manual_seed(1337)
    path = find_checkpoint(args.rung, args.ckpt)
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg, stoi = ckpt["config"], ckpt["stoi"]
    itos = {i: c for c, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join(itos[i] for i in l)

    with torch.device("meta"):   # no memory used until the weights are assigned
        model = TinyGPT(len(stoi), **cfg)
    params = sum(p.numel() for p in model.parameters())
    expected = SIZES[args.rung][1]
    print(f"rung={args.rung} config={cfg} vocab={len(stoi)} parameters={params:,}")
    if params != expected:
        sys.exit(f"FAIL: config gives {params:,} parameters, the training run reported {expected:,}")

    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    model.head.weight = model.tok.weight   # re-tie: assign=True replaced the shared parameter
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = model.to(device=args.device, dtype=dtype).eval()
    print(f"loaded {path} | stored as {ckpt.get('dtype', 'float32')} | running {dtype} on {args.device}")

    data = torch.tensor(encode(TRAIN_TEXT), dtype=torch.long)
    T = cfg["block_size"]
    x = torch.stack([data[i:i+T] for i in range(0, 4*T, T)]).to(args.device)
    y = torch.stack([data[i+1:i+T+1] for i in range(0, 4*T, T)]).to(args.device)
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1)).item()
    print(f"loss on the training sentence: {loss:.4f}")
    if not math.isfinite(loss):
        sys.exit("FAIL: loss is not finite (corrupt or mismatched weights)")

    for s in SEEDS:
        start = torch.tensor([encode(s)], dtype=torch.long, device=args.device)
        print(f"SEED='{s}'  ->  {decode(model.generate(start, args.tokens)[0].tolist())}")
    print("PASS")

if __name__ == "__main__":
    main()
