"""
25_conv_ablation.py — Does the Navier-Stokes sublayer add anything over a plain
causal convolution?  And did the old future-leak inflate FluidLM's numbers?

Variants (all: token+pos embedding -> N x [mixer + MLP] -> LM head, char-level):
  fluid_prefix  FluidLayer, strictly causal pressure norm   (the fixed library)
  fluid_global  FluidLayer, legacy whole-sequence std       (LEAKS, slightly)
  fluid_spectral  periodic-FFT pressure as in exp07-20      (LEAKS, strongly)
  conv         depthwise causal conv (kernel k) instead of the NS sublayer
  gpt           causal self-attention (reference)

Metrics (validation split)
  val_ppl_all   standard teacher-forced PPL over every position
  val_ppl_last  PPL of the LAST position of each random window only.  The last
                position has no future tokens inside its window, so this number
                is leak-free by construction for every variant.
  leak          max |change| of earlier logits when the last char is altered
                (0 = causal)

A leaky model shows val_ppl_all clearly below what val_ppl_last predicts for
non-leaky models; compare the all/last ratio across variants.

Small-scale by design (TinyShakespeare, char-level, GTX 1650 friendly).
Results do NOT transfer automatically to BPE / billion-token scale.

Usage:
  python experiments/25_conv_ablation.py --seeds 42 43
  python experiments/25_conv_ablation.py --steps 200 --seeds 1 --cpu   # smoke test
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fluidlm import FluidLayer, divergence, solve_poisson  # noqa: E402

VARIANTS = ("fluid_prefix", "fluid_global", "fluid_spectral", "conv", "gpt")


# ── Data ─────────────────────────────────────────────────────────────────────

def load_text(path: Path):
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    cut = int(0.9 * len(ids))
    return ids[:cut], ids[cut:], len(chars)


def sample_batch(data, batch, seq_len, gen, device):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


# ── Mixers (each maps [B, L, D] -> [B, L, D], residual added by the block) ───

class SpectralLeakLayer(FluidLayer):
    """
    Reproduces the pressure used by experiments 07-20: causal advection, but
    the Poisson solve is a periodic FFT over the WHOLE sequence, so p[i]
    depends on tokens > i.  Kept only to measure how much that leak mattered.
    """

    def _pressure(self, adv):
        p = solve_poisson(-divergence(adv, causal=True), alpha=self.alpha)
        return p / (p.detach().std(dim=1, keepdim=True).clamp(min=0.5) + 1e-6)


class NSMixer(nn.Module):
    """FluidLayer's NS sublayer only; its own MLP is bypassed via the Block."""

    def __init__(self, d, pressure_norm):
        super().__init__()
        if pressure_norm == "spectral":
            self.layer = SpectralLeakLayer(d, integrator="euler", causal=True)
        else:
            self.layer = FluidLayer(d, integrator="euler", causal=True,
                                    pressure_norm=pressure_norm)
        # The Block supplies the MLP; drop the layer's own so it is neither
        # unused nor counted in the parameter comparison.
        del self.layer.mlp, self.layer.norm2

    def forward(self, x):
        u1 = self.layer.norm1(x)
        return self.layer._euler(u1, self.layer.dt) - u1     # dt * F(u1)


class ConvMixer(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.k = k
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k, groups=d)             # depthwise

    def forward(self, x):
        h = self.norm(x).transpose(1, 2)                     # [B, D, L]
        h = F.pad(h, (self.k - 1, 0))                        # left-pad => causal
        return self.conv(h).transpose(1, 2)


class AttnMixer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, L, 3, self.h, D // self.h).unbind(2)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    def __init__(self, mixer, d):
        super().__init__()
        self.mixer = mixer
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.mixer(x)
        return x + self.mlp(self.norm2(x))


class CharLM(nn.Module):
    def __init__(self, variant, vocab, d, n_layers, seq_len, conv_k):
        super().__init__()

        def mixer():
            if variant == "fluid_prefix":
                return NSMixer(d, "prefix")
            if variant == "fluid_global":
                return NSMixer(d, "global")
            if variant == "fluid_spectral":
                return NSMixer(d, "spectral")
            if variant == "conv":
                return ConvMixer(d, conv_k)
            return AttnMixer(d, max(1, d // 64))

        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.blocks = nn.ModuleList([Block(mixer(), d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


# ── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, data, seq_len, device, n_batches=50, batch=64):
    """Returns (ppl over all positions, leak-free ppl of the last position)."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)                # same windows for every model
    all_nll, last_nll = 0.0, 0.0
    for _ in range(n_batches):
        x, y = sample_batch(data, batch, seq_len, gen, device)
        nll = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")  # [B, L]
        all_nll += nll.mean().item()
        last_nll += nll[:, -1].mean().item()
    model.train()
    return math.exp(all_nll / n_batches), math.exp(last_nll / n_batches)


@torch.no_grad()
def causal_leak(model, data, seq_len, device):
    model.eval()
    x, _ = sample_batch(data, 16, seq_len, torch.Generator().manual_seed(7), device)
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % (int(x.max()) + 1)
    leak = (model(x2)[:, :-1] - model(x)[:, :-1]).abs().max().item()
    model.train()
    return leak


# ── Training ─────────────────────────────────────────────────────────────────

def run(variant, seed, args, train, val, vocab, device):
    torch.manual_seed(seed)
    model = CharLM(variant, vocab, args.d_model, args.n_layers, args.seq_len,
                   args.conv_k).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    warmup = max(1, args.steps // 20)

    def lr_at(s):
        if s < warmup:
            return args.lr * (s + 1) / warmup
        t = (s - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = sample_batch(train, args.batch, args.seq_len, gen, device)
        loss = F.cross_entropy(model(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"  [{variant} s{seed}] step {step + 1}/{args.steps}  loss {loss.item():.3f}",
                  flush=True)

    val_all, val_last = evaluate(model, val, args.seq_len, device)
    tr_all, _ = evaluate(model, train, args.seq_len, device)
    res = dict(variant=variant, seed=seed, params=n_params,
               train_ppl=tr_all, val_ppl_all=val_all, val_ppl_last=val_last,
               all_over_last=val_all / val_last,
               leak=causal_leak(model, val, args.seq_len, device),
               seconds=time.time() - t0)
    print(f"  => {variant} s{seed}: val_all {val_all:.3f}  val_last {val_last:.3f}  "
          f"leak {res['leak']:.1e}  params {n_params / 1e6:.2f}M  {res['seconds']:.0f}s", flush=True)
    return res


def summarize(results):
    print("\n{:<14}{:>9}{:>12}{:>13}{:>11}{:>10}".format(
        "variant", "params", "val_all", "val_last", "all/last", "leak"))
    for v in VARIANTS:
        rs = [r for r in results if r["variant"] == v]
        if not rs:
            continue
        mean = lambda k: sum(r[k] for r in rs) / len(rs)
        print("{:<14}{:>8.2f}M{:>12.3f}{:>13.3f}{:>11.3f}{:>10.1e}".format(
            v, rs[0]["params"] / 1e6, mean("val_ppl_all"), mean("val_ppl_last"),
            mean("all_over_last"), max(r["leak"] for r in rs)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--d_model", type=int, default=192)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--conv_k", type=int, default=3,
                   help="3 matches the NS sublayer's ~2-token causal stencil")
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--data", default=str(ROOT / "data" / "shakespeare.txt"))
    p.add_argument("--out", default=str(ROOT / "results" / "25_conv_ablation.json"))
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    train, val, vocab = load_text(Path(args.data))
    print(f"[data] {len(train)} train / {len(val)} val chars, vocab {vocab}, device {device}")

    results = []
    for seed in args.seeds:
        for variant in args.variants:
            results.append(run(variant, seed, args, train, val, vocab, device))
    summarize(results)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
