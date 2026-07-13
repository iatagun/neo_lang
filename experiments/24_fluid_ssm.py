# ============================================================
# experiments/24_fluid_ssm.py
#
# RQ9: Selective SSM mixing FluidLM'nin fixed-kernel sorununu
#      çözer mi? Content-dependent gating PPL farkını kapatır mı?
#
# Önceki sonuçlar:
#   exp21  FluidLM-S   (d=768, fixed FFT)   63.66 PPL @1B
#   exp22  FluidLM-S   (d=896, fixed FFT)   59.98 PPL @1B
#   exp21  GPT-S       (d=768)              45.80 PPL @1B
#
# Bu deney:
#   FluidSSM-S (d=768, selective SSM) — input-dependent mixing
#   Aynı 1B token, WSD schedule, seed=42, OpenWebText
#
# Mimari değişiklik:
#   exp22: kernel[1024] fixed → her input için AYNI mixing
#   exp24: A, B, C = f(input) → her pozisyon için FARKLI mixing
#          (Mamba-style selective state space model)
#
# Training:  Kogge-Stone parallel scan  — O(L log L)  [L=1024, 10 adım]
# Inference: recurrent step h[n] = A·h[n-1] + B·x[n] — O(n_ssm) per token
#
# Kullanım:
#   python experiments/24_fluid_ssm.py
#   python experiments/24_fluid_ssm.py --quick          # 100M debug
#   python experiments/24_fluid_ssm.py --d_model 896    # param-matched
#   python experiments/24_fluid_ssm.py --drive          # Colab: Drive'a kalıcı kaydet
#
# Colab session koparsa: aynı komutu --drive ile tekrar çalıştırın —
# checkpoint Drive'da bulunursa otomatik kaldığı adımdan devam eder.
#
# Çıktı:
#   results/24_fluid_ssm.json
#   checkpoints/24_fluid_ssm_S_best.pt
# ============================================================

import sys, os, math, time, json, argparse, random
from contextlib import nullcontext
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ─────────────────────────────────────────────────────────────────────────────
# Argümanlar
# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--tokens",       type=float, default=1e9)
parser.add_argument("--quick",        action="store_true",
                    help="100M token, hızlı debug")
parser.add_argument("--d_model",      type=int,   default=768)
parser.add_argument("--n_layers",     type=int,   default=12)
parser.add_argument("--n_ssm",        type=int,   default=64,
                    help="SSM pole sayısı (hidden dim)")
parser.add_argument("--seq_len",      type=int,   default=1024)
parser.add_argument("--mlp_ratio",    type=int,   default=4)
parser.add_argument("--batch_size",   type=int,   default=32)
parser.add_argument("--grad_accum",   type=int,   default=15)
parser.add_argument("--lr",           type=float, default=3e-4)
parser.add_argument("--min_lr",       type=float, default=3e-5)
parser.add_argument("--warmup_frac",  type=float, default=0.01)
parser.add_argument("--decay_frac",   type=float, default=0.20)
parser.add_argument("--weight_decay", type=float, default=0.1)
parser.add_argument("--grad_clip",    type=float, default=1.0)
parser.add_argument("--seed",         type=int,   default=42)
parser.add_argument("--log_every",    type=int,   default=100)
parser.add_argument("--eval_every",   type=int,   default=500)
parser.add_argument("--eval_steps",   type=int,   default=100)
parser.add_argument("--save_every",   type=int,   default=500)
parser.add_argument("--out_dir",      default=None)
parser.add_argument("--ckpt_dir",     default=None)
parser.add_argument("--drive",        action="store_true",
                    help="Colab: results/checkpoints Google Drive'a kaydedilir "
                         "(session kopsa da ilerleme kalıcı olur)")
# Referans sonuçlar
parser.add_argument("--gpt_ref_ppl",   type=float, default=45.8010)
parser.add_argument("--fft_ref_ppl",   type=float, default=63.6600,
                    help="exp21 FluidLM-S (d=768, fixed FFT) best PPL")
parser.add_argument("--fft22_ref_ppl", type=float, default=59.9786,
                    help="exp22 FluidLM-S-matched (d=896, fixed FFT) best PPL")
args, _unknown = parser.parse_known_args()

if args.quick:
    args.tokens     = 100e6
    args.log_every  = 50
    args.eval_every = 200
    args.save_every = 200

torch.manual_seed(args.seed)
random.seed(args.seed)

device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    print("[UYARI] CUDA bulunamadı, CPU'da çalışıyor — 1B token eğitimi CPU'da "
          "günler/haftalar sürer. Colab'da Runtime > Change runtime type > "
          "GPU (T4/A100) seçip yeniden başlatın.")
USE_BF16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
DTYPE    = torch.bfloat16 if USE_BF16 else torch.float32
AUTOCAST = nullcontext() if DTYPE == torch.float32 else \
           torch.amp.autocast(device_type="cuda", dtype=DTYPE)

gpu_name = torch.cuda.get_device_properties(0).name if device.type == "cuda" else "CPU"
print(f"[Device] {gpu_name}  dtype={DTYPE}")
print(f"[Config] d={args.d_model}  n_ssm={args.n_ssm}  L={args.n_layers}  "
      f"seq={args.seq_len}  batch={args.batch_size}×{args.grad_accum}"
      f"={args.batch_size*args.grad_accum*args.seq_len/1000:.0f}K eff  "
      f"tokens={args.tokens/1e9:.1f}B")

# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer + Veri
# ─────────────────────────────────────────────────────────────────────────────

try:
    import tiktoken
    ENC    = tiktoken.get_encoding("gpt2")
    VOCAB  = ENC.n_vocab
    encode = lambda t: ENC.encode_ordinary(t)
    print(f"[Tokenizer] tiktoken gpt2  vocab={VOCAB}")
except ImportError:
    raise SystemExit("tiktoken gerekli: pip install tiktoken")


class TokenStream:
    EOS_ID = 50256

    def __init__(self, split: str):
        self.buffer: List[int] = []
        self._split = split
        self._load(split)

    def _load(self, split: str):
        try:
            from datasets import load_dataset
            ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
            ds = ds.shuffle(seed=42, buffer_size=10_000)
            ds = ds.skip(990_000) if split == "val" else ds.take(990_000)
            self._stream = iter(ds)
        except Exception as e:
            raise SystemExit(f"OpenWebText yüklenemedi: {e}")

    def _fill(self, n: int):
        while len(self.buffer) < n:
            try:
                self.buffer.extend(encode(next(self._stream)["text"]))
                self.buffer.append(self.EOS_ID)
            except StopIteration:
                self._load(self._split)

    def get_batch(self, B: int, T: int):
        need = (T + 1) * B
        self._fill(need)
        chunk = self.buffer[:need]
        self.buffer = self.buffer[need:]
        t = torch.tensor(chunk, dtype=torch.long).view(B, T + 1)
        return t[:, :-1].to(device), t[:, 1:].to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Kogge-Stone Parallel Scan
# ─────────────────────────────────────────────────────────────────────────────

def selective_scan(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Causal linear recurrence: h[t] = A[t] * h[t-1] + b[t],  h[-1] = 0

    Kogge-Stone inclusive prefix scan — O(L log2 L) tensor ops, log2(L) steps.
    Association: (a1, b1) ⊕ (a2, b2) = (a2*a1, a2*b1 + b2)
    After scan, b[t] contains h[t].

    Implemented with torch.cat (no in-place ops) for autograd compatibility.

    Args:
        A : [B, L, N]  complex — per-position transition scalars (|A[t]| < 1)
        b : [B, L, N]  complex — per-position input terms
    Returns:
        h : [B, L, N]  complex — recurrent states
    """
    _Bd, L, _N = A.shape

    # Pad to power of 2 for clean scan
    orig_L = L
    pow2   = 1 << math.ceil(math.log2(max(L, 2)))
    if pow2 > L:
        pad = pow2 - L
        A = F.pad(A, (0, 0, 0, pad))   # [B, pow2, N]
        b = F.pad(b, (0, 0, 0, pad))

    n_steps = int(math.log2(pow2))
    for d in range(n_steps):
        stride = 1 << d                             # 1, 2, 4, ..., pow2/2
        # Tail positions [stride:] update; head positions [0:stride] unchanged
        b_tail = A[:, stride:] * b[:, :-stride] + b[:, stride:]   # [B, pow2-stride, N]
        A_tail = A[:, stride:] * A[:, :-stride]

        # Build new tensors via cat — no in-place, autograd-safe
        b = torch.cat([b[:, :stride], b_tail], dim=1)
        A = torch.cat([A[:, :stride], A_tail], dim=1)

    return b[:, :orig_L]   # h[t]


# ─────────────────────────────────────────────────────────────────────────────
# FluidLayerSSM — selective state space mixing
# ─────────────────────────────────────────────────────────────────────────────

class FluidLayerSSM(nn.Module):
    """
    Selective SSM mixing layer.

    Training  (parallel): Kogge-Stone scan — O(L log L)
    Inference (recurrent): h = A*h + B*x,  y = C·h — O(n_ssm) per token

    Key difference vs FluidLayerFFTAdv (exp21/22):
      exp21/22: kernel[1024] fixed → same mixing for every input token
      exp24   : A, B, C = f(x_n) → different mixing per position (selective)
    """
    def __init__(self, d_model: int, n_ssm: int = 64, mlp_ratio: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_ssm   = n_ssm

        # ── SSM poles (fixed, stability guaranteed via exp) ──────────────────
        # A_k = exp((-exp(log_lam_k) + i*omega_k) * dt_k)  → |A_k| < 1
        self.log_lam = nn.Parameter(torch.rand(n_ssm) * 0.5 + 0.5)   # decay
        self.omega   = nn.Parameter(torch.randn(n_ssm) * math.pi)     # freq

        # ── Input-dependent projections (the "selective" part) ────────────────
        # dt: per-position discretization step → modulates how fast state evolves
        self.W_dt    = nn.Linear(d_model, n_ssm, bias=True)
        nn.init.zeros_(self.W_dt.weight)
        nn.init.uniform_(self.W_dt.bias, -4.0, -1.0)     # softplus → (0.02, 0.31)

        # B: input → state (how much of x goes into state)
        self.W_b     = nn.Linear(d_model, n_ssm, bias=False)
        nn.init.normal_(self.W_b.weight, std=0.02)

        # C: state → output (what we "read" from state)
        self.W_c     = nn.Linear(d_model, n_ssm, bias=False)
        nn.init.normal_(self.W_c.weight, std=0.02)

        # Output: maps n_ssm back to d_model
        self.W_out   = nn.Linear(n_ssm, d_model, bias=False)
        nn.init.normal_(self.W_out.weight, std=0.02 / math.sqrt(2))

        # ── Input projection for SSM input signal ─────────────────────────────
        # Project d_model → n_ssm for the "u" fed into SSM
        self.W_in    = nn.Linear(d_model, n_ssm, bias=False)
        nn.init.normal_(self.W_in.weight, std=0.02)

        # ── MLP sub-layer ──────────────────────────────────────────────────────
        hidden = d_model * mlp_ratio
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(),
            nn.Linear(hidden, d_model)
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02 / math.sqrt(2))

    def _poles(self, dt: torch.Tensor) -> torch.Tensor:
        """
        Compute per-position discrete poles.
        dt    : [B, L, n_ssm]  real, positive
        Returns A_bar: [B, L, n_ssm]  complex, |A_bar| < 1
        """
        # Continuous-time poles: A_ct = -exp(log_lam) + i*omega  [n_ssm]
        A_ct = (-self.log_lam.exp() + 1j * self.omega).to(dt.device)
        # Broadcast: A_bar[b,t,k] = exp(A_ct[k] * dt[b,t,k])
        return torch.exp(A_ct.unsqueeze(0).unsqueeze(0) * dt.to(torch.complex64))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        u : [B, L, d_model]
        Returns: [B, L, d_model]
        """
        x = self.norm1(u)

        # Input-dependent parameters (the "selective" mechanism)
        dt    = F.softplus(self.W_dt(x)) + 1e-3          # [B, L, n_ssm] > 0
        B_n   = self.W_b(x)                               # [B, L, n_ssm]
        C_n   = self.W_c(x)                               # [B, L, n_ssm]

        # SSM input signal (projected input)
        u_in  = self.W_in(x)                              # [B, L, n_ssm]

        # Per-position poles
        A_bar = self._poles(dt)                           # [B, L, n_ssm] complex

        # SSM input term: b[t] = B[t] * u[t]
        b_in  = (B_n * u_in).to(torch.complex64)          # [B, L, n_ssm] complex

        # Causal parallel scan: h[t] = A[t]*h[t-1] + b[t]
        h     = selective_scan(A_bar, b_in)               # [B, L, n_ssm] complex

        # Selective readout: gate h with C, then project to d_model
        y          = C_n * h.real                         # [B, L, n_ssm]
        mixing_out = self.W_out(y)                        # [B, L, d_model]
        u = u + mixing_out
        u = u + self.mlp(self.norm2(u))
        return u

    def init_state(self, batch: int) -> torch.Tensor:
        """Zero SSM state for recurrent inference: [batch, n_ssm] complex."""
        return torch.zeros(batch, self.n_ssm,
                           dtype=torch.complex64, device=self.log_lam.device)

    def step(self,
             u_t: torch.Tensor,
             h:   torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-token recurrent step — O(n_ssm) per token.

        u_t : [B, d_model]  single-token embedding
        h   : [B, n_ssm]    complex recurrent state
        Returns: out_t [B, d_model], h_new [B, n_ssm]
        """
        x = self.norm1(u_t)                               # [B, d_model]

        dt    = F.softplus(self.W_dt(x)) + 1e-3           # [B, n_ssm]
        B_val = self.W_b(x)                               # [B, n_ssm]
        C_val = self.W_c(x)                               # [B, n_ssm]
        u_in  = self.W_in(x)                              # [B, n_ssm]

        # Per-token poles
        A_ct  = (-self.log_lam.exp() + 1j * self.omega).to(dt.device)
        A_bar = torch.exp(A_ct.unsqueeze(0) * dt.to(torch.complex64))  # [B, n_ssm]

        # Recurrent update
        b_in  = (B_val * u_in).to(torch.complex64)        # [B, n_ssm]
        h_new = A_bar * h + b_in                          # [B, n_ssm]

        # Selective readout: gate state with C, project to d_model
        mixing_t = self.W_out(C_val * h_new.real)         # [B, d_model]

        out_t = u_t + mixing_t
        out_t = out_t + self.mlp(self.norm2(out_t))
        return out_t, h_new

    def profile(self) -> dict:
        """Pole statistics for logging."""
        with torch.no_grad():
            decay = self.log_lam.exp()
            return {
                "decay_mean":  decay.mean().item(),
                "decay_min":   decay.min().item(),
                "decay_max":   decay.max().item(),
                "omega_std":   self.omega.std().item(),
            }


# ─────────────────────────────────────────────────────────────────────────────
# FluidSSM-S — tam model
# ─────────────────────────────────────────────────────────────────────────────

class FluidSSM_S(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int,
                 n_ssm: int = 64, seq_len: int = 1024, mlp_ratio: int = 4):
        super().__init__()
        self.seq_len = seq_len
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop    = nn.Dropout(0.0)
        self.layers  = nn.ModuleList([
            FluidLayerSSM(d_model, n_ssm, mlp_ratio)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight   # weight tying

        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos  = torch.arange(T, device=x.device)
        u    = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        for layer in self.layers:
            u = layer(u)
        return self.head(self.norm(u))

    def init_states(self, batch: int) -> List[torch.Tensor]:
        """Initialize recurrent states for all layers."""
        return [layer.init_state(batch) for layer in self.layers]

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 100,
                 temperature: float = 1.0) -> torch.Tensor:
        """
        Autoregressive generation using recurrent SSM states.
        O(n_ssm * n_layers) per token — no KV cache needed.

        prompt_ids : [1, T_prompt]  LongTensor
        """
        self.eval()
        device = prompt_ids.device
        B      = prompt_ids.shape[0]

        # ── Prefill: process prompt through recurrent steps ──────────────────
        states = self.init_states(B)  # one complex [B, n_ssm] per layer
        T_prompt = prompt_ids.shape[1]

        # Use parallel forward for efficiency on long prompts
        with torch.amp.autocast(device_type=device.type, dtype=DTYPE,
                                 enabled=(device.type == "cuda")):
            pos    = torch.arange(T_prompt, device=device)
            u      = self.tok_emb(prompt_ids) + self.pos_emb(pos)   # [B, T, D]
            for li, layer in enumerate(self.layers):
                u = layer(u)
            # Extract recurrent state at last prompt position for each layer
            # by running recurrent scan on prompt
            for li, layer in enumerate(self.layers):
                dt_  = F.softplus(layer.W_dt(layer.norm1(u))) + 1e-3
                B_   = layer.W_b(layer.norm1(u))
                uin_ = layer.W_in(layer.norm1(u))
                A_ct = (-layer.log_lam.exp() + 1j * layer.omega).to(device)
                A_   = torch.exp(
                    A_ct.unsqueeze(0).unsqueeze(0) * dt_.to(torch.complex64))
                b_   = (B_ * uin_).to(torch.complex64)
                h    = selective_scan(A_, b_)          # [B, T, n_ssm]
                states[li] = h[:, -1, :]               # [B, n_ssm] last position

        # ── Autoregressive decode ─────────────────────────────────────────────
        generated = prompt_ids.clone()
        cur_id    = prompt_ids[:, -1:]                 # [B, 1]
        cur_pos   = T_prompt - 1

        for _ in range(max_new_tokens):
            cur_pos = min(cur_pos + 1, self.seq_len - 1)
            pos_t   = torch.tensor([cur_pos], device=device)

            with torch.amp.autocast(device_type=device.type, dtype=DTYPE,
                                     enabled=(device.type == "cuda")):
                u_t = self.tok_emb(cur_id[:, 0]) + self.pos_emb(pos_t)  # [B, D]
                new_states = []
                for li, layer in enumerate(self.layers):
                    u_t, h_new = layer.step(u_t, states[li])
                    new_states.append(h_new)
                states = new_states
                logits = self.head(self.norm(u_t))     # [B, vocab]

            if temperature != 1.0:
                logits = logits / temperature
            probs   = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # [B, 1]

            generated = torch.cat([generated, next_id], dim=1)
            cur_id    = next_id

        return generated

    def pole_summary(self) -> dict:
        return {f"layer_{i}": self.layers[i].profile()
                for i in range(self.n_layers)}


# ─────────────────────────────────────────────────────────────────────────────
# Eğitim
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, stream, steps: int) -> float:
    model.eval()
    total = 0.0
    for _ in range(steps):
        x, y = stream.get_batch(args.batch_size, args.seq_len)
        with AUTOCAST:
            logits = model(x)
            total += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            ).item()
    model.train()
    return math.exp(total / steps)


def train(name: str, model: nn.Module, token_budget: int,
          out_dir: str, ckpt_dir: str) -> dict:
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  MODEL: {name}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parametreler: {n_params / 1e6:.2f}M")
    eff_batch = args.batch_size * args.grad_accum * args.seq_len
    print(f"  Eff. batch: {eff_batch / 1e3:.0f}K tok/step")
    print(f"{sep}")

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda",
                                   enabled=(device.type == "cuda" and not USE_BF16))

    total_steps = int(token_budget) // eff_batch
    warmup      = max(100, int(total_steps * args.warmup_frac))
    decay_start = int(total_steps * (1.0 - args.decay_frac))
    print(f"  Toplam adım: {total_steps}  warmup: {warmup}  decay_start: {decay_start}")

    train_stream = TokenStream("train")
    val_stream   = TokenStream("val")

    best_ppl  = float("inf")
    best_ckpt = os.path.join(ckpt_dir, f"24_{name.replace('-','_')}_best.pt")
    history   = []
    t0        = time.time()
    accum_loss      = 0.0
    steps_since_log = 0
    resume_step     = 0

    # ── Resume: mevcut checkpoint varsa yükle (Colab session kopmasına karşı) ──
    if os.path.exists(best_ckpt):
        print(f"  [Resume] {best_ckpt} bulundu, yükleniyor...")
        resume_ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(resume_ckpt["model_state"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        resume_step = resume_ckpt.get("step", 0) + 1
        best_ppl    = resume_ckpt.get("val_ppl", float("inf"))
        print(f"  [Resume] step={resume_step}/{total_steps}  "
              f"tok={resume_step*eff_batch/1e9:.2f}B  best_ppl={best_ppl:.4f}")
        skip_batches = resume_step * args.grad_accum
        print(f"  [Resume] veri akışı {skip_batches:,} micro-batch ileri sarılıyor...")
        for _ in range(skip_batches):
            train_stream.get_batch(args.batch_size, args.seq_len)

    optimizer.zero_grad(set_to_none=True)

    for step in range(resume_step, total_steps):
        # WSD schedule
        if step < warmup:
            lr = args.lr * (step + 1) / max(1, warmup)
        elif step < decay_start:
            lr = args.lr
        else:
            prog = (step - decay_start) / max(1, total_steps - decay_start)
            lr   = args.min_lr + 0.5 * (args.lr - args.min_lr) * (
                1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        for micro in range(args.grad_accum):
            x, y = train_stream.get_batch(args.batch_size, args.seq_len)
            with AUTOCAST:
                logits = model(x)
                loss   = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                ) / args.grad_accum
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        steps_since_log += 1

        if step % args.log_every == 0:
            elapsed   = time.time() - t0
            tput      = (step + 1) * eff_batch / max(1.0, elapsed)
            tok_B     = (step + 1) * eff_batch / 1e9
            avg_loss  = accum_loss / max(1, steps_since_log)
            print(
                f"  {name}  step={step:5d}/{total_steps}"
                f"  tok={tok_B:.2f}B"
                f"  loss={avg_loss:.3f}"
                f"  lr={lr:.2e}"
                f"  tput={tput/1e3:.0f}K tok/s"
                f"  t={elapsed/60:.0f}m",
                flush=True
            )
            accum_loss = 0.0
            steps_since_log = 0

        if step % args.eval_every == 0 or step == total_steps - 1:
            val_ppl = evaluate(model, val_stream, args.eval_steps)
            elapsed = time.time() - t0
            tok_B   = (step + 1) * eff_batch / 1e9
            history.append({"step": step, "tok_B": round(tok_B, 3), "val_ppl": val_ppl})

            improved = ""
            if val_ppl < best_ppl:
                best_ppl = val_ppl
                improved = "  ← BEST"
                torch.save({
                    "step": step, "val_ppl": val_ppl,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "args": vars(args),
                    "model_type": "fluid_ssm",
                    "cfg": {
                        "vocab_size": VOCAB,
                        "d_model":   args.d_model,
                        "n_layers":  args.n_layers,
                        "n_ssm":     args.n_ssm,
                        "seq_len":   args.seq_len,
                        "mlp_ratio": args.mlp_ratio,
                    },
                }, best_ckpt)

            print(
                f"  *** {name}  step={step}/{total_steps}"
                f"  tok={tok_B:.2f}B"
                f"  val_ppl={val_ppl:.4f}"
                f"  best={best_ppl:.4f}"
                f"  t={elapsed/60:.0f}m{improved} ***",
                flush=True
            )

    # Pole profil
    pole_info = model.pole_summary()
    print(f"\n  [Pole Profil — {name}]")
    for li, prof in pole_info.items():
        print(f"    {li}: decay_mean={prof['decay_mean']:.4f}"
              f"  decay_min={prof['decay_min']:.4f}"
              f"  omega_std={prof['omega_std']:.4f}")

    print(f"\n  [{name}] Eğitim bitti. Best PPL: {best_ppl:.4f}  ckpt: {best_ckpt}")
    return {
        "name":         name,
        "n_params":     n_params,
        "best_val_ppl": best_ppl,
        "history":      history,
        "poles":        pole_info,
        "token_budget": int(token_budget),
        "ckpt":         best_ckpt,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Ana Akış
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT  = os.path.dirname(SCRIPT_DIR)

    if args.drive:
        DRIVE_ROOT = "/content/drive/MyDrive"
        if not os.path.isdir(DRIVE_ROOT):
            # `!python script.py` bir alt-process'te çalışır; bu context'te
            # drive.mount() ipykernel'e erişemez ve AttributeError fırlatır.
            # Bu yüzden mount'u burada değil, önce ayrı bir hücrede deneriz.
            try:
                from google.colab import drive
                drive.mount("/content/drive")
            except Exception as e:
                print(f"[Drive] Otomatik mount başarısız ({type(e).__name__}: {e})")
                print("[Drive] '!python ...' ile çalıştırıyorsanız önce ayrı bir "
                      "hücrede şunu çalıştırın:")
                print("        from google.colab import drive; drive.mount('/content/drive')")
                print("[Drive] Sonra bu scripti --drive ile tekrar başlatın.")
        if os.path.isdir(DRIVE_ROOT):
            DRIVE_DIR = os.path.join(DRIVE_ROOT, "fluidlm_ssm")
            out_dir   = args.out_dir  or os.path.join(DRIVE_DIR, "results")
            ckpt_dir  = args.ckpt_dir or os.path.join(DRIVE_DIR, "checkpoints")
            print(f"[Drive] Kalıcı depolama aktif: {DRIVE_DIR}")
        else:
            print("[Drive] Drive bağlı değil — yerel (ephemeral) dizinler kullanılacak.")
            out_dir  = args.out_dir  or os.path.join(REPO_ROOT, "results")
            ckpt_dir = args.ckpt_dir or os.path.join(REPO_ROOT, "checkpoints")
    else:
        out_dir  = args.out_dir  or os.path.join(REPO_ROOT, "results")
        ckpt_dir = args.ckpt_dir or os.path.join(REPO_ROOT, "checkpoints")

    os.makedirs(out_dir,  exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    token_budget = int(args.tokens)
    eff_batch    = args.batch_size * args.grad_accum * args.seq_len
    total_steps  = token_budget // eff_batch

    print(f"\n{'='*60}")
    print(f"  EXP 24 — FluidSSM-S: Selective State Space Mixing")
    print(f"  Mimari: input-dependent A, B, C via linear projections")
    print(f"  Training: Kogge-Stone parallel scan (log2(L) steps)")
    print(f"  Inference: recurrent O(n_ssm) per token")
    print(f"")
    print(f"  d={args.d_model}  n_ssm={args.n_ssm}  L={args.n_layers}  seq={args.seq_len}")
    print(f"  tokens={token_budget/1e9:.1f}B  steps={total_steps}")
    print(f"")
    print(f"  Referans (exp21 GPT-S)        : {args.gpt_ref_ppl:.4f} PPL")
    print(f"  Referans (exp21 FluidLM fixed): {args.fft_ref_ppl:.4f} PPL")
    print(f"  Referans (exp22 FluidLM d=896): {args.fft22_ref_ppl:.4f} PPL")
    print(f"{'='*60}")

    out_path = os.path.join(out_dir, "24_fluid_ssm.json")
    results  = []

    def save_results():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"  [Kaydedildi] {out_path}")

    # FluidSSM-S
    torch.manual_seed(args.seed)
    model = FluidSSM_S(
        vocab_size=VOCAB,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_ssm=args.n_ssm,
        seq_len=args.seq_len,
        mlp_ratio=args.mlp_ratio,
    )
    n_ssm_params = sum(p.numel() for p in model.parameters())
    print(f"\n  FluidSSM-S: {n_ssm_params/1e6:.2f}M parametre")

    res = train("fluid-ssm-S", model, token_budget, out_dir, ckpt_dir)
    results.append(res)
    save_results()

    # Referans satırları
    for ref_name, ref_ppl, ref_params in [
        ("gpt-S (exp21)",          args.gpt_ref_ppl,   124.40),
        ("fluid-fft-S (exp21)",    args.fft_ref_ppl,    97.87),
        ("fluid-fft-S-matched (exp22)", args.fft22_ref_ppl, 125.54),
    ]:
        results.append({
            "name":         ref_name,
            "n_params":     ref_params * 1e6,
            "best_val_ppl": ref_ppl,
            "history":      [],
            "token_budget": int(1e9),
            "note":         "reference result",
        })
    save_results()

    # ── Özet tablosu ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  EXP 24 SONUÇLARI — Selective SSM vs Fixed FFT vs GPT-S")
    print(f"{'='*65}")
    print(f"  {'Model':<35} {'Params':>8}  {'Best PPL':>10}  {'vs GPT-S':>10}")
    print(f"  {'-'*63}")
    for r in results:
        n_p = r["n_params"] / 1e6
        ppl = r["best_val_ppl"]
        gap = ppl - args.gpt_ref_ppl
        print(f"  {r['name']:<35} {n_p:>7.2f}M  {ppl:>10.4f}  {gap:>+10.4f}")
    print(f"{'='*65}")
    save_results()
