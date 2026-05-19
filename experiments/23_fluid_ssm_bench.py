# ============================================================
# experiments/23_fluid_ssm_bench.py
#
# FluidLM CUDA optimizasyon benchmark:
#
#   A) Baseline     : mevcut fft_causal_conv (exp21/22)
#   B) Compiled     : torch.compile(fft_causal_conv) — otomatik kernel fusion
#   C) SSM-parallel : SSM pole parametrizasyonu, FFT ile (eğitim modu)
#   D) SSM-recurrent: SSM recurrent formu — O(N) per token (inference modu)
#
# SSM recurrent formu neden önemli?
#   GPT-S inference: KV cache ile O(L*d^2) per token — L büyüdükce artar
#   FluidLM mevcut: FFT ile O(L log L * D) per token — tüm geçmişi yeniden hesaplar
#   SSM recurrent : h[n] = A*h[n-1] + B*x[n] — O(N*D) per token, L'den bağımsız
#
# Çalıştır:
#   python experiments/23_fluid_ssm_bench.py
#   python experiments/23_fluid_ssm_bench.py --seq_lens 512 1024 2048 4096
# ============================================================

import math, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--d_model",   type=int,   default=768)
parser.add_argument("--n_layers",  type=int,   default=12)
parser.add_argument("--batch",     type=int,   default=4)
parser.add_argument("--n_ssm",     type=int,   default=64,
                    help="SSM pole sayısı (kernel rank)")
parser.add_argument("--seq_lens",  type=int,   nargs="+",
                    default=[512, 1024, 2048, 4096],
                    help="Test edilecek sequence uzunlukları")
parser.add_argument("--warmup",    type=int,   default=5)
parser.add_argument("--reps",      type=int,   default=20)
args = parser.parse_args()

device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
DTYPE    = torch.bfloat16 if USE_BF16 else torch.float32

print(f"[Device] {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}")
print(f"[Dtype ] {DTYPE}")

# ─────────────────────────────────────────────────────────────────────────────
# A) Baseline FFT conv (exp21/22 ile aynı)
# ─────────────────────────────────────────────────────────────────────────────

def fft_causal_conv_baseline(u: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    B, L, D = u.shape
    N = 2 * L
    k_eff = kernel[:L]
    k_pad = F.pad(k_eff.float(), (0, N - L))
    K_fft = torch.fft.rfft(k_pad)
    u_pad = F.pad(u.float(), (0, 0, 0, L))
    U     = torch.fft.rfft(u_pad, dim=1)
    out   = torch.fft.irfft(U * K_fft.unsqueeze(0).unsqueeze(-1), n=N, dim=1)
    return out[:, :L, :].to(u.dtype)


# B) torch.compile wrapper
try:
    fft_causal_conv_compiled = torch.compile(fft_causal_conv_baseline,
                                              mode="reduce-overhead",
                                              fullgraph=False)
    HAS_COMPILE = True
except Exception:
    fft_causal_conv_compiled = fft_causal_conv_baseline
    HAS_COMPILE = False

# ─────────────────────────────────────────────────────────────────────────────
# C) SSM pole parametrizasyonu — parallel (eğitim modu)
# ─────────────────────────────────────────────────────────────────────────────

class SSMKernel(nn.Module):
    """
    Causal kernel parametrizasyonu via diagonal state-space model.

    Training (parallel): kernel[n] = Re(Σ_k C_k * A_k^n * B_k)  materialized,
                         then FFT conv — O(L log L)

    Inference (recurrent): h_k[n] = A_k * h_k[n-1] + B_k * x[n]
                           y[n]   = Re(C · h[n])              — O(N) per token

    Parameterization ensures stability: A_k = exp((-exp(λ) ± i*ω) * dt)
    so |A_k| < 1 always.
    """
    def __init__(self, seq_len: int, n_ssm: int = 64):
        super().__init__()
        self.seq_len = seq_len
        self.n_ssm   = n_ssm

        # Poles: A_k = exp((-exp(log_lam) + i*omega) * dt)
        self.log_lam  = nn.Parameter(torch.rand(n_ssm) * 0.5)       # decay rates
        self.omega    = nn.Parameter(torch.randn(n_ssm) * math.pi)   # frequencies

        # Per-SSM discretization step (learnable, sigmoid-constrained)
        self.log_dt   = nn.Parameter(torch.zeros(n_ssm))

        # Mixing coefficients
        self.B        = nn.Parameter(torch.randn(n_ssm) * 0.02)
        self.C        = nn.Parameter(torch.randn(n_ssm) * 0.02)

    def _poles(self):
        """Returns discrete-time poles A_bar: [n_ssm] complex, |A_bar|<1."""
        dt    = torch.sigmoid(self.log_dt) * 0.1 + 1e-3   # (0.001, 0.101)
        A_ct  = -self.log_lam.exp() + 1j * self.omega      # continuous-time
        return torch.exp(A_ct * dt)                        # [n_ssm] complex

    def materialize_kernel(self) -> torch.Tensor:
        """Vandermonde expansion → real kernel [seq_len]."""
        A_bar = self._poles()                              # [n_ssm]
        n     = torch.arange(self.seq_len, device=A_bar.device, dtype=torch.float32)
        # [n_ssm, seq_len] = A_bar[:,None]^n[None,:]
        powers = A_bar.unsqueeze(1) ** n.unsqueeze(0)     # complex [n_ssm, L]
        kernel = (self.C.unsqueeze(1) * powers * self.B.unsqueeze(1)).sum(0)
        return kernel.real                                 # [seq_len]

    def forward_parallel(self, u: torch.Tensor) -> torch.Tensor:
        """O(L log L) — training mode."""
        kernel = self.materialize_kernel()                 # [L]
        B, L, D = u.shape
        N     = 2 * L
        k_pad = F.pad(kernel.float(), (0, L))
        K_fft = torch.fft.rfft(k_pad)
        u_pad = F.pad(u.float(), (0, 0, 0, L))
        U     = torch.fft.rfft(u_pad, dim=1)
        out   = torch.fft.irfft(U * K_fft.unsqueeze(0).unsqueeze(-1), n=N, dim=1)
        return out[:, :L, :].to(u.dtype)

    def init_state(self, batch: int) -> torch.Tensor:
        """Zero recurrent state: [batch, n_ssm] complex."""
        return torch.zeros(batch, self.n_ssm,
                           dtype=torch.complex64, device=self.log_lam.device)

    def step(self, x_t: torch.Tensor, h: torch.Tensor):
        """
        Single-token recurrent step — O(n_ssm) per token.

        x_t : [B, D]         single-token embedding (D-dim)
        h   : [B, n_ssm]     complex recurrent state
        Returns: y_t [B, D], h_new [B, n_ssm]
        """
        A_bar = self._poles()                              # [n_ssm]
        # Input projection: scalar per token (mean over D — shared kernel)
        x_scalar = x_t.float().mean(-1, keepdim=True)     # [B, 1]
        # h = A*h + B*x
        h_new = h * A_bar.unsqueeze(0) + self.B.unsqueeze(0) * x_scalar  # [B, n_ssm]
        # Output: y = Re(C · h) broadcast to D
        y_scalar = (self.C.unsqueeze(0) * h_new).sum(-1).real  # [B]
        y_t = y_scalar.unsqueeze(-1).to(x_t.dtype) * x_t       # [B, D]
        return y_t, h_new


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark yardımcıları
# ─────────────────────────────────────────────────────────────────────────────

def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench(fn, warmup=5, reps=20):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    elapsed = (time.perf_counter() - t0) / reps * 1000   # ms
    return elapsed


def mem_mb():
    if device.type != "cuda":
        return 0.0
    return torch.cuda.memory_allocated() / (1024 ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# Ana karşılaştırma
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(L: int, B: int, D: int, n_ssm: int):
    print(f"\n{'─'*62}")
    print(f"  L={L}  B={B}  D={D}  n_ssm={n_ssm}")
    print(f"{'─'*62}")

    u      = torch.randn(B, L, D, dtype=DTYPE, device=device)
    kernel = torch.zeros(L, device=device)
    kernel[0] =  1.0
    kernel[1] = -1.0

    ssm = SSMKernel(L, n_ssm).to(device).to(torch.float32)

    results = {}

    # ── A: Baseline ──────────────────────────────────────────────────────────
    t_a = bench(lambda: fft_causal_conv_baseline(u, kernel),
                args.warmup, args.reps)
    results["baseline"] = t_a
    print(f"  A) Baseline FFT          : {t_a:7.2f} ms/forward")

    # ── B: torch.compile ─────────────────────────────────────────────────────
    if HAS_COMPILE:
        # warm compile
        try:
            for _ in range(3):
                fft_causal_conv_compiled(u, kernel)
            sync()
            t_b = bench(lambda: fft_causal_conv_compiled(u, kernel),
                        args.warmup, args.reps)
            results["compiled"] = t_b
            speedup = t_a / t_b
            print(f"  B) torch.compile         : {t_b:7.2f} ms/forward  "
                  f"({speedup:.2f}x vs baseline)")
        except Exception as e:
            print(f"  B) torch.compile         : FAILED ({e})")
    else:
        print(f"  B) torch.compile         : unavailable (PyTorch < 2.0)")

    # ── C: SSM parallel (training) ───────────────────────────────────────────
    t_c = bench(lambda: ssm.forward_parallel(u),
                args.warmup, args.reps)
    results["ssm_parallel"] = t_c
    speedup_c = t_a / t_c
    print(f"  C) SSM parallel (FFT)    : {t_c:7.2f} ms/forward  "
          f"({speedup_c:.2f}x vs baseline)")

    # ── D: SSM recurrent (inference) — tüm L token'ı sırayla adımla ─────────
    h = ssm.init_state(B)
    tokens = [u[:, t, :].clone() for t in range(L)]

    def ssm_recurrent_full():
        h_cur = ssm.init_state(B)
        for t in range(L):
            _, h_cur = ssm.step(tokens[t], h_cur)

    t_d = bench(ssm_recurrent_full, warmup=2, reps=5)
    results["ssm_recurrent"] = t_d
    ratio_d = t_d / t_a
    print(f"  D) SSM recurrent (L tok) : {t_d:7.2f} ms/full-seq  "
          f"({ratio_d:.2f}x vs baseline)")

    # D': single-step recurrent (inference amortized) ─────────────────────────
    h_cur = ssm.init_state(B)
    x_single = u[:, 0, :].clone()
    t_d1 = bench(lambda: ssm.step(x_single, h_cur), warmup=3, reps=50)
    tps_ssm  = 1000 / t_d1           # tokens/s (rough, batch=B)
    # baseline per token: total/L
    tps_fft  = 1000 / (t_a / L)
    print(f"  D') SSM single step      : {t_d1:7.3f} ms/token    "
          f"({tps_ssm*B:.0f} tok/s, batch={B})")
    print(f"  A') FFT amortized/token  : {t_a/L*1000:.3f} µs/token  "
          f"({tps_fft*B:.0f} tok/s amortized, batch={B})")

    # Memory
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        fft_causal_conv_baseline(u, kernel)
        mem_fft = torch.cuda.max_memory_allocated() / (1024**2)
        torch.cuda.reset_peak_memory_stats()
        ssm.forward_parallel(u)
        mem_ssm = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"\n  Peak VRAM — FFT baseline : {mem_fft:.1f} MB")
        print(f"  Peak VRAM — SSM parallel : {mem_ssm:.1f} MB")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Scaling tablosu: throughput vs L
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{'='*62}")
print(f"  FLUIDLM CUDA KERNEL OPTİMİZASYON BENCHMARK")
print(f"  d={args.d_model}  n_ssm={args.n_ssm}  batch={args.batch}")
print(f"  warmup={args.warmup}  reps={args.reps}")
print(f"{'='*62}")

all_results = {}
for L in args.seq_lens:
    r = run_benchmark(L, args.batch, args.d_model, args.n_ssm)
    all_results[L] = r

# Özet tablo
print(f"\n{'='*62}")
print(f"  ÖZET — Speedup vs Baseline (ms, tek katman, batch={args.batch})")
print(f"{'='*62}")
header = f"  {'L':>6}  {'Baseline':>10}  {'Compiled':>10}  {'SSM-par':>10}  {'SSM-rec/L':>10}"
print(header)
print(f"  {'-'*58}")
for L, r in all_results.items():
    base = r.get("baseline", float("nan"))
    comp = r.get("compiled", float("nan"))
    ssmp = r.get("ssm_parallel", float("nan"))
    ssmr = r.get("ssm_recurrent", float("nan"))
    print(f"  {L:>6}  {base:>10.2f}  {comp:>10.2f}  {ssmp:>10.2f}  {ssmr:>10.2f}")

print(f"\n  Sonuçlar yorumu:")
print(f"  - SSM parallel   : kernel aynı FFT, sadece parametrizasyon farklı")
print(f"  - SSM recurrent  : inference için anahtar — L büyüdükce fark büyür")
print(f"  - torch.compile  : sıfır değişiklik, otomatik fusion")
print(f"  - Hedef          : SSM-rec ile inference'da GPT KV-cache seviyesi hız")
print(f"{'='*62}")

print(f"""
Sonraki adımlar:
  1. torch.compile hızlıysa: exp22/22 modeline ekle (tek satır)
  2. SSM-rec hızlıysa: FluidLayerSSM drop-in replacement yaz → exp24
  3. Triton FFT fused kernel: cuFFT plan caching ile ~2-3x ek hız
     (pip install triton, ayrı geliştirme gerektirir)
""")
