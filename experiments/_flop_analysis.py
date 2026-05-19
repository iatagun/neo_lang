"""FLOP + Memory efficiency analysis for FluidLM-S vs GPT-S."""
import math

L = 1024
d = 768
d_k = 96   # d // 8
H = 12
layers = 12

# ── FluidLM-S: mixing FLOPs per TOKEN ─────────────────────────────
wqk = 2 * d * d_k
fft_flop_seq = 3 * (2*L) * math.log2(2*L) * d
fft_flop_tok = fft_flop_seq / L
lap = 3 * d
mlp = 2 * 2 * d * (4 * d)

fluid_mix = wqk + fft_flop_tok + lap
fluid_total = (fluid_mix + mlp) * layers

# ── GPT-S: mixing FLOPs per TOKEN ─────────────────────────────────
qkv = 3 * d * d
attn_scores = L * d
attn_vals = L * d
out_proj = d * d

gpt_mix = qkv + attn_scores + attn_vals + out_proj
gpt_total = (gpt_mix + mlp) * layers

sep = "=" * 60
print(sep)
print(f"FLOPs per TOKEN (L={L}, d={d}, layers={layers})")
print(sep)
print(f"FluidLM mixing   : {fluid_mix/1e6:8.2f} M  (Wq/k + FFT-conv + Lap)")
print(f"GPT mixing       : {gpt_mix/1e6:8.2f} M  (QKV + attn + out_proj)")
print(f"MLP (both same)  : {mlp/1e6:8.2f} M")
print()
print(f"FluidLM total/tok: {fluid_total/1e6:8.2f} M")
print(f"GPT    total/tok : {gpt_total/1e6:8.2f} M")
print(f"Mixing ratio     : GPT = {gpt_mix/fluid_mix:.1f}x more mixing FLOPs")
print(f"Total  ratio     : GPT = {gpt_total/fluid_total:.2f}x more total FLOPs")
print()

# Scaling
print("Sequence length scaling (mixing FLOPs only):")
header = f"  {'L':>6}  {'FluidLM (M)':>14}  {'GPT (M)':>14}  {'GPT/Fluid':>10}"
print(header)
for sl in [512, 1024, 2048, 4096, 8192, 16384]:
    f_m = (2*sl*math.log2(2*sl)*d/sl + 3*d + wqk)
    g_m = qkv + 2*sl*d + out_proj
    print(f"  {sl:>6}  {f_m/1e6:>14.2f}  {g_m/1e6:>14.2f}  {g_m/f_m:>9.1f}x")

print()

# Memory
kv_cache_mb = L * d * 2 * layers * 2 / (1024**2)
fluid_wts   = 97.87e6 * 2 / (1024**2)
gpt_wts     = 124.40e6 * 2 / (1024**2)

print("Memory (inference, bfloat16):")
print(f"  GPT-S weights    : {gpt_wts:.0f} MB")
print(f"  GPT-S KV cache   : {kv_cache_mb:.0f} MB  (L={L}, grows with context)")
print(f"  FluidLM-S weights: {fluid_wts:.0f} MB")
print(f"  FluidLM KV cache : 0 MB  (no cache - full FFT per step)")
print(f"  Total GPT        : {gpt_wts+kv_cache_mb:.0f} MB")
print(f"  Total FluidLM    : {fluid_wts:.0f} MB  ({(gpt_wts+kv_cache_mb-fluid_wts):.0f} MB less)")
print()

# KV cache growth
print("KV cache at different context lengths (GPT-S only):")
for sl in [512, 1024, 2048, 4096]:
    kv = sl * d * 2 * layers * 2 / (1024**2)
    print(f"  L={sl:>5}: {kv:.0f} MB  (weights {gpt_wts:.0f} + cache {kv:.0f} = {gpt_wts+kv:.0f} MB)")

print()
print("PPL reference points:")
print("  GPT-2 small (117M, ~1B tok) : ~29 PPL  [OpenAI, 2019]")
print("  GPT-S       (124M,  1B tok) : 45.80 PPL [exp21, same data]")
print("  FluidLM-S   ( 98M,  1B tok) : 63.66 PPL [exp21, same data]")
print("  FluidLM-S   (125M,  1B tok) :   ?   PPL [exp22 - param matched, TODO]")
print()
print("Inference speed (GTX 1650, batch=1):")
print("  FluidLM-S: 11-18 tok/s (measured)")
print("  GPT-S    : ~15-25 tok/s (estimate w/ KV cache)")
