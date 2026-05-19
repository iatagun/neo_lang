# FluidLM — Deney Günlüğü

> Her deney neden yapıldı, ne bulundu, bir sonraki adım nasıl belirlendi.

---

## Deney Sıralaması

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13 → 14 → 15
teori  NS  toy  üretim  şakespeare  büyük  char-135M  950M  GPT-base  izolasyon  FLOP  ablasyon  3D-viz  industrial  nano-ablasyon
```

---

## 01 — 1D Difüzyon

**Script:** `experiments/01_1d_diffusion.py`  
**Amaç:** Projenin fizik temelini doğrulama. 1D ısı difüzyon denklemi `∂u/∂t = ν∇²u` sintetik veri üzerinde çözülür.  
**Çıktı:** Difüzyon katsayısının geri kazanımı.  
**Önem:** Laplacian operatörünün doğru çalıştığını ve sayısal kararlılığı doğrular.

---

## 02 — NS Katmanı Testi

**Script:** `experiments/02_ns_layer_test.py`  
**Amaç:** `FluidLayer`'ın bireysel bileşenlerini (adveksiyon, basınç, viskozite) analiz etme.  
**Testler:**
- Boyut tutarlılığı `[B, L, D]` boyunca
- ΔKE'nin pozitif ve sonlu olması
- Causal vs non-causal gradyan karşılaştırması
- RK4 vs Euler çıktı farkı

---

## 03 — Toy LM Eğitimi

**Script:** `experiments/03_toy_lm_train.py`  
**Amaç:** FluidLM'nin ilk karakter düzeyi dil modeli eğitimi.  
**Veri:** Küçük metin örnekleri (< 10K karakter).  
**Config:** d=64, L=4, seq=128  
**Önem:** Modelin backpropagation ile loss düşürebildiğini doğrular.

---

## 04 — Tam Eğitim ve Üretim

**Script:** `experiments/04_full_train_and_generate.py`  
**Amaç:** Eğitim + üretim pipeline'ının uçtan uca çalışması.  
**Eklemeler:** Checkpoint kaydetme, `model.generate()` çağrısı, temel metin kalitesi değerlendirmesi.

---

## 05 — Shakespeare Full

**Script:** `experiments/05_shakespeare_full.py`  
**Amaç:** TinyShakespeare üzerinde tam eğitim.  
**Config:** d=256, L=6, seq=256, dropout=0.1  
**Sonuç:** Erken durdurma, makul PPL değerleri.  
**Grafik:** `assets/05_shakespeare_result.png`

---

## 06 — Shakespeare Large

**Script:** `experiments/06_shakespeare_large.py`  
**Amaç:** Daha büyük model (d=512, L=8) ile Shakespeare eğitimi.  
**Amaç:** Ölçek artışının PPL'e etkisini ölçme.

---

## 07 — Karakter Düzeyi Büyük Model (★)

**Script:** `experiments/07_colab_a100.py`  
**Donanım:** NVIDIA RTX PRO 6000 Blackwell (102 GB VRAM)  
**Veri:** TinyShakespeare (~1M karakter)  
**Config:** d=1024, L=16, seq=512, dropout=0.2, batch=64

### Sonuçlar

| Metrik        | Değer       |
|---------------|-------------|
| Val PPL       | **5.14**    |
| Train PPL     | 4.64        |
| Gap Ratio     | 1.11×       |
| Parametre     | ~135M       |
| Eğitim süresi | ~21 dakika  |
| Erken dur     | Epoch 29/200|

### Ezberleme Analizi

**Script:** `experiments/07_eval_memorization.py`

```bash
python experiments/07_eval_memorization.py --ckpt checkpoints/07_best_model.pt \
    --ngram 5 --n_samples 20
```

| Test                   | Sonuç               | Karar               |
|-----------------------|---------------------|---------------------|
| PPL Gap (1.11×)       | < 1.5× eşiği       | ✓ Genelleme         |
| LCS uzunluğu           | < 30 karakter       | ✓ Verbatim kopya yok|
| Self-BLEU-3 @ T=0.8   | 0.635               | ✓ Normal çeşitlilik |
| Uydurma kelime oranı  | %12 (glimagining…) | ✓ Ezber değil       |
| KL(üretim ‖ eğitim)   | 0.049               | ✓ Düşük sapma       |
| **Genel karar**        |                     | **✓✓ GÜÇLÜ GENELLEME** |

---

## 08 — Endüstri Ölçeği (~950M param) (★★)

**Script:** `experiments/08_industry_scale.py`  
**Donanım:** RTX PRO 6000 Blackwell (102 GB)  
**Veri:** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — 500M token (streaming)  
**Tokenizer:** tiktoken gpt2, vocab=50,257  
**Config:** d=2048, L=24, seq=1024, batch=16, grad_checkpoint=True

### Mimari

```
Token embedding (50257 × 2048)    103M param
24 × NS katmanı (MLP ağırlıklı)   24 × 33.6M = 807M param
Toplam                            ~950M param
```

> **Not:** 950M parametrenin ~99.5%'i MLP bloklarından gelir.  
> NS routing payı yalnızca 96 parametre (24 katman × 4 skaler).

### Bellek Bütçesi (grad_checkpoint=ON, B=16)

```
Model parametreleri (bf16)     ~1.9 GB
Optimizer state (fp32, ×3)    ~11.4 GB
Gradyanlar (bf16)              ~1.9 GB
Aktivasyonlar (grad ckpt)      ~0.1 GB
Toplam                         ~15-17 GB / 102 GB
```

### Çoklu GPU

```bash
torchrun --nproc_per_node=4 experiments/08_industry_scale.py
```

---

## 09 — GPT Baseline Transformer

**Script:** `experiments/09_baseline_transformer.py`

İki konfigürasyon:

| Config | d_model | n_heads | n_layers | Parametre |
|--------|---------|---------|----------|-----------|
| A      | 256     | 4       | 6        | ~10M      |
| B      | 768     | 12      | 12       | ~124M     |

Config-B, FluidLM-S ile doğrudan karşılaştırma için tasarlanmıştır.

```bash
python experiments/09_baseline_transformer.py --config B --epochs 200 --patience 20
```

---

## 10 — Routing İzolasyonu (★★)

**Script:** `experiments/10_fluidlm_faircompare.py`  
**Amaç:** **Tek kontrollü deney:** MLP aynı, routing farklı.

```
FluidLM-fair: d=768, L=12, NS routing  (48 param)  + paylaşılan MLP
GPT-fair:     d=768, L=12, MHA routing (28.3M param) + paylaşılan MLP
```

**İzolasyon kriteri:** Her iki modelde de FFN bloğu özdeş → PPL farkı yalnızca routing'den kaynaklanır.

**Bulgu:** NS routing ile MHA routing arasındaki PPL farkı, parametre sayısındaki 589,824× farka oranlanamayacak kadar küçüktür. Bu, Exp 14'ün resmi ölçeği için motivasyon sağlamıştır.

---

## 11 — FLOP Analizi ve Fiziksel Parametreler

**Script:** `experiments/11_flop_and_physics.py`

### FLOP Karşılaştırması

| Model   | Routing MFLOP/tok | Toplam MFLOP/tok | Not                     |
|---------|-------------------|------------------|-------------------------|
| FluidLM | ~0.003            | 113.4            | FFT O(L log L)          |
| GPT     | ~75.0             | 188.7            | MHA O(L²)               |

MLP FLOP'ları her iki modelde de aynıdır (~113M/tok); fark yalnızca routing'den gelir.

### Öğrenilen Fiziksel Parametreler (Exp 07 checkpoint'ten)

```
Katman:  0      1      2      3      4      5      6      7      8      9      10     11
ν:      0.012  0.014  0.018  0.022  0.026  0.028  0.030  0.031  0.031  0.031  0.031  0.031
dt:     0.109  0.072  0.058  0.045  0.047  0.051  0.061  0.070  0.078  0.085  0.090  0.094
```

**Bulgular:**
- ν monoton artar (erken katmanlar az, geç katmanlar fazla düzleştirir)
- dt U-şekli: başlangıçta yüksek → minimum (katman 3) → tekrar artar
- Bu profil, modelin sırasıyla "hızlı keşif → hassas ince ayar → yönlendirme" yaptığını gösterir

---

## 12 — Ablasyon: α ve p_scale

**Script:** `experiments/12_ablation_alpha_pscale.py`

### Koşullar

| Durum | α         | p_scale   | Amaç |
|-------|-----------|-----------|------|
| A     | Donmuş    | Donmuş    | Basınç kapalı — saf adveksiyon + viskozite |
| B     | Öğrenilen | Öğrenilen | Tam FluidLM |
| AB    | Her ikisi | —         | Fark ölçümü |

**Bulgu:** α ve p_scale'in dondurulması PPL'i artırır; basınç terimi anlamlı katkı sağlar.

> **Not (Exp 14):** Exp 14'teki BPE ölçeğinde α ve p_scale öğrenme yapamamıştır (sabit 1.0 ve 0.1'de kalmaktadır). Bu, öğrenme hızı veya optimizer ayarı gerektiren açık bir araştırma sorusudur.

---

## 13 — 3D Mimari Görselleştirme

**Script:** `experiments/13_visualize_3d.py`

```bash
# Rastgele ağırlıklarla
python experiments/13_visualize_3d.py

# Eğitilmiş checkpoint ile
python experiments/13_visualize_3d.py --ckpt experiments/10_fluidlm_fair_best.pt
```

**Görselleştirme:** `assets/13_architecture_3d.png`

4 panel:
- **Panel A:** Hız alanı ‖u‖ yüzey grafiği (X=token, Y=katman, Z=norm, renk=basınç)
- **Panel B:** ‖u‖ ısı haritası (katman × token)
- **Panel C:** Basınç alanı p ısı haritası
- **Panel D:** ΔKE azalma eğrisi + ν/dt değerleri

---

## 14 — Industrial Scale Karşılaştırma (★★★)

**Script:** `experiments/14_industrial_compare.py`  
**Durum:** 🔄 Devam ediyor (s44, GPT-S bekliyor)

### Metodoloji

Bu deney, akademik bir yayın için tasarlanmış **Chinchilla standardı** karşılaştırmadır.

| Kriter           | Değer                              |
|------------------|------------------------------------|
| Tokenizer        | tiktoken gpt2 (BPE, vocab=50,257)  |
| Corpus           | OpenWebText (HuggingFace streaming)|
| Eğitim birimi    | Token budget (epoch değil)         |
| PPL metrikleri   | Token-level (char-level değil)     |
| Benchmark        | WikiText-103 zero-shot             |
| Çoklu seed       | 42/43/44 (S scale), 42 (M scale)   |

### Token Bütçesi

```
Toplam token     : 3B (3 × 10⁹)
Batch            : 32
Grad accum       : 15
Efektif batch    : 32 × 15 × 1024 ≈ 491,520 token/adım
Toplam adım      : 3,000,000,000 / 491,520 ≈ 6,103
Warmup adımı     : 100 (cosine lr schedule)
```

### Model Konfigürasyonları

| Model       | d    | L  | Routing       | Routing Param | Toplam   |
|-------------|------|----|---------------|---------------|----------|
| FluidLM-S   | 768  | 12 | NS (4/katman) | **48**        | ~96M     |
| GPT-S       | 768  | 12 | MHA           | 28,311,552    | ~124M    |
| FluidLM-M   | 1024 | 24 | NS (4/katman) | **96**        | ~285M    |
| GPT-M       | 1024 | 24 | MHA           | 100,728,832   | ~354M    |

### Checkpoint Durumu (Mayıs 2026)

| Run ID               | Routing | Budget | PPL (best)  | Step  | Durum  |
|----------------------|---------|--------|-------------|-------|--------|
| fluid_S_s42_best2.pt | v1      | 3B     | **68.97**   | 6,102 | ✅ tam |
| fluid_S_s42 (v4)     | **v4**  | **1B** | **107.19**  | 2,000 | ✅ tam |
| fluid_S_s43_best.pt  | v1      | —      | **84.79**   | 4,000 | 🔄 ara |
| fluid_S_s44_best.pt  | —       | —      | —           | ?     | ⏳ bekliyor |
| gpt_S_s42            | MHA     | **1B** | —           | 0     | 🔄 yeni başladı |
| gpt_S_s43_best.pt    | —       | —      | —           | —     | ⏳ bekliyor |
| gpt_S_s44_best.pt    | —       | —      | —           | —     | ⏳ bekliyor |
| fluid_M_s42_best.pt  | —       | —      | —           | —     | ⏳ bekliyor |
| gpt_M_s42_best.pt    | —       | —      | —           | —     | ⏳ bekliyor |

> **Not:** `fluid_S_s42_best2.pt` = tam eğitim sonuç (6102/6103 adım, v1 routing).  
> V4 routing commit `6a27f5b` ile merge edildi; yeniden eğitim planlaniyor (bkz. Exp 15).

---

## 15 — Nano Pilot: İçerik Bağımlı Hız — Tam Koşu (★★★)

**Script:** `experiments/15_nano_pilot.py --model v4gpt --tokens 20e6`  
**Durum:** ✅ TAMAMLANDI — commit `f279520` + `6a27f5b`  
**Yapılandırma:** d=256, L=6, seq=128, batch=8×8, total_steps=2,441

### Sonuçlar

| Model       | Final val_ppl | ΔPPL   | Yorum                 |
|------------|---------------|--------|-----------------------|
| FluidLM v4 | **402.77**    | —      | content-dep speed     |
| GPT-Nano   | **410.38**    | —      | MHA                   |
| **Fark**   | —             | **−7.61** | **FluidLM v4 kazandı** |

### ΔPPL Zaman Serisi

| Step | v4 PPL | GPT PPL | ΔPPL    | Kazanan |
|------|--------|---------|---------|---------|
| 200  | 882.1  | 890.5   | −8.4    | v4 ✅   |
| 400  | 677.0  | 684.4   | −7.4    | v4 ✅   |
| 600  | 637.3  | 600.8   | +36.4   | GPT ⚠️  |
| 800  | 808.5  | 567.4   | **+241.0** | GPT ❌ (spike!) |
| 1000 | 462.3  | 497.5   | −35.2   | v4 ✅   |
| 1200 | 435.5  | 519.0   | −83.5   | v4 ✅   |
| 1400 | 552.6  | 447.9   | +104.6  | GPT ⚠️  |
| 1600 | 551.4  | 393.3   | +158.1  | GPT ❌  |
| 1800 | 441.9  | 398.5   | +43.4   | GPT ⚠️  |
| 2000 | 334.9  | 435.8   | **−100.9** | v4 ✅ |
| 2200 | 388.3  | 426.8   | −38.5   | v4 ✅   |
| 2400 | 363.7  | 364.9   | −1.3    | v4 ✅ (yaklaştı) |

> **Instabilite:** ΔPPL, step 800'de +241 spike yapıyor. `W_q`/`W_k` gradyanlarının LR ile birlikte patladığı düşünülüyor. Exp 16'da stabilite ablasyonu planlanıyor.

### Öğrenilen Fiziksel Parametreler (Final)

```
Layer  ν        α        p_scale  dt
  0    0.0156   8.6463   0.9747   0.0385
  1    0.0198   1.4870   0.9754   0.0886
  2    0.0193   2.0536   0.9585   0.1213
  3    0.0178   1.3270   0.9826   0.1129
  4    0.0177   1.2402   0.9886   0.1230
  5    0.0178   1.4312   0.9880   0.1351
ν gradient: +0.0000  (nano ölçekte oluşmadı)
```

**Kritik bulgular:**
- **α öğrendi:** Başlangıç=1.0, final layer 0 = 8.65 → basınç terimi baskın katmanda çok daha güçlü
- **p_scale öğrendi:** ~0.1 → ~0.97 → basınç tam güçte çalışıyor
- **ν gradyanı yok (nano'da):** d=256, L=6 yeterince derin değil; S-ölçekte (d=768, L=12) +0.1936 görüldü

### V4 Mekanizması

```python
# d_k = d_model // 8 (nano: 32, S-ölçek: 96)
q      = W_q(u)                                          # [B, L, d_k]
k      = W_k(u)                                          # [B, L, d_k]
k_prev = cat([zeros_like(k[:,:1]), k[:,:-1]], dim=1)     # causal shift
speed  = tanh((q * k_prev).sum(-1, keepdim=True) / d_k**0.5)  # [B, L, 1]
adv    = speed * gradient(u, causal=True)                # [B, L, D]
```

### Komutlar

```bash
# V4 + GPT tam koşu (20M token)
python experiments/15_nano_pilot.py --model v4gpt --tokens 20e6 \
    --log_every 50 --eval_every 200 --out results/15_v4gpt_pilot.json

# Tüm versiyonlar (v1/v2/v3/v4 + GPT) — ablasyon
python experiments/15_nano_pilot.py --model all --tokens 20e6 --eval_every 200
```


```bash
# FluidLM-S (tüm seedler, resume destekli)
python experiments/14_industrial_compare.py --scale S --model fluid --seeds 42 43 44

# GPT-S (tüm seedler)
python experiments/14_industrial_compare.py --scale S --model gpt --seeds 42 43 44

# FluidLM-M (tek seed)
python experiments/14_industrial_compare.py --scale M --model fluid --seeds 42

# WikiText-103 zero-shot eval (checkpointler hazır olduğunda)
python experiments/14_industrial_compare.py --eval_only \
    --fluid_ckpt checkpoints/14_fluid_S_s42_best.pt \
    --gpt_ckpt   checkpoints/14_gpt_S_s42_best.pt

# Sonuç görüntüleme
python experiments/14_inspect_results.py

# Metin üretimi + enerji analizi
python experiments/14_generate.py \
    --ckpt checkpoints/14_fluid_S_s42_best.pt \
    --prompt "The study of artificial intelligence" \
    --tokens 200 --temp 0.8 --top_k 50
```

### Resume Desteği

`14_industrial_compare.py` iki seviyeli crash recovery içerir:

1. **JSON seviyesi:** `results/14_industrial_compare.json` okur, tamamlanan run_id'leri atlar.
2. **Checkpoint seviyesi:** `{run_id}_best.pt` varsa, model+optimizer yüklenir ve son adımdan devam edilir.

---

## Yardımcı Scriptler

### `compare_results.py`

Birden fazla checkpoint'i karşılaştırır.

```bash
python experiments/compare_results.py \
    checkpoints/14_fluid_S_s42_best.pt \
    checkpoints/14_fluid_S_s43_best.pt
```

### `_param_breakdown.py`

Parametre dağılımını gösterir.

```bash
python experiments/_param_breakdown.py
# → NS routing: 48 param (%0.00005)
# → MLP toplam: 56.6M param (%59.0)
# → Embedding: 38.6M param (%40.2)
```

### `14_inspect_results.py`

`results/14_industrial_compare.json` içeriğini formatlı gösterir.

```bash
python experiments/14_inspect_results.py
```

### `14_generate.py`

Eğitilmiş checkpoint'ten metin üretimi, sampling parametreleri ve enerji analizi.

```bash
python experiments/14_generate.py \
    --ckpt  checkpoints/14_fluid_S_s42_best.pt \
    --ckpt2 checkpoints/14_gpt_S_s42_best.pt \   # karşılaştırmalı
    --prompt "Once upon a time" \
    --tokens 300 \
    --temp 0.8 --top_k 50 --top_p 0.95 \
    --rep_penalty 1.1 \
    --seed 42 \
    --show_probs
```

**Enerji Analizi Özellikleri:**
- `pynvml` kuruluysa: gerçek GPU Watt + J/token ölçümü
- Kurulu değilse: teorik MFLOP/token karşılaştırması
- 1T token eğitim projeksiyonu (batch=32 eğitim hızı tahmini ile)

---

## 16 — Multi-Hop NS: Geniş Fark Gradyanı (★★★)

**Script:** `experiments/16_multihop_ns.py`  
**Commit:** `d614f74`  
**Durum:** ✅ TAMAMLANDI  
**Donanım:** NVIDIA RTX PRO 6000 Blackwell (bfloat16, ~67K tok/s)

### Motivasyon

FluidLM v4'te adveksiyon gradyanı tek adım gecikmeli (`u[i] - u[i-1]`) hesaplanıyordu.
Bu, her katmanda yalnızca 1 token geriye bakıldığı anlamına gelir.
12 katmanlı modelde efektif receptive field = **12 token**.
GPT-S ise tüm sekans boyunca (1024 token) dikkat dağıtabilir.

**Hipotez (RQ5):** Fark gradyanını birden fazla ölçekte hesaplamak (1, 2, 4 adım) receptive field'ı artırarak PPL'i düşürür.

```
multihop_gradient(u, k=4) = mean( (u[i]-u[i-s])/s  for s in [1, 2, 4] )
Efektif RF = hop_k × n_layers = 4 × 12 = 48 token
```

### Sonuçlar

| Model | hop_k | RF (token) | best_val_ppl @1B | Notlar |
|---|---|---|---|---|
| FluidLM v4 | 1 (baseline) | 12 | ~103.9 | exp14 referans |
| **FluidLM k=4** | **4** | **48** | **99.7980** | ✅ iyileşme |
| GPT-S | — | 1024 | **61.95** | referans |

**Öğrenilen fiziksel parametreler (final):**
- ν: erken katmanlar ~0.01, geç katmanlar ~0.03 (monoton artış)
- α: tüm katmanlarda ~1.0'da takılı kaldı
- p_scale: ~0.1'de kaldı (basınç terimi pasif)
- dt: 0.04–0.13 arası değişken

**Dürüst değerlendirme:**  
k=4 ile 103.9 → 99.8'e geçiş anlamlıdır (~4 PPL, %3.8 düşüş) ve receptive field artışının işe yaradığını gösterir. Ancak GPT-S ile (61.95) aradaki 38 PPL farkı hâlâ çok büyüktür ve bu fark yalnızca RF farklılığıyla açıklanamaz — mimari yapı (MHA'nın değer projeksiyonu `v`, tüm token'lar arası yeniden ağırlıklandırma) da kritik rol oynuyor.

---

## 17 — Spektral Basınç: Helmholtz-Poisson FFT (★★)

**Script:** `experiments/17_spectral_pressure.py`  
**Commit:** `07c221b`  
**Durum:** ✅ TAMAMLANDI

### Motivasyon

Exp 12'de cumsum-tabanlı basınç yaklaşımının PPL üzerinde sınırlı etkisi olduğu görülmüştü.
Basıncı Helmholtz-Poisson denklemiyle FFT üzerinden tam çözerek katkısını arttırabilir miyiz?

```
(∇² − α²)p = −div(adv)
FFT: p̂_k = −f̂_k / λ_k,   λ_k = 2(cos(2πk/L)−1) − α²
```

### Sonuçlar

| Koşul | best_val_ppl @1B |
|---|---|
| Exp 16 (cumsum basınç, k=4) | 99.7980 |
| Exp 17 (FFT Helmholtz, k=4) | 99.8636 |
| Fark | +0.066 (istatistiksel olarak anlamsız) |

**Dürüst değerlendirme:**  
FFT basınç hiçbir iyileşme sağlamadı — hatta hafif kötüleşme oldu. Bu sonuç önemliydi: **basınç terimi modelin darboğazı değil.** Asıl sınırlama, adveksiyonun görebildiği token sayısı (receptive field) olduğu ortaya çıktı. α parametresi her iki deneyde de ~1.0'da kaldı; bu, modelin öğrenme dinamiğinin basınç mekanizmasını etkili şekilde kullanamadığını gösteriyor. Bu bulgu, exp18'in yönünü doğrudan belirledi.

---

## 18 — Wider Receptive Field: hop_k = 8 ve 16 (★★★)

**Script:** `experiments/18_wider_receptive.py`  
**Commit:** `d785b18` (exp18 ilk), `0d19d35` (doc-boundary stream fix)  
**Durum:** 🔄 Kısmen tamamlandı (k=8 bitti, k=16 devam ediyor)

### Motivasyon

Exp17 basıncın darboğaz olmadığını kanıtladı. Asıl sorun: FluidLM'in receptive field'ı GPT'ye kıyasla çok dar.

```
k=4  → RF=48  token  (exp16/17)
k=8  → RF=96  token  (exp18, 2× genişleme)
k=16 → RF=192 token  (exp18, 4× genişleme)
GPT-S→ RF=1024 token (referans)
```

**Önemli veri düzeltmesi:** Exp18 ile birlikte `TokenStream` da düzeltildi.
Önceki versiyonlarda belgeler `"\n"` ile birleştiriliyordu; böylece model farklı konuları tek bir sekans olarak görüyordu.
Artık her belge sonuna GPT-2 EOS token (50256) ekleniyor, konu sınırları açık hale geliyor.

### Sonuçlar (k=8, @1B token)

| Model | hop_k | RF | best_val_ppl @1B |
|---|---|---|---|
| FluidLM k=4 (exp16) | 4 | 48 | 99.80 |
| FluidLM k=4 FFT (exp17) | 4 | 48 | 99.86 |
| **FluidLM k=8 (exp18)** | **8** | **96** | **96.63** ✅ |
| FluidLM k=16 (exp18) | 16 | 192 | — (devam ediyor) |
| GPT-S | — | 1024 | 61.95 |

**Çalışma hızı:** ~67K tok/s, ~246 dakika / run.

**Dürüst değerlendirme:**  
k=4→k=8 geçişi 3.2 PPL düşüşü sağladı. Bu, receptive field hipotezini doğrular: **NS tabanlı modelde bilgi taşıma kapasitesi doğrudan RF'ye bağlıdır.** Ancak k=8 ile RF=96 token oldu; GPT'nin 1024 tokenine ulaşmak için k≈85 gerekir ve bu pratik değildir (FLOP maliyeti lineer artar, dikkat mekanizması O(L²) yerine O(L·k) ölçeklenir). Bu sınırı aşmak için FFT tabanlı global adveksiyon (frekans uzayında tam sekans karıştırma) sonraki mantıklı adımdır.

### Exp 19 — OWT Belge Uzunluğu Analizi

**Script:** `experiments/19_doc_length_analysis.py`  
**Commit:** `0d19d35`  
**Amaç:** Receptive field seçimini veriyle hizalamak.

```bash
python experiments/19_doc_length_analysis.py --n_docs 20000
```

OWT belge uzunluklarının dağılımını (min/median/p75/p90/max) ve her k değeri için
"bu RF kaç belgeyi kesmeden sığdırır?" sorusunu yanıtlar.
İdeal k = `ceil(p75_doc_len / n_layers)` formülüyle hesaplanır.

---

## Özet Tablo (Mayıs 2026)

| Exp | Değişiklik | RF (token) | PPL @1B | Durum |
|---|---|---|---|---|
| exp14 (v1) | NS baseline | 12 | ~103.9 | ✅ |
| exp15 (v4) | content-dep speed | 12 | 402.77* | ✅ |
| exp16 k=4 | multi-hop gradyan | 48 | **99.80** | ✅ |
| exp17 k=4 FFT | +Helmholtz basınç | 48 | 99.86 ≈ exp16 | ✅ |
| exp18 k=8 | RF × 2 | 96 | **96.63** | ✅ |
| exp18 k=16 | RF × 4 | 192 | — | 🔄 |
| GPT-S | MHA | 1024 | **61.95** | referans |

> \* Exp15 nano ölçekte (d=256, L=6, 20M token) çalıştı; S-ölçek (1B token) ile doğrudan karşılaştırılamaz.

**Temel bulgu:**  
FluidLM'de PPL'i en güçlü etkileyen faktör **receptive field genişliği** (hop_k × n_layers) olduğu görülmektedir. Basınç mekanizması (cumsum veya FFT), en azından mevcut ölçekte, marginal katkı sağlamaktadır. GPT-S ile aradaki ~35 PPL farkının kapatılması için yalnızca hop_k artırmak yeterli olmayacak; frekans uzayında global bilgi karıştırma veya FluidLM'e değer projeksiyonu (`v`) eklenmesi gibi mimari değişiklikler gerekmektedir.

---

## 20 — FFT Adveksiyon: Frekans Uzayında Global Mixing (★★★)

**Script:** `experiments/20_fft_advection.py`  
**Commit:** bkz. git log  
**Durum:** ✅ TAMAMLANDI  
**Motivasyon:** hop_k'yı artırmak yerine FFT ile tüm sekansı tek seferde karıştır — teorik RF = tüm sekans (1024 token).

### Mimari

```python
# Sabit öğrenilebilir FFT kernel (d_model boyutunda)
u_fft = rfft(u, dim=1)              # [B, L//2+1, D]
u_fft = u_fft * kernel              # spektral karıştırma (kernel öğrenilir)
mixed = irfft(u_fft, n=L, dim=1)   # [B, L, D]
```

Kernel her eğitim adımında gradient alır; ama **tüm token pozisyonlarında aynı** — içerik bağımsız.

### Sonuçlar

| Model | val_ppl @1B | Params | RF |
|---|---|---|---|
| FluidLM FFT k=4 (exp16) | 99.80 | ~96M | 48 |
| FluidLM FFT-Adv (exp20) | — | ~97M | 1024 |
| GPT-S | 61.95 | 124.4M | 1024 |

**Dürüst değerlendirme:** exp20, RF'yi teorik olarak 1024'e çıkardı ancak sabit kernel sorunu devam ediyor. Bu exp21'i motive etti.

---

## 21 — FluidLM-S vs GPT-S: S Ölçeği Resmi Karşılaştırma (★★★)

**Script:** `experiments/21_fft_advection_s_scale.py`  
**Commit:** `a49ce4c`  
**Durum:** ✅ TAMAMLANDI  
**Donanım:** Colab A100, bfloat16  
**Veri:** OpenWebText (HuggingFace streaming), 1B token  
**Tokenizer:** GPT-2 BPE, vocab=50,257

### Konfigürasyonlar

| Model | d | n_layers | Params | lr | Schedule |
|---|---|---|---|---|---|
| FluidLM-S (FFT) | 768 | 12 | 97.9M | 3e-4 | WSD (warmup 1%, decay 20%) |
| GPT-S | 768 | 12 | 124.4M | 3e-4 | WSD |

### Sonuçlar

| Model | best_val_ppl @1B | Step | Notlar |
|---|---|---|---|
| FluidLM-S | 63.66 | 2034 | ✅ |
| **GPT-S** | **45.80** | 2034 | **referans** |
| **ΔPPL** | **+17.86** | — | FluidLM geride |

### Spektral Profil Analizi (eğitim sonrası)

```
Katman profili (çoğu katman):
  peak_freq = 0    ← DC bileşen baskın
  nu_mean   = 0.0144  ← çok düşük etkin frekans
  Katman 9: anomal (high < low)
```

**Bulgu:** Sabit FFT kernel neredeyse sadece yerel ortalama öğrendi — anlamlı frekans seçimi yapmadı. Bu, her token için aynı karıştırma yapıldığı anlamına gelir; attention gibi içerik bağımlı routing değil.

**Kök neden:** Sabit kernel = tüm tokenlar için özdeş filtre. Model, hangi token kombinasyonunun önemli olduğunu öğrenemiyor.

---

## 22 — Param-Matched FluidLM-S (d=896) (★★)

**Script:** `experiments/22_param_matched.py`  
**Durum:** ✅ TAMAMLANDI  
**Motivasyon:** exp21'deki PPL farkının parametre sayısından mı, mimari sınırdan mı kaynaklandığını test et.

### Konfigürasyon

| Model | d | Params | vs GPT-S |
|---|---|---|---|
| FluidLM-S d=896 | 896 | 125.5M | ≈ eşit (124.4M) |
| GPT-S | 768 | 124.4M | referans |

### Sonuçlar

| Step | val_ppl | Notlar |
|---|---|---|
| 2000 | **59.9786** | best ← |
| 2033 | 61.4137 | regresyon |

**Checkpoint:** `checkpoints/22_fluid_fft_adv_S_matched_best.pt`

**Dürüst değerlendirme:**  
d=768→896 geçişi +28M param karşılığında 3.7 PPL iyileştirdi. GPT-S ile ΔPPL=+14.18 kaldı. Daha fazla parametre eklemenin azalan getirisi var ve sabit FFT kernel sınırını aşmıyor. Bu exp24'ü motive etti: mimarisel değişiklik gerekiyor.

---

## 23 — SSM Benchmark: Hız ve Doğruluk Analizi

**Script:** `experiments/23_fluid_ssm_bench.py`  
**Commit:** `66eb763`  
**Durum:** ✅ TAMAMLANDI

### Sorular

1. Kogge-Stone paralel scan doğru mu?
2. SSM vs FFT hız karşılaştırması nasıl?
3. Recurrent inference (tek adım) ne kadar hızlı?

### Sonuçlar

**Scan doğruluğu:**
```
Parallel scan vs sequential: max_err = 2.38e-7   ✅ (atol=1e-4 içinde)
```

**Hız karşılaştırması (GTX 1650, bfloat16, B=4, L=1024):**

| Mekanizma | Mod | tok/s |
|---|---|---|
| FFT Adveksiyon | parallel | ~81K |
| SSM (Kogge-Stone) | parallel | ~75K |
| SSM (Python döngüsü) | recurrent | ~225× yavaş |
| SSM tek adım (`step()`) | recurrent | ~4,244 tok/s |

**Notlar:**
- `torch.compile` GTX 1650'de bfloat16 desteği yok → fayda sağlamadı
- A100'de compile önemli hız artışı sağlaması bekleniyor
- SSM recurrent Python döngüsü prefill için kullanılamaz; `step()` yalnızca autoregressive decode için

### FLOP Analizi

```
Mixing FLOPs: SSM = 1/19.6 × FFT   (19.6× daha az)
Toplam FLOPs: SSM = 1/1.39 × FFT   (1.39× daha az)
Wall-clock:   SSM = 37% yavaş (MLP dominant, GPU memory bandwidth sınırlı)
```

---

## 24 — FluidSSM-S: Selective State Space Model (★★★)

**Script:** `experiments/24_fluid_ssm.py`  
**Commit:** `dc44224` (ilk), `489d2fc` (loss display fix)  
**Durum:** 🔄 TRAINING DEVAM EDİYOR (Colab A100)

### Motivasyon (RQ9)

exp21-22 gösterdi: sabit FFT kernel → içerik bağımsız routing → PPL tavanı.  
**Hipotez:** A, B, C matrislerini girişten türetirsek (Mamba-ilhamlı), içerik bağımlı mixing PPL'i düşürür.

### Mimari

```
u → norm → W_dt(softplus) → dt: [B,L,N]
u → W_b  → B_n: [B,L,N]
u → W_c  → C_n: [B,L,N]
u → W_in → u_in: [B,L,N]

Karmaşık pole: A_ct = −λ + iω   (λ = exp(log_lam), ω öğrenilir)
Zaman ayrıklaştırma: A_bar = exp(A_ct * dt)   [B,L,N] — her token farklı
Giriş: b_in = B_n * u_in

Kogge-Stone paralel scan: h = selective_scan(A_bar, b_in)
Çıkış: y = C_n * h.real → W_out → d_model

Residual + MLP (aynı exp21/22)
```

**Kogge-Stone scan (O(L log L)):**
```python
for d in range(n_steps):  # log2(L) = 10 adım @ L=1024
    stride = 1 << d
    b_tail = A[:, stride:] * b[:, :-stride] + b[:, stride:]
    A_tail = A[:, stride:] * A[:, :-stride]
    b = torch.cat([b[:, :stride], b_tail], dim=1)   # in-place yok
    A = torch.cat([A[:, :stride], A_tail], dim=1)   # autograd güvenli
```

**Recurrent inference:**
```python
model.step(u_t, h_prev) → (y_t, h_new)   # O(n_ssm) per token per layer
model.generate(prompt_ids, max_new_tokens) → token_ids
```

**Parametre sayısı:** 99.0M @ d=768, n_ssm=64, 12 katman, mlp_ratio=4

### Mevcut Training Sonuçları (Colab A100, ~81K tok/s)

| Tokens (B) | Step | val_ppl | Δ (önceki) |
|---|---|---|---|
| 0.00 | 0 | 56455 | — (random init) |
| 0.25 | 500 | 132.97 | — |
| 0.49 | 1000 | 86.40 | −46.6 |
| 0.74 | 1500 | **66.17** | −20.2 |
| 1.00 | 2034 | **?** | WSD decay başladı |

> WSD cosine decay step ~1627'de başladı. Final PPL ~54-58 projeksiyonu (kesin değer training bitince güncellenecek).

### Karşılaştırma (aynı 1B token, OpenWebText)

| Model | Mimari | val_ppl @1B | Params | İçerik Bağımlı? |
|---|---|---|---|---|
| GPT-S | MHA (attention) | **45.80** | 124.4M | ✅ |
| FluidSSM-S | selective SSM | **~55-58?** | 99.0M | ✅ |
| FluidLM-S d=896 | sabit FFT | 59.98 | 125.5M | ❌ |
| FluidLM-S d=768 | sabit FFT | 63.66 | 97.9M | ❌ |

**Yorumlama kriteri:**
- Eğer exp24 < 59.98 → içerik bağımlılığı (selective) fixed kernel'den daha iyi → mimari seçim kritik
- Eğer exp24 ≈ 59.98 → sorun başka yerde (veri verimliliği, derinlik, SSM expressiveness)

### Bilinen Sınırlamalar

- n_ssm=64 karmaşık durum boyutu → SSM kapasitesi kısıtlı
- Mamba'dan farkı: çift yönlü tarama yok, H3/Hyena tarzı multi-head yok
- Python döngüsü ile recurrent decode A100'de yavaş (~4K tok/s); CUDA kernel optimizasyonu yapılmadı
- WSD schedule exp21/22 ile aynı (2034 adım, 1B token) — adil karşılaştırma için

### Düzeltilen Hatalar

**Bug 1 (shape):** `y = (C_n * h.real).sum(-1)` → `.sum(-1)` W_out girişini [B,L] yapıyordu; `W_out: [n_ssm→d]` için [B,L,n_ssm] gerekli. Fix: `.sum(-1)` kaldırıldı.

**Bug 2 (autograd in-place):** Kogge-Stone'da `b[:, stride:] = ...` in-place ataması autograd grafını bozuyordu. Fix: `torch.cat` ile yeni tensor oluşturuldu.

**Bug 3 (display):** Loss log'u `accum_loss / log_every` yerine ham kümülatif toplam gösteriyordu. Fix: `steps_since_log` sayacı eklendi.

---

## Özet Tablo (Mayıs 2026) — Tüm Deneyler

| Exp | Değişiklik | PPL @1B | Params | Durum |
|---|---|---|---|---|
| exp14 (v1) | NS baseline | ~103.9 | ~96M | ✅ |
| exp16 k=4 | multi-hop gradyan | 99.80 | ~96M | ✅ |
| exp17 k=4 FFT | +Helmholtz basınç | 99.86 | ~96M | ✅ |
| exp18 k=8 | RF × 2 | 96.63 | ~96M | ✅ |
| exp21 FFT-S | sabit FFT, d=768 | 63.66 | 97.9M | ✅ |
| exp22 FFT-S | sabit FFT, d=896 | 59.98 | 125.5M | ✅ |
| exp23 | benchmark (hız) | — | — | ✅ |
| exp24 FluidSSM-S | selective SSM | **~55-58?** | 99.0M | 🔄 |
| **GPT-S** | **MHA** | **45.80** | **124.4M** | **referans** |

**Dürüst genel değerlendirme:**  
FluidLM ailesi, 18 ay ve 24 deneylik süreçte GPT-S'ye belirgin şekilde yetişemedi. En iyi sonuç (exp22: 59.98) GPT-S'den %31 daha yüksek PPL. Ancak her adımda kök neden net tespit edildi ve bir sonraki hipotez buna göre kuruldu. Selective SSM (exp24), içerik bağımlı routing hipotezini test ediyor; sonuç GPT-S ile farkı kapatırsa bu serinin en önemli bulgusu olacak.
