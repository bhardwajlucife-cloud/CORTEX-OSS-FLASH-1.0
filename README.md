<div align="center">

# Cortex-OSS-Flash-1.0

### An 11.67B Dual-Axis Sparse, Reversible Looped Language Model with 170M Active Dense Parameters

**PRATYUSH BHARDWAJ** · *Cortex Intelligence*

<p align="center">
  <img src="https://img.shields.io/badge/Status-Stage%201%20Pretraining-B45309?style=for-the-badge" alt="Status: Stage 1 Pretraining" />
  <img src="https://img.shields.io/badge/Params-11.67B%20Total%20%7C%20170M%20Active-183A60?style=for-the-badge" alt="Params: 11.67B Total | 170M Active" />
  <img src="https://img.shields.io/badge/Throughput-496.6k%20tok%2Fs%20on%201x%20B300-0F766E?style=for-the-badge" alt="Throughput: 496.6k tok/s on 1x B300" />
</p>
<p align="center">
  <a href="paper/cortex_oss_flash_1_0.pdf"><img src="https://img.shields.io/badge/Technical%20Report-PDF%20(15%20pages)-2563AF?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Technical Report PDF" /></a>
  <a href="paper/cortex_oss_flash_1_0.tex"><img src="https://img.shields.io/badge/LaTeX%20Source-Pure%20TikZ%2FPGFPlots-0F766E?style=flat-square&logo=latex&logoColor=white" alt="LaTeX Source" /></a>
  <a href="https://huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0"><img src="https://img.shields.io/badge/Hugging%20Face-Cortex--OSS--Flash--1.0-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Model Repo" /></a>
</p>

<p align="center">
  <a href="#key-highlights">Highlights</a> ·
  <a href="#architecture-specification">Architecture</a> ·
  <a href="#stage-1-data-mix">Data Mix</a> ·
  <a href="#single-gpu-blackwell-ultra-b300-efficiency">B300 Efficiency</a> ·
  <a href="#early-full-split-benchmarks-786b-tokens">Benchmarks</a> ·
  <a href="#repository-structure--compiling-the-paper">Paper Build</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

> [!NOTE]
> **Active Stage 1 Pretraining Notice:** `Cortex-OSS-Flash-1.0` is currently in active Stage 1 pretraining—past **9.42B tokens** on a single NVIDIA B300 SXM6 AC GPU toward **110B Stage 1 / 200B total tokens**. All benchmark metrics below reflect early constant-peak-LR checkpoints (`≤ 8.13B` tokens, `3.9%` of the `200B` budget). Final pretrained weights, tokenizer, architecture code, and optimization recipes will be fully open-sourced soon at [huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0](https://huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0).

![Macro Architecture](assets/fig1_macro_arch.png)

---

## Key Highlights

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Parameters** | **~11.67B** | `11.50B` (`98.5%`) dual-axis conditional sparse memory |
| **Active Dense Backbone** | **~170M** (`1.5%`) | Reversible dual-stream topology (`2 × 1,024 = 2,048`) |
| **Active Training Compute** | **1.013 GFLOPs/tok** | Mean `10.00L` effective depth (`TBPTT = 2`) |
| **Single-GPU Throughput** | **496,611 tok/s** | Profiled on `1× B300 v4` (`504,311` peak, `~490k` live avg) |
| **Cluster Speedup** | **1.47× vs. 4× A100** | Zero inter-GPU collectives; `120.4 GiB` free HBM3e headroom |
| **Training Economics** | **~$0.63 / 1B tokens** | At `$1.13/hr` spot; `~35.8B tokens` per 20-hour window |
| **Depth Scaling (8L → 16L)** | **Up to −15.0% PPL** | `4/4` PPL suites & `6/8` full-split zero-shot benchmarks improved |

- **Decoupled Memory & Reasoning:** Splits factual storage across a **1.50B Engram** static local $N$-gram lookup table (`11.72M × 128`) and a **10.00B UltraMemV2** dynamic semantic product-key memory (`19.53M × 512`) queried via Tucker-Decomposed Query-Key Retrieval (**TDQKR**) with auxiliary-loss-free bias balancing.
- **Exact Orthogonal Memory Injection (`OrthoInj + ZOH`):** Closed-form orthogonal component replacement ($y = u + (1 - p)q$, with $y - q \perp q$ as $\varepsilon \to 0$) prevents constructive interference across recurrent loop iterations, backed by a 1,024-CTA fused analytical backward kernel (`< 6.4 ms`).
- **Stable Weight-Tied Loop Dynamics:** Pairs a reversible dual-stream core ($K \in \{3, 4, 5, 7\}$, $\mathbb{E}[K] = 4.00$) with sinusoidal $2\pi$ **FiLM** loop conditioning ($0.25\tanh$ bounded), a step-RMS **contraction gate** ($c_g \in [0.65, 1.00]$, regularizer `0.01`), and **sandwich RMSNorm** on the SwiGLU FFN residual.
- **Hybrid Linear + Exact Local Mixing:** Combines **SWGDN2-G1** (4-tap data-dependent causal SWA front-end + Gated DeltaNet) with **HiSA** sliding-window attention ($W = 256$, FlashAttention-4) merged algebraically online via log-sum-exp with **MoLA** persistent memory slots ($M = 16$).
- **Zero-Overhead Multi-Step Lookahead (`ECHO-1`):** Reuses the final coda block $T_L = \texttt{coda[-1]}$ and tied `tok_emb.weight` to predict $t+2$ on `b_echo = 32` sequences (`12.5%` of each batch) **without detaching** `h_backbone[:b_echo]`, alongside a 32-sequence mid-loop exit probe (`rmid_loss`) and a `+0.01`-nat depth-monotonicity hinge.

---

## Architecture Specification

| Component / Hyperparameter | Specification | Details |
| :--- | :--- | :--- |
| **Total Parameters** | **~11.67B** | `170M` dense (`1.5%`) + `1.50B` Engram (`12.9%`) + `10.00B` UltraMemV2 (`85.7%`) |
| **Engram Sparse Memory** | **1.50B** | `8 × 1,464,844 × 128` (`11,718,752` rows), zero-init causal `DepthwiseConv1d(k=4)` + `SiLU` |
| **UltraMemV2 Sparse Memory** | **10.00B** | `2 × 3,125² × 512` (`19,531,250` rows, BF16), TDQKR `k₀ = 32`, `top-16/head` (`32` slots/chunk) |
| **Hidden / Stream Width** | `D_total = 2,048` | Paired reversible streams `(x₁, x₂)`, `D_stream = 1,024` each |
| **Embedding / Vocabulary** | `D_vocab = 1,024` | `V = 49,152` tied `tok_emb.weight` (`35,574` canonical tokens, **−27.6%** compression) |
| **FFN Intermediate Width** | `FFN_HIDDEN = 2,688` | SwiGLU with learnable residual scale `γ₂` and sandwich `RMSNorm` |
| **Attention & Mixing** | `HEAD_DIM = 64` | `SWGDN2-G1` (4-tap SWA + Gated DeltaNet) + `HiSA` (`SWA_WINDOW = 256`, `MOLA_MEM_SLOTS = 16`) |
| **Loop Distribution (Stage 1)** | `K ∈ {3, 4, 5, 7}` | `P(K) = (0.38, 0.34, 0.23, 0.05)` → `E[K] = 4.00`, **mean `10.00L`**, `TBPTT = 2` |
| **Dense 2D Optimizer** | **NorMuon** (29 matrices) | Non-shared `1.0e-2` / Shared core `6.0e-3`, `β_row = 0.95`, cautious `wd = 0.01` (`O ⊙ W ≥ 0`) |
| **1D / Norm / Router / Emb.** | **FP32 AdamW** | Base peak LR `1.5e-3`, full FP32 master weights & moments |
| **Sparse Table LRs** | **Sparse AdamW** (`wd = 0.0`) | Engram **`2.5×`** base LR · UltraMemV2 **`5.0×`** base LR (`bias γ = 3.5e-2`, clamp `[-2.5, 2.5]`, cap `6.0×`) |
| **LR Schedule** | **WSD** (`200B` horizon) | `2,000`-step linear warmup (`~0.52B` tok) → `110B` constant plateau → final `20%` `(1 − √t)` cooldown |
| **Global Batch** | `262,144` tok/step | `global_B = 256`, `seq_len = 1,024` |

### Composite Training Objective

```text
L_total = L_lm + λ_echo · L_echo + λ_mid · L_mid + λ_mono · max(0, L_lm - sg(L_mid) + 0.01) + 0.01 · L_contract + L_aux
```

![UltraMemV2 TDQKR and OrthoInj + ZOH Pipeline](assets/fig2_tdqkr.png)

![Parameter and Per-Token FLOPs Disaggregation](assets/fig3_flops_params.png)

At mean effective depth `10.00L` (`TBPTT = 2`), active compute totals **1.013 GFLOPs/token**: `LM Head` **409M** (`40.4%`), `SharedG` **308M** (`30.4%`), `SharedNG` **103M** (`10.2%`), `Coda` **94M** (`9.3%`), `Prelude` **75M** (`7.4%`), and `Attn / GDN` **18M** (`1.8%`) — the six primary blocks sum to `1,007M`, with `~6M` minor/auxiliary ops completing `1,013M`.

---

## Stage 1 Data Mix

The Stage 1 corpus comprises **2,596 pre-shuffled Parquet shards** sampled at `262,144 tokens/step` (`B = 256, T = 1,024`).

| Dataset Source | Mix (%) | Shards | FIM Rate | Domain / Filtering Specification |
| :--- | ---: | ---: | ---: | :--- |
| `fineweb_edu` (FineWeb-Edu) | **43.6%** | 808 | 10% | Educational web text |
| `ultradata_stack_v3_l2` (UltraData-Stack-v3-L2) | **21.8%** | 255 | **50%** | 11 programming languages, `quality_score ≥ 5.0` |
| `nemotron_cc_math_4plus` (Nemotron-CC-Math-4plus) | **13.6%** | 46 | 10% | Filtered mathematical web corpus |
| `scibase_filtered` (SciBase Filtered) | **9.1%** | 12 | 10% | Filtered scientific articles & STEM prose |
| `sangraha_ver_rom` (Sangraha Verified+Romanized) | **6.4%** | 1,434 | 10% | 37 Indic verified + Romanized language buckets |
| `wikipedia_en` (Wikipedia EN) | **5.5%** | 41 | 10% | English encyclopedic articles |
| **Total Stage 1 Mix** | **100.0%** | **2,596** | `50%` code / `10%` other | `50/50` PSM/SPM Fill-in-the-Middle split |

- **FIM Delimiter Token IDs:** `<|endoftext|> = 49024`, `<|fim_pre|> = 49036`, `<|fim_mid|> = 49037`, `<|fim_suf|> = 49038` (`50/50` PSM/SPM split).

---

## Single-GPU Blackwell Ultra (B300) Efficiency

Steps `1–30,000` trained on a `4× NVIDIA A100-80GB` cluster (`1,248 TFLOPS` aggregate BF16 peak). At Step `30,001`, training migrated via an exact `4 → 1` rank resume (`LML: 2.343 → 2.329`, `MemEnt = 0.9958`) onto a **single NVIDIA B300 SXM6 AC** (`sm_103`, `267.7 GiB` HBM3e, `8 TB/s`, `2,250 BF16 / 4,500 FP8 / 13,500 FP4` dense TFLOPS, `1,100 W` TDP, **`$1.13/hr` spot**; Python 3.12, `torch 2.14.1+cu130`, CUDA 13.0, Triton 3.8.0). Static weights + optimizer states occupy just **33.32 GiB**.

### Throughput Optimization Ladder & Batch Scaling

| Configuration | Step Time | Kernel Sum | Throughput (tok/s) | Peak VRAM | Key Optimization Delta |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `4× A100-80GB` (median) | — | — | **338,850** | — | `n = 1,547` steps (`p90: 346,989`, `max: 357,300`, `~28%` MFU) |
| `1× B300 v1` | `~880 ms` | — | `~296,000` | — | Initial FP8 tensorwise baseline |
| `1× B300 v2a` (`L_p = 8`) | `683.8 ms` | — | `~378,000` | — | FA4 + `3×` Liger mean + BF16 cuBLAS |
| `1× B300 v2b` | `625.2 ms` | `619.7 ms` | `419,317` | `144.9 GiB` | Zero-atomic SWGDN2 / MoLA backward |
| `1× B300 v3.1` (`B = 256`) | `545.9 ms` | `535.4 ms` | `480,189` | `147.3 GiB` | QuACK CE + BTHD zero-copy + coalesced SWGDN2 + TDQKR gather-dot + FP16 top-k |
| `1× B300 v3.1` (`B = 384`) | `806.2 ms` | — | `487,760` | `201.1 GiB` | Batch scaling (`+1.6%`, `66.6 GiB` free HBM3e headroom) |
| `1× B300 v3.1` (`B = 512`) | `1,066.4 ms` | — | `491,631` | `254.9 GiB` | Batch scaling (`+2.4%`, `12.8 GiB` free HBM3e headroom) |
| **`1× B300 v4` (profiled)** | **`527.9 ms`** | **`511.7 ms`** | **`496,611`** | `147.3 GiB` | Vectorized unit-stride SWGDN2 fwd+bwd + 1-pass FP16 radix bias+topk + 1024-CTA OrthoInj bwd |
| **`1× B300 v4` (peak / live)** | — | — | **`504,311`** | `147.3 GiB` | **`~490k` live avg** · **`1.47×` vs. `4× A100`** · **`~$0.63/1B tok`** · **`~35.8B tok / 20h`** |

### Key Custom Kernel Speedups (`1× B300`)

| Kernel / Stage | Before | After | Speedup | Technique |
| :--- | ---: | ---: | ---: | :--- |
| HiSA Attention (FA4) | — | `3.16 ms` | — | Direct FlashAttention-4 returning `(o_tok, lse_tok)` |
| Cross-Entropy (path) | `150.5 ms` | `85.6 ms` | `1.76×` | Liger CE `none` → `3×` Liger `mean` |
| Cross-Entropy (kernel) | `29.5 ms` | `16.9 ms` | `1.75×` | Liger CE kernel → QuACK CE kernel |
| SWGDN2 backward | `89.3 ms` | `21.4 ms` | `4.17×` | Zero-atomic, vectorized unit-stride backward |
| SWGDN2 forward | `18.9 ms` | `8.5 ms` | `2.2×` | Coalesced BTHD + vectorized unit-stride forward |
| TDQKR gather-dot | `1.23 ms` | `0.40 ms` | `3.1×` | Fused gather-dot over `k₀ = 32` sub-key pairs |
| Bias + top-k | `4.88 ms` | `3.50 ms` | `1.39×` | 1-pass FP16 radix bias+top-k |
| OrthoInj backward | `7.5 ms` | `< 6.4 ms` | `> 1.17×` | Launch grid scaling `128 → 1,024` CTAs |

### Controlled Precision Shootout: BF16 vs. FP8 Rowwise vs. MXFP8 (`1× B300`)

| Operator / Shape | Fwd BF16 | Fwd MXFP8 | F+B BF16 | F+B FP8 Rowwise | F+B MXFP8 Eager | F+B MXFP8 Compiled |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gate_up` (`262144×1024→5376`) | `1.61 ms` | `1.13 ms` (**1.42×**) | `5.87 ms` | `5.83 ms` (`1.01×`) | `5.42 ms` (`1.08×`) | **`5.18 ms` (1.13×)** |
| `down` (`262144×2688→1024`) | **`0.83 ms`** | `0.93 ms` (`0.89×`) | **`2.67 ms`** | `2.71 ms` (`0.99×`) | `3.09 ms` (`0.86×`) | `2.95 ms` (`0.91×`) |
| `lm_head` chunk (`32768×1024→49152`) | `1.83 ms` | `1.18 ms` (**1.54×**) | `6.96 ms` | `5.73 ms` (`1.21×`) | `6.01 ms` (`1.16×`) | **`5.66 ms` (1.23×)** |
| UltraMemV2 `gather` (fwd) | `1.12 ms` | — | `1.12 ms` | `1.10 ms` FP8 (parity) | — | — |
| UltraMemV2 `dwt` (bwd scatter) | **`1.51 ms`** | — | **`1.51 ms`** | `1.96 ms` FP8 (slower) | — | — |

![B300 Throughput Ladder and Stacked CUDA Kernel Breakdown](assets/fig4_hw_speedup.png)

**Live Pretraining Stability Telemetry (`B300 v4`, Steps `35,620–35,940`, `9.42B` tokens):** Mean `LML = 2.229` (`PPL ≈ 9.3`, down from `2.288` at Steps 30k–32k; window low **`1.954`**, `PPL ≈ 7.1` at Step `35,840`), dense core grad norm `gCore ∈ [0.04, 0.11]`, sparse router grad norm `gRtr ∈ [0.14, 0.48]`, UltraMemV2 routing entropy `MemEnt ∈ [0.9938, 0.9961]`, and max slot load `MaxLd ∈ [3.66×, 6.36×]`.

---

## Early Full-Split Benchmarks (7.86B Tokens)

> All evaluations below are from the **pre-B300 `4× A100` Stage 1 checkpoint at `7.86B` tokens (`3.9%` of the `200B` budget)** under constant peak learning rate (zero cooldown, zero depth annealing). Fixed held-out validation curves span `0.92B → 8.13B` tokens (`step 500 @ 0.13B`: `8L = 4.3836`, `16L = 4.4180`).

![Fixed Held-Out Validation Loss Trajectory](assets/fig5_val_curve.png)

### Full-Split Multi-Domain Perplexity & BPB

| Benchmark (Split) | Eval Size | 8L (PPL / BPB) | 16L (PPL / BPB) | Δ PPL (%) |
| :--- | ---: | ---: | ---: | ---: |
| **WikiText-2** (test) | 321,076 tokens | `34.05 / 1.2663` | **`33.45 / 1.2598`** | **−1.8% PPL** |
| **GSM8K Math** (test) | 256,627 tokens | `8.96 / 1.1127` | **`8.26 / 1.0717`** | **−7.8% PPL** |
| **HumanEval Code** (test) | 32,074 tokens | `5.18 / 0.7335` | **`5.08 / 0.7249`** | **−1.9% PPL** |
| **LAMBADA-OpenAI** (test) | 5,153 items | `27.65` | **`23.50`** | **−15.0% PPL** |

### Full-Split Zero-Shot Benchmarks (`n = ALL official splits`)

| Benchmark (Split) | `n` (Full Split) | 8L (Raw / Norm) | 16L (Raw / Norm) | Δ (16L − 8L) |
| :--- | ---: | ---: | ---: | ---: |
| **ARC-Easy** (test) | 2,376 | `53.16% / 47.43%` | **`53.83% / 48.86%`** | **`+0.67 / +1.43 pts`** |
| **ARC-Challenge** (test) | 1,172 | `22.87% / 25.60%` | **`24.06% / 26.02%`** | **`+1.19 / +0.42 pts`** |
| **PIQA** (val) | 1,838 | `60.07% / 58.98%` | **`60.88% / 59.41%`** | **`+0.81 / +0.43 pts`** |
| **WinoGrande** (val) | 1,267 | `49.57% / 48.93%` | **`50.75% / 50.20%`** | **`+1.18 / +1.27 pts`** |
| **BoolQ** (val) | 3,270 | **`61.35% / 62.20%`** | `61.04% / 62.17%` | `−0.31 / −0.03 pts` |
| **HellaSwag** (val) | 10,042 | `28.45% / 30.83%` | **`28.77% / 31.25%`** | **`+0.32 / +0.42 pts`** |
| **LAMBADA-OpenAI** (test) | 5,153 | `19.85%` | **`21.11%`** | **`+1.26 pts`** |
| **MMLU (All 57)** (test) | 14,042 | **`26.22%`** (`28.42%` STEM) | `25.65%` (`27.72%` STEM) | `−0.57 pts` |

*Note: MMLU STEM subset `n = 3,153` (`28.42%` @ 8L → `27.72%` @ 16L, `−0.70 pts`).*

![8L to 16L Test-Time Depth Scaling at 7.86B Tokens](assets/fig6_depth_scaling.png)

### Key Takeaways

- **Multi-Hop Tasks Gain Most from Extra Loops:** Across the four perplexity suites, extra recurrent depth yields disproportionately large reductions on tasks requiring multi-hop context synthesis: **LAMBADA-OpenAI** drops by **−15.0%** (`27.65 → 23.50`) and **GSM8K Math** drops by **−7.8%** (`8.96 → 8.26`, BPB `1.1127 → 1.0717`), compared with more modest **−1.8%** and **−1.9%** improvements on locally predictable WikiText-2 and HumanEval sequences.
- **Broad Zero-Shot Lift at 3.9% Budget:** Doubling recurrent depth from `8L` to `16L` improves **6 of 8** full-split zero-shot benchmarks (`ARC-Easy +0.67/+1.43`, `ARC-Challenge +1.19/+0.42`, `PIQA +0.81/+0.43`, `WinoGrande +1.18/+1.27`, `HellaSwag +0.32/+0.42`, `LAMBADA-OpenAI +1.26 pts`). The two exceptions—`BoolQ` (`−0.31 / −0.03 pts`, virtually flat on normalized scoring) and `MMLU` (`26.22% → 25.65%`, near 4-way random chance at `3.9%` of pretraining tokens)—are expected prior to large-scale factual consolidation inside the `11.50B` sparse memory tables.
- **Self-Stabilizing Extrapolated 24L Depth:** Although never trained at `24L` during Stage 1, the extrapolated `high (24L)` validation loss collapses its excess gap over `8L` by **85.4%** (`+0.2926` nats at `1.57B` → `+0.0427` nats at `8.13B`), with a sharp fixed-point stabilization drop between `3.01B` and `3.80B` tokens (`3.5172 → 3.1779`).
- **Empirical Precision Takeaway:** Blindly casting every operator to FP8 hurts narrow-output projections and sparse updates. Compiled MXFP8 accelerates wide-output GEMMs—`lm_head` by `1.23×` (`1.54×` fwd) and `gate_up` by `1.13×` (`1.42×` fwd)—yet regresses `down` to `0.91×` (`0.86×` eager) and slows sparse UltraMemV2 `dwt` backward from `1.51 ms` to `1.96 ms`. Selective BF16 retention preserves both speed and numerical fidelity.

---

## Repository Structure & Compiling the Paper

```text
CORTEX-OSS-FLASH-1.0/
├── README.md                          # Project overview, specifications, and benchmarks
├── CITATION.cff                       # Citation metadata (CFF 1.2.0)
├── .gitignore                         # LaTeX, Python, and checkpoint ignores
├── assets/                            # 200-DPI PNG figures for README & web display
│   ├── fig1_macro_arch.png
│   ├── fig2_tdqkr.png
│   ├── fig3_flops_params.png
│   ├── fig4_hw_speedup.png
│   ├── fig5_val_curve.png
│   └── fig6_depth_scaling.png
├── paper/
│   ├── cortex_oss_flash_1_0.pdf       # Compiled 15-page technical report
│   ├── cortex_oss_flash_1_0.tex       # Self-contained pure-TikZ/PGFPlots LaTeX source
│   └── figures/                       # Standalone vector PDF figures
│       ├── fig1_macro_arch.pdf
│       ├── fig2_tdqkr.pdf
│       ├── fig3_flops_params.pdf
│       ├── fig4_hw_speedup.pdf
│       ├── fig5_val_curve.pdf
│       └── fig6_depth_scaling.pdf
└── scripts/
    └── generate_figures.py            # Reproducible matplotlib figure generator
```

### Compiling the Technical Report

`paper/cortex_oss_flash_1_0.tex` is strictly self-contained using 18 standard TeX Live packages (pure TikZ/PGFPlots—no external assets or custom `.sty` files required):

```bash
cd paper
pdflatex -interaction=nonstopmode cortex_oss_flash_1_0.tex
pdflatex -interaction=nonstopmode cortex_oss_flash_1_0.tex
```

### Regenerating Standalone Figures

```bash
python3 scripts/generate_figures.py
```

---

## Roadmap

- [x] **Architecture & Kernels (`v1 → v4`):** Dual-axis Engram (`1.50B`) + UltraMemV2 (`10.00B`), exact `OrthoInj + ZOH`, `SWGDN2-G1`, `HiSA + MoLA`, reaching `496.6k tok/s` profiled (`504.3k` peak) on `1× NVIDIA B300`.
- [x] **Stage 1 Early Validation (`≤ 9.42B` tokens):** Verified `4× A100 → 1× B300` resume continuity, full-split `7.86B` benchmarks, and `8L → 16L → 24L` loop dynamics.
- [ ] **Stage 1 Completion (`110B` tokens):** Constant peak LR pretraining on `1× B300` (`~35.8B tok / 20h`).
- [ ] **Stages 2–4 (`110B → 200B` tokens):** Transition from fixed `ECHO-1` (`dds_depth = 1`) to dynamic-depth `ECHO-1.5` (depth `3`) and `ECHO-2` (depth `7`).
- [ ] **WSD Cooldown & Depth Annealing:** Final `20%` `(1 − √t)` learning-rate cooldown paired with `S3-24L` and `S4-26L` deep loop annealing.
- [ ] **Full Open-Source Release:** Final pretrained weights, tokenizer, architecture code, custom Triton/CUDA kernels, and optimization recipes on Hugging Face and GitHub.

---

## Citation

If you find this technical report or architecture useful, please cite:

```bibtex
@techreport{bhardwaj2026cortexossflash,
  title       = {Cortex-OSS-Flash-1.0: An 11.67B Dual-Axis Sparse, Reversible Looped Language Model with 170M Active Dense Parameters},
  author      = {Bhardwaj, Pratyush},
  institution = {Cortex Intelligence},
  year        = {2026},
  month       = dec,
  url         = {https://huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0},
  note        = {Stage 1 Pretraining Technical Report}
}
```

---

## References

1. Y. Zhou, J. Shang, T. Wang, C. Zheng, Z. Liu, W. Chang, S. Wang, and D. Yu. *ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction.* arXiv:2610.24766, 2026. [https://arxiv.org/abs/2610.24766](https://arxiv.org/abs/2610.24766)
2. X. Cheng, R. Tian, W. Zeng, D. Dai, Q. Chen, B. Wang, et al. *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models.* arXiv:2601.07372, 2026. [https://arxiv.org/abs/2601.07372](https://arxiv.org/abs/2601.07372)
3. Z. Huang, Y. Bao, Q. Min, S. Chen, R. Guo, H. Huang, D. Zhu, Y. Zeng, B. Wu, X. Zhou, and S. Qiao. *UltraMemV2: Memory Networks Scaling to 120B Parameters with Superior Long-Context Learning.* arXiv:2508.18756, 2025. [https://arxiv.org/abs/2508.18756](https://arxiv.org/abs/2508.18756)
4. Z. Huang, Q. Min, H. Huang, D. Zhu, Y. Zeng, R. Guo, and X. Zhou. *Ultra-Sparse Memory Network.* ICLR 2025, arXiv:2411.12364. [https://arxiv.org/abs/2411.12364](https://arxiv.org/abs/2411.12364)
5. S. Yang, J. Kautz, and A. Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025, arXiv:2412.06464. [https://arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)
6. R.-J. Zhu, Z. Wang, K. Hua, T. Zhang, Z. Li, H. Que, et al. *Scaling Latent Reasoning via Looped Language Models.* arXiv:2510.25741, 2025. [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741)
7. Z. Li, L. Liu, C. Liang, W. Chen, and T. Zhao. *NorMuon: Making Muon More Efficient and Scalable.* arXiv:2510.05491 (ICML 2026 Spotlight), 2025. [https://arxiv.org/abs/2510.05491](https://arxiv.org/abs/2510.05491)
8. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024. [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)
9. S. Hu, Y. Tu, X. Han, C. He, G. Cui, X. Long, Z. Zheng, et al. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* arXiv:2404.06395, 2024. [https://arxiv.org/abs/2404.06395](https://arxiv.org/abs/2404.06395)
10. SemiAnalysis. *NVIDIA B300 Chip Architecture and Specifications (InferenceX).* [https://inferencex.semianalysis.com/chips/b300](https://inferencex.semianalysis.com/chips/b300)
11. Dao-AILab. *QuACK: High-Performance GPU Kernels.* [https://github.com/Dao-AILab/quack](https://github.com/Dao-AILab/quack)
12. LinkedIn. *Liger-Kernel: Efficient Triton Kernels for LLM Training.* [https://github.com/linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel)

---

## License

The license terms for `Cortex-OSS-Flash-1.0` (model weights, tokenizer, architecture code, and training recipes) will be finalized and published upon open-source weight release.
