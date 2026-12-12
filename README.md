<div align="center">

# Cortex-OSS-Flash-1.0

### An 11.67B Dual-Axis Sparse, Reversible Looped Language Model with 170M Active Dense Parameters

**PRATYUSH BHARDWAJ** · *Cortex Intelligence*

<p align="center">
  <img src="https://img.shields.io/badge/Status-70.82B%20Tokens%20%7C%20Stage%201-B45309?style=for-the-badge" alt="Status: 70.82B Tokens | Stage 1" />
  <img src="https://img.shields.io/badge/Params-11.67B%20Total%20%7C%20170M%20Active-183A60?style=for-the-badge" alt="Params: 11.67B Total | 170M Active" />
  <img src="https://img.shields.io/badge/Throughput-496.6k%20B300%20%7C%20188k%20MI300X-0F766E?style=for-the-badge" alt="Throughput: 496.6k B300 | 188k MI300X" />
</p>
<p align="center">
  <a href="paper/cortex_oss_flash_1_0.pdf"><img src="https://img.shields.io/badge/Technical%20Report-PDF%20(16%20pages)-2563AF?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Technical Report PDF" /></a>
  <a href="paper/cortex_oss_flash_1_0.tex"><img src="https://img.shields.io/badge/LaTeX%20Source-Pure%20TikZ%2FPGFPlots-0F766E?style=flat-square&logo=latex&logoColor=white" alt="LaTeX Source" /></a>
  <a href="https://huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0"><img src="https://img.shields.io/badge/Hugging%20Face-Cortex--OSS--Flash--1.0-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Model Repo" /></a>
</p>

<p align="center">
  <a href="#key-highlights">Highlights</a> ·
  <a href="#architecture-specification">Architecture</a> ·
  <a href="#stage-1-data-mix">Data Mix</a> ·
  <a href="#single-gpu-blackwell-ultra-b300--mi300x-efficiency">B300 & MI300X</a> ·
  <a href="#solving-unseen-loop-drift-tbptt3--contraction-cap">Loop Drift Fix</a> ·
  <a href="#full-split-benchmarks-786b--4181b--7082b-tokens">70.82B Benchmarks</a> ·
  <a href="#memory-ablation-study-v9-16l">Memory Ablation</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

> [!NOTE]
> **Active Stage 1 Pretraining Update (`Step 270,153 · 70.82B Tokens`):** `Cortex-OSS-Flash-1.0` has completed **70.82B tokens** of pure lossless BF16 Stage 1 pretraining (`4× A100` → `1× NVIDIA B300` → `1× AMD MI300X`) toward a `200B`-token target, with live checkpoints published openly at [huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0](https://huggingface.co/Cortex-Intelligence/Cortex-OSS-Flash-1.0). All benchmarks below reflect un-cooled Stage 1 checkpoints (prior to WSD LR cooldown and Stage 2 SFT/reasoning adaptation).

![Macro Architecture](assets/fig1_macro_arch.png)

---

## Key Highlights

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Parameters** | **~11.67B** | `11.50B` (`98.5%`) dual-axis conditional sparse memory |
| **Active Dense Backbone** | **~170M** (`1.5%`) | Reversible dual-stream topology (`2 × 1,024 = 2,048`) |
| **Stage 1 Progress** | **70.82B Tokens** | `Step 270,153`, lossless BF16 (`4× A100` → `1× B300` → `1× MI300X`) |
| **Single-GPU Throughput** | **496.6k B300 / 188k MI300X** | `1.47×` vs. `4× A100` on B300 (`~$0.63/1B tok`); `2.6×` ROCm kernel lift on MI300X |
| **Deep-Loop Stability (`40L`)** | **−45.38 PPL on GSM8K** | `32L/40L` collapse eliminated via `TBPTT=3` + `10×` contraction cap + `LR_MULT=0.08` |
| **Best Perplexity (`16L`)** | **4.14 Code / 7.55 Math** | All-time bests at `70.82B` across WikiText-2 (`31.42`), GSM8K (`7.55`), HumanEval (`4.14`), LAMBADA (`22.54`) |
| **Inference Speed (`RTX PRO 6000`)** | **56.9 / 29.6 / 20.1 tok/s** | Native BF16 (`23.24 GB` VRAM) at `8L / 16L / 24L` |
| **Memory Ablation (`v9`, `16L`)** | **−45.7% WT2 / −37.5% Code** | `Engram (1.5B)` + `UltraMemV2 (10.0B)` additive & specialized (`+5.97` super-additive ARC-C) |

- **Decoupled Memory & Reasoning:** Splits factual storage across a **1.50B Engram** static local $N$-gram lookup table (`11.72M × 128`) and a **10.00B UltraMemV2** dynamic semantic product-key memory (`19.53M × 512`) queried via Tucker-Decomposed Query-Key Retrieval (**TDQKR**) with auxiliary-loss-free bias balancing.
- **Exact Orthogonal Memory Injection (`OrthoInj + ZOH`):** Closed-form orthogonal component replacement ($y = u + (1 - p)q$, with $y - q \perp q$ as $\varepsilon \to 0$) prevents constructive interference across recurrent loop iterations, backed by a 1,024-CTA fused analytical backward kernel (`< 6.4 ms`).
- **Solved Unseen-Loop Drift (`8L–40L`):** Diagnosed spectral-radius amplification ($\sigma^k$) in weight-tied reversible loops under `TBPTT ≥ 4` and eliminated `32L/40L` collapse completely using **`TBPTT = 3`**, **`10×` stronger contraction cap (`STEP_RMS_CAP_COEFF = 0.03`)**, and **`LR_MULT = 0.08`**, running **60,000 consecutive crash-free steps** (`55.1B → 70.82B`).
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
| **Loop Distribution (Stage 1)** | `K ∈ {3, 4, 5, 7}` | `P(K) = (0.38, 0.34, 0.23, 0.05)` → `E[K] = 4.00`, **mean `10.00L`**, **`TBPTT = 3`** (from `52.2B+`) |
| **Dense 2D Optimizer** | **NorMuon** (29 matrices) | Non-shared `1.0e-2` / Shared core `6.0e-3`, `β_row = 0.95`, cautious `wd = 0.01` (`O ⊙ W ≥ 0`) |
| **1D / Norm / Router / Emb.** | **FP32 AdamW** | Base peak LR `1.5e-3`, full FP32 master weights & moments |
| **Sparse Table LRs** | **Sparse AdamW** (`wd = 0.0`) | Engram **`2.5×`** base LR · UltraMemV2 **`5.0×`** base LR (`bias γ = 3.5e-2`, clamp `[-2.5, 2.5]`, cap `6.0×`) |
| **LR Schedule** | **WSD** (`200B` horizon) | `2,000`-step linear warmup → stepped constant plateau (`1.0 → 0.5 → 0.20 → 0.08`) → WSD cooldown |
| **Global Batch** | `262,144` tok/step | `global_B = 256`, `seq_len = 1,024` |

### Composite Training Objective

```text
L_total = L_lm + λ_echo · L_echo + λ_mid · L_mid + λ_mono · max(0, L_lm - sg(L_mid) + 0.01) + c_cap · L_contract + L_aux
```

![UltraMemV2 TDQKR and OrthoInj + ZOH Pipeline](assets/fig2_tdqkr.png)

![Parameter and Per-Token FLOPs Disaggregation](assets/fig3_flops_params.png)

---

## Stage 1 Data Mix

The Stage 1 corpus comprises **2,596 pre-shuffled Parquet shards** sampled at `262,144 tokens/step` (`B = 256, T = 1,024`) with exact `(file_idx, row_group_idx, doc_in_rg)` resume cursors.

| Dataset Source | Mix (%) | Shards | FIM Rate | Domain / Filtering Specification |
| :--- | ---: | ---: | ---: | :--- |
| `fineweb_edu` (FineWeb-Edu) | **43.6%** | 808 | 5–10% | Educational web text |
| `ultradata_stack_v3_l2` (UltraData-Stack-v3-L2) | **21.8%** | 255 | **25–50%** | 11 programming languages, `quality_score ≥ 5.0` (boundary-safe FIM) |
| `nemotron_cc_math_4plus` (Nemotron-CC-Math-4plus) | **13.6%** | 46 | 5–10% | Filtered mathematical web corpus |
| `scibase_filtered` (SciBase Filtered) | **9.1%** | 12 | 5–10% | Filtered scientific articles & STEM prose |
| `sangraha_ver_rom` (Sangraha Verified+Romanized) | **6.4%** | 1,434 | 5–10% | 37 Indic verified + Romanized language buckets |
| `wikipedia_en` (Wikipedia EN) | **5.5%** | 41 | 5–10% | English encyclopedic articles |
| **Total Stage 1 Mix** | **100.0%** | **2,596** | `25%` code / `5%` other (`41.8B+`) | `50/50` PSM/SPM Fill-in-the-Middle split |

- **FIM Delimiter Token IDs:** `<|endoftext|> = 49024`, `<|fim_pre|> = 49036`, `<|fim_mid|> = 49037`, `<|fim_suf|> = 49038` (`50/50` PSM/SPM split). Lowering code FIM from `50% → 25%` after `41.8B` tokens drove HumanEval left-to-right PPL down from `5.28 → 4.14`.

---

## Single-GPU Blackwell Ultra (B300) & MI300X Efficiency

Stage 1 scaled continuously across three hardware phases in pure lossless BF16:
1. **`0 → 7.86B` (`Steps 1–30,000`):** `4× NVIDIA A100-80GB` (`338.9k tok/s` median, `~28%` MFU).
2. **`7.86B → 41.81B` (`Steps 30,001–159,478`):** `1× NVIDIA B300 SXM6 AC` (`496.6k tok/s` profiled, `504.3k` peak, `$1.13/hr` spot, `~$0.63 / 1B tokens`).
3. **`41.81B → 70.82B` (`Steps 159,479–270,153`):** `1× AMD Instinct MI300X` (`192 GB` HBM3, ROCm). Profiling uncovered two ROCm-specific bottlenecks—`537.1 ms` in `2×2` recursive `rocBLAS` triangular-inversion `bmm` calls and `342.1 ms` in cross-XCD `tl.atomic_add` UltraMemV2 scatter gradients. Replacing them with a **fused `64×64` Neumann-doubling Triton inverse (`INV64`)** and a **zero-atomic CSR sorted-row scatter (`244.6×` faster: `685.0 ms → 2.8 ms`)** lifted live MI300X throughput from **`71.3k → 184k–188k tok/s` (`2.6×`)**.

### Throughput Optimization Ladder (`B300` & `MI300X`)

| Configuration | Step Time | Throughput (tok/s) | Peak VRAM | Key Optimization Delta |
| :--- | ---: | ---: | ---: | :--- |
| `4× A100-80GB` (median) | `~774 ms` | **338,850** | sharded | `n = 1,547` steps (`p90: 347.0k`, `~28%` MFU) |
| `1× B300 v1 → v3.1` (`B = 256`) | `880 → 545.9 ms` | `296k → 480,189` | `147.3 GiB` | FA4 + QuACK CE + BTHD zero-copy + coalesced SWGDN2 + TDQKR gather-dot |
| **`1× B300 v4` (profiled / peak)** | **`527.9 ms`** | **`496,611` (`504.3k`)** | `147.3 GiB` | Vectorized SWGDN2 + 1-pass FP16 radix bias+topk + 1024-CTA OrthoInj (`1.47×` vs `4× A100`) |
| `1× MI300X` (unpatched ROCm) | `1,837.9 ms` | `71,300` | `192 GB` | `537 ms` `2×2` rocBLAS `bmm` + `342 ms` cross-XCD atomic scatter |
| **`1× MI300X` (`mi300x_opt_patches`)** | **`~1,400 ms`** | **`184,000–188,000`** | `192 GB` | Fused `INV64` Triton (`1.94e-7` err) + zero-atomic CSR scatter (`244.6×` faster) |

![B300 Throughput Ladder and Stacked CUDA Kernel Breakdown](assets/fig4_hw_speedup.png)

---

## Solving Unseen-Loop Drift (`TBPTT=3` + Contraction Cap)

At `41.81B` tokens (`TBPTT = 2`), unseen `32L` and `40L` extrapolation collapsed sharply on math and code (`GSM8K 40L: 54.22 PPL`, `HumanEval 32L: 39.86 PPL`). Increasing truncation depth exposed an eigenmode resonance failure unique to weight-tied reversible loops: if a single Jacobian singular value drifts to $\sigma > 1$, backprop through $J^k$ amplifies that mode as $\sigma^k$, and **NorMuon** orthogonalizes the resonant sum to full-strength updates.

| Ablation Run (`41.8B → 70.8B`) | `TBPTT` | `STEP_RMS_CAP_COEFF` | `LR_MULT` | Observed Outcome |
| :--- | :---: | :---: | :---: | :--- |
| Run 1 (`159.5k → 162k`) | `7` (full) | `0.003` | `0.50` | Immediate `40L` drop (`33.8 → 19.2`), then blew up in `~2k` steps |
| Run 2 (`159.5k → 165k`) | `7` (full) | `0.003` | `0.25` | New `40L` record (`18.06`), then `StepRMS` & `gCore` drifted in `~5k` steps |
| Run 3 (`180k → 199k`) | `4` | `0.003` | `0.25 / 0.125` | Slowed `2×`, still broke `StepRMS > 2.0` after `~7k–12k` steps |
| **Run 4 (`199k → 270.1k`, Final)** | **`3`** | **`0.03` (`10×`)** | **`0.20 → 0.08`** | **60,000 crash-free steps (`55.1B → 70.82B`); `40L` collapse completely gone** |

- **Result:** Switching to **`B300_TBPTT_ITERS=3`**, **`B300_STEP_RMS_CAP_COEFF=0.03`**, and **`B300_LR_MULT=0.08`** locked `StepRMS` into `[0.44, 1.42]` across all depths (`8L–40L`) and dropped unseen `40L` GSM8K PPL by **`−45.38`** (`54.22 → 8.84`) and `32L` HumanEval PPL by **`−35.36`** (`39.86 → 4.50`).

![Deep-Loop Extrapolation Stability Before vs After Fix (41.81B vs 70.82B)](assets/fig7_deep_loop_stability.png)

---

## Full-Split Benchmarks (`7.86B → 41.81B → 70.82B` Tokens)

> All evaluations ran in native BF16 (`23.24 GB` VRAM) on a single **NVIDIA RTX PRO 6000 Blackwell** (`v3 / v4 / v5 / v6` on identical official splits: `609,777` PPL tokens, `39,160` zero-shot MC questions, and `1,319` GSM8K test problems). All checkpoints are **pure Stage 1 constant-LR pretraining** (pre-annealing, pre-SFT).

### 1. Multi-Domain Perplexity & BPB (`8L – 40L`)

| Dataset | Depth | `7.86B` (`v3`) | `41.81B` (`v4`) | **`70.82B` (`v5`)** | Δ (`41.8B → 70.8B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2** (`321K` tok) | `8L` | `34.05` (`1.2663`) | `34.11` (`1.2669`) | **`32.31`** (`1.2475`) | `−1.80` |
| | **`16L`** | `33.45` (`1.2598`) | `33.15` (`1.2566`) | **`31.42`** (`1.2373`) | **`−1.73`** |
| | `24L` | — | `35.42` (`1.2804`) | **`33.50`** (`1.2604`) | `−1.92` |
| | `32L` | — | `48.54` (`1.3935`) | **`34.17`** (`1.2675`) | **`−14.37`** |
| | `40L` | — | `54.79` (`1.4370`) | **`36.92`** (`1.2953`) | **`−17.87`** |
| **GSM8K Math** (`257K` tok) | `8L` | `8.96` (`1.1127`) | `8.61` (`1.0927`) | **`7.78`** (`1.0413`) | `−0.83` |
| | **`16L`** | `8.26` (`1.0717`) | `8.28` (`1.0727`) | **`7.55`** (`1.0257`) | **`−0.73`** |
| | `24L` | — | `10.10` (`1.1737`) | **`7.85`** (`1.0458`) | `−2.25` |
| | `32L` | — | `40.08` (`1.8730`) | **`7.94`** (`1.0513`) | **`−32.14`** |
| | `40L` | — | `54.22` (`2.0264`) | **`8.84`** (`1.1057`) | **`−45.38`** |
| **HumanEval Code** (`32K` tok) | `8L` | `5.18` (`0.7335`) | `5.47` (`0.7575`) | **`4.18`** (`0.6377`) | `−1.29` |
| | **`16L`** | `5.08` (`0.7249`) | `5.28` (`0.7415`) | **`4.14`** (`0.6337`) | **`−1.14`** |
| | `24L` | — | `6.14` (`0.8088`) | **`4.37`** (`0.6570`) | `−1.77` |
| | `32L` | — | `39.86` (`1.6428`) | **`4.50`** (`0.6701`) | **`−35.36`** |
| | `40L` | — | `25.30` (`1.4402`) | **`4.71`** (`0.6908`) | **`−20.59`** |

*(Values shown as `PPL (BPB)`. `StepRMS` at `70.82B` remained bounded across all depths: `~1.31–1.42` at `8L`, `~0.56–0.62` at `16L`, `~0.44–0.48` at `32L`, `~0.97–1.02` at `40L`.)*

### 2. Full-Split Zero-Shot Benchmarks (`n = 39,160` Official Questions, `16L`)

| Benchmark (`N`) | `7.86B` (`16L`) | `41.81B` (`16L`) | **`70.82B` (`16L`)** | `70.82B` (`8L` / `24L`) |
| :--- | :---: | :---: | :---: | :---: |
| **ARC-Easy** (`2,376`, `acc / norm`) | `53.83 / 48.86` | `57.07 / 53.16` | `55.98 / 51.89` | `51.98 / 50.21` (`norm`) |
| **ARC-Challenge** (`1,172`, `acc / norm`) | `24.06 / 26.02` | `25.34 / 29.86` | `24.74 / 27.90` | `26.71 / 27.05` (`norm`) |
| **PIQA** (`1,838`, `acc / norm`) | `60.88 / 59.41` | `63.17 / 61.86` | `63.00 / 60.34` | `59.30 / 59.85` (`norm`) |
| **HellaSwag** (`10,042`, `acc / norm`) | `28.77 / 31.25` | `29.46 / 32.68` | **`29.67 / 32.67`** | `32.21 / 32.84` (`norm`) |
| **WinoGrande** (`1,267`, `acc / norm`) | `50.75 / 50.20` | `49.17 / 48.46` | `48.86 / 48.46` | `47.59 / 48.78` (`acc`) |
| **BoolQ** (`3,270`, `acc / norm`) | `61.04 / 62.17` | `47.34 / 61.44` | `56.27 / 61.90` | `57.46 / 57.52` (`acc`) |
| **MMLU** (`14,042`, `acc` / STEM) | `25.65` | `25.48` (`26.61`) | `24.65` (`23.88`) | `24.86 / 24.70` (`acc`) |
| **LAMBADA** (`5,153`, `acc` / PPL) | `21.11` (`23.50`) | `21.15` (`23.94`) | **`21.52` (`22.54`)** | `20.55 / 21.31` (`acc`) |
| **6-Task Open-LLM Avg** | `46.22` | `45.68` | **`46.32`** | `8L: 40.08` / `24L: 40.28` *(8-task)* |

### 3. GSM8K Generative Diagnostics (`n = 1,319`, `70.82B`): `v5` 1-Shot vs. `v6` 0-Shot + `rep_penalty=1.15`

| Depth | `v5` 1-Shot (`strict / flex`) | **`v6` 0-Shot + `rep=1.15` (`strict / flex`)** | `v6` Correct (`n = 1,319`) | Decode Speed (`RTX PRO 6000`) |
| :--- | :---: | :---: | :---: | :---: |
| **`8L`** | `0.08% / 0.38%` | `0.00% / 1.97%` | `26 / 1,319` | `53.6–56.9 tok/s` |
| **`16L`** | `0.08% / 0.68%` | **`0.00% / 2.43%`** | **`32 / 1,319`** | `29.6 tok/s` |
| **`24L`** | `0.08% / 0.45%` | `0.00% / 1.90%` | `25 / 1,319` | `20.1 tok/s` |

- **Honest Diagnostic Summary:** Removing the 1-shot demo (`#### 73` greedy copy trap) and adding `repetition_penalty = 1.15` **tripled `16L` flex EM (`0.68% → 2.43%`)** and fixed prose repetition loops cleanly (while Python `binary_search` and FIM `fibonacci` generate valid code). Remaining GSM8K failures reflect un-annealed Stage-1 base-model priors (exam-worksheet continuation and arithmetic hallucinations) plus the extreme `~100:1` sparse-to-active parameter ratio—consistent with `135M–1B` base models prior to WSD cooldown and Stage-2 math/CoT SFT (e.g., `SmolLM2-135M` scores `51.3%` WinoGrande and `1.4%` 5-shot GSM8K after `2T` tokens).

![Fixed Held-Out Validation Loss Trajectory](assets/fig5_val_curve.png)

![8L to 16L Test-Time Depth Scaling](assets/fig6_depth_scaling.png)

---

## Memory Ablation Study (`v9`, `16L`)

To verify that the `111M` looped dense core is not running alone while the `11.5B` sparse tables sit idle, we ran a 4-way memory ablation (`v9`, `642.1s` / ~10.7 min). Startup logit checks confirmed both memory toggles fired cleanly (`max|full - engram_only| = 8.64`, `max|engram_only - no_memory| = 8.00`, `max|full - no_memory| = 9.11`).

**Verdict:** The `111M` core is heavily dependent on both memory tables, and **Engram (`1.5B`)** + **UltraMemV2 (`10.0B`)** combine additively—and on ARC-Challenge, **super-additively**—with clear functional specialization.

![4-Way Memory Ablation Perplexity at 16L](assets/fig8_memory_ablation_ppl.png)

### 1. Perplexity & BPB at `16L` (Identical `stride=512` Evaluator)

| Dataset (`16L`) | Pure `111M` Core | UltraMem Only | Engram Only | **Full (`Eng + UM`)** | Total Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 PPL** | `41.15` (`1.3252`) | `33.95` (`1.2566`) | `26.46` (`1.1678`) | **`22.34`** (`1.1075`) | **`−45.7%`** |
| **GSM8K PPL** | `8.17` (`1.0626`) | `7.41` (`1.0132`) | `6.86` (`0.9738`) | **`6.40`** (`0.9387`) | **`−21.7%`** |
| **HumanEval Code** | `6.66` (`0.8424`) | `5.16` (`0.7287`) | `5.42` (`0.7511`) | **`4.16`** (`0.6328`) | **`−37.5%`** |

*(Pure `111M` core across depths: WikiText-2 `8L 41.80 → 16L 41.15 → 24L 49.06`; GSM8K `8.39 → 8.17 → 11.25`; HumanEval `6.83 → 6.66 → 7.75`—the looped core still benefits from `16L` even with zero memory, though it degrades faster at `24L` without the tables.)*

### 2. Full-Split Zero-Shot Benchmarks at `16L` (`39,160` Questions)

| Benchmark (`16L`) | Pure `111M` Core | UltraMem Only | Engram Only | **Full (`Eng + UM`)** | Δ (`Core → Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARC-Easy** (`acc / norm`) | `46.13 / 41.96` | `50.21 / 46.13` | `52.61 / 47.81` | **`55.98 / 51.89`** | **`+9.93` (`norm`)** |
| **ARC-Challenge** (`acc / norm`) | `20.22 / 21.93` | `22.44 / 24.57` | `20.99 / 24.32` | **`24.74 / 27.90`** | **`+5.97` (`norm`)** |
| **PIQA** (`acc / norm`) | `57.40 / 56.47` | `59.41 / 57.89` | `61.48 / 58.92` | **`63.00 / 60.34`** | **`+3.87` (`norm`)** |
| **HellaSwag** (`acc / norm`) | `27.89 / 29.66` | `28.75 / 31.12` | `28.66 / 30.69` | **`29.67 / 32.67`** | **`+3.01` (`norm`)** |
| **WinoGrande** (`acc`) | `52.41` | `51.62` | `50.28` | `48.86` | `−3.55` *(near chance)* |
| **BoolQ** (`acc`) | `61.44` | `57.00` | `60.64` | `56.27` | `−5.17` *(yes/no prior)* |
| **MMLU** (`acc`) | `22.88` | `23.51` | `23.57` | **`24.65`** | **`+1.77`** |
| **LAMBADA** (`acc / PPL`) | `16.57%` (`54.48`) | `18.18%` (`38.59`) | `19.54%` (`33.33`) | **`21.52%`** (`22.54`) | **`+4.95 / −58.6%` PPL** |
| **8-Task Std / Chance-Adj** | `37.91 / 9.89` | `38.75 / 10.62` | `39.47 / 11.80` | **`40.51 / 12.74`** | **`+2.60 / +2.85`** |
| **6-Task Open-LLM Avg** | `43.98` | `44.72` | `45.44` | **`46.32`** | **`+2.34`** |

![Functional Specialization: Engram vs. UltraMemV2](assets/fig9_memory_specialization.png)

### 3. Clear Division of Labor Between Engram & UltraMemV2

- **Engram (`1.5B`) dominates local $N$-gram fluency and lexical recall:** Larger solo gains on WikiText-2 (`−14.69` vs. `−7.20`), LAMBADA (`+2.97` vs. `+1.61`), ARC-Easy (`+5.85` vs. `+4.17`), and PIQA (`+2.45` vs. `+1.42`).
- **UltraMemV2 (`10.0B`) dominates deeper semantic, factual, and code retrieval:** Outperforms Engram solo on HumanEval Code PPL (`5.16` vs. `5.42`), ARC-Challenge (`24.57` vs. `24.32`), and HellaSwag (`31.12` vs. `30.69`).
- **Factual knowledge lives in UltraMemV2 (`16L`, `rep=1.15`):** On *"The theory of general relativity ... describes gravity as"*, both **Full** and **UltraMem Only** recall *"the curvature of spacetime"*, whereas **Engram Only** and **Pure `111M` Core** both lose the fact and hallucinate *"a force that causes the universe to be constantly changing / in motion"*.
- **Code needs both tables together:** Only **Full (`Eng + UM`)** writes a valid `binary_search`; turning off either Engram (`return -1` loop) or UltraMem (`if arr == target: return -1 else: return arr[0] + 1`) breaks it completely.

---

## Repository Structure & Compiling the Paper

```text
CORTEX-OSS-FLASH-1.0/
├── README.md                              # Project overview, specifications, and 70.82B benchmarks
├── CITATION.cff                           # Citation metadata (CFF 1.2.0)
├── .gitignore                             # LaTeX, Python, and checkpoint ignores
├── assets/                                # 200-DPI PNG figures for README & web display
│   ├── fig1_macro_arch.png
│   ├── fig2_tdqkr.png
│   ├── fig3_flops_params.png
│   ├── fig4_hw_speedup.png
│   ├── fig5_val_curve.png
│   ├── fig6_depth_scaling.png
│   ├── fig7_deep_loop_stability.png
│   ├── fig8_memory_ablation_ppl.png
│   └── fig9_memory_specialization.png
├── paper/
│   ├── cortex_oss_flash_1_0.pdf           # Compiled 16-page technical report (Dec 11, 2026)
│   ├── cortex_oss_flash_1_0.tex           # Self-contained pure-TikZ/PGFPlots LaTeX source
│   └── figures/                           # Standalone vector PDF figures
│       ├── fig1_macro_arch.pdf ... fig7_deep_loop_stability.pdf
└── scripts/
    └── generate_figures.py                # Reproducible matplotlib figure generator
```

### Compiling the Technical Report

`paper/cortex_oss_flash_1_0.tex` is strictly self-contained using standard TeX Live packages (pure TikZ/PGFPlots—no external assets or custom `.sty` files required):

```bash
cd paper
lualatex -interaction=nonstopmode cortex_oss_flash_1_0.tex
lualatex -interaction=nonstopmode cortex_oss_flash_1_0.tex
```

---

## Roadmap

- [x] **Architecture & Kernels (`v1 → v4` + MI300X):** Dual-axis Engram (`1.50B`) + UltraMemV2 (`10.00B`), `496.6k tok/s` (`504.3k` peak) on `1× NVIDIA B300`, and `188k tok/s` (`2.6×` ROCm lift) on `1× AMD MI300X`.
- [x] **Stage 1 Through `70.82B` Tokens (`Step 270,153`):** Solved `32L/40L` unseen-loop drift (`TBPTT=3` + `10×` contraction cap + `LR_MULT=0.08`) and published full `39,160`-question zero-shot + GSM8K `v5/v6` evaluations.
- [x] **4-Way Memory Ablation (`v9`, `16L`):** Verified additive & super-additive (`ARC-C +5.97`) synergy and clear lexical (`Engram`) vs. factual/code (`UltraMemV2`) specialization across `39,160` zero-shot questions.
- [ ] **Diagnostic WSD Cooldown Branch (`~4B` tokens):** Decay `LR 0.08 → 0.005` on a high-quality math/code/textbook mix to measure true post-annealing MCQ & reasoning lift before committing `130B` more Stage 1 tokens.
- [ ] **Stage 2 Context Extension (`4K`, `SWA=1024`) & CoT SFT / Verifiable RL:** Extend context, concentrate Indic data on Hindi/Hinglish, and train `Cortex-OSS-Flash-1.0-Instruct` + Sparse Memory Finetuning (SMF) continual-learning benchmarks.
- [ ] **Cortex v2 Exploration:** Evaluate a wider active core (`~300M–500M` active) paired with `3B–6B` sparse memory and contractive depth-attention carryover.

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
  note        = {Stage 1 Pretraining Technical Report (70.82B Tokens)}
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
10. *Parcae: Contractive Dynamics for Stable Deep Looped Transformers.* arXiv:2604.12946, 2026. [https://arxiv.org/abs/2604.12946](https://arxiv.org/abs/2604.12946)
11. *Sparse Memory Finetuning.* arXiv:2510.15103, 2025. [https://arxiv.org/abs/2510.15103](https://arxiv.org/abs/2510.15103)
12. SemiAnalysis. *NVIDIA B300 Chip Architecture and Specifications (InferenceX).* [https://inferencex.semianalysis.com/chips/b300](https://inferencex.semianalysis.com/chips/b300)
13. Dao-AILab. *QuACK: High-Performance GPU Kernels.* [https://github.com/Dao-AILab/quack](https://github.com/Dao-AILab/quack)
14. LinkedIn. *Liger-Kernel: Efficient Triton Kernels for LLM Training.* [https://github.com/linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel)

---

## License

The license terms for `Cortex-OSS-Flash-1.0` (model weights, tokenizer, architecture code, and training recipes) will be finalized and published upon open-source weight release.
