#!/usr/bin/env python3
"""
Generate all 6 publication-grade figures for Cortex-OSS-Flash-1.0.

Outputs both 200-DPI PNGs (assets/fig*.png) and vector PDFs (paper/figures/fig*.pdf)
using a unified academic color palette matching the technical report.
"""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

# -----------------------------------------------------------------------------
# Palette & Global Styling
# -----------------------------------------------------------------------------
NAVY = "#183A60"
BLUE = "#2563AF"
TEAL = "#0F766E"
AMBER = "#B45309"
CORAL = "#BC423E"
PURPLE = "#6D4BA3"
SLATE = "#5A6573"
LIGHT_SLATE = "#94A3B8"
BG = "#F4F7FB"
BORDER = "#CBD5E1"
TEAL_BG = "#E6F4F1"
BLUE_BG = "#E8F0FA"
AMBER_BG = "#FEF3E2"
PURPLE_BG = "#F1ECF9"
CORAL_BG = "#FDECEC"
WHITE = "#FFFFFF"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.9,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "text.color": NAVY,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
PDF_DIR = ROOT / "paper" / "figures"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_path = ASSETS_DIR / f"{stem}.png"
    pdf_path = PDF_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {png_path.name} ({png_path.stat().st_size // 1024} KB) & {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")


def draw_box(ax, x, y, w, h, fc=WHITE, ec=NAVY, lw=1.35, ls="-", r=0.16, zorder=3, shadow=False):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.05, y - 0.05), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor="#DCE4EE", edgecolor="none", alpha=0.65, zorder=zorder - 1
        )
        ax.add_patch(sh)
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, p1, p2, color=NAVY, lw=1.45, ls="-", rad=0.0, ms=12, zorder=4, style="-|>"):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)
    return arr


def draw_poly_arrow(ax, pts, color=NAVY, lw=1.45, ls="-", ms=12, zorder=4):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


# =============================================================================
# FIGURE 1: Macro Reversible Looped Architecture + ECHO-1
# =============================================================================
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(16.8, 7.25))
    ax.set_facecolor(WHITE)
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(-0.25, 19.35)
    ax.set_ylim(-2.45, 5.88)
    ax.axis("off")

    # Title banner
    ax.text(9.55, 5.52, "Cortex-OSS-Flash-1.0  —  Macro Reversible Looped Architecture & ECHO-1 Self-Recursion",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(9.55, 5.14, "11.67B total parameters  |  170M active dense (1.5%)  |  11.50B dual-axis sparse memory (98.5%)  |  1.013 GFLOPs / token (mean 10L)",
            ha="center", va="center", fontsize=8.8, color=SLATE)

    # Outer dashed frame for Weight-Tied Reversible Reasoning Core (generous top header space)
    draw_box(ax, 5.55, -0.05, 7.35, 4.12, fc=BG, ec=BLUE, lw=1.6, ls=(0, (5, 3)), r=0.22, zorder=1)
    ax.text(9.225, 3.82, "Weight-Tied Reversible Reasoning Core", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=NAVY, zorder=2)
    ax.text(9.225, 3.53, r"$K \in \{3,4,5,7\},\ \mathbb{E}[K]=4.00$   |   mean 10.00L   |   TBPTT = 2",
            ha="center", va="center", fontsize=7.6, color=SLATE, zorder=2)

    # 1. Input Tokens
    draw_box(ax, 0.02, 1.38, 1.34, 1.04, fc=BG, ec=NAVY, lw=1.35, r=0.14, shadow=True)
    ax.text(0.69, 2.02, "Input\nTokens", ha="center", va="center", fontsize=8.9, fontweight="bold", color=NAVY)
    ax.text(0.69, 1.56, r"$B{=}256,\ T{=}1024$", ha="center", va="center", fontsize=6.7, color=SLATE)

    # 2. Token Embedding (widened for generous padding)
    draw_box(ax, 1.68, 1.24, 1.92, 1.32, fc=WHITE, ec=NAVY, lw=1.35, r=0.14, shadow=True)
    ax.text(2.64, 2.22, "Token Emb.", ha="center", va="center", fontsize=8.9, fontweight="bold", color=NAVY)
    ax.text(2.64, 1.90, "tok_emb.weight", ha="center", va="center", fontsize=6.9, family="monospace", color=BLUE)
    ax.text(2.64, 1.60, r"$V=49{,}152$ ($35{,}574$ can.)", ha="center", va="center", fontsize=6.2, color=SLATE)
    ax.text(2.64, 1.38, r"$D_{\mathrm{vocab}}=1{,}024$", ha="center", va="center", fontsize=6.4, color=SLATE)

    # 3. Engram 1.50B (widened below Token Emb)
    draw_box(ax, 1.46, -1.35, 2.36, 1.04, fc=TEAL_BG, ec=TEAL, lw=1.4, r=0.14, shadow=True)
    ax.text(2.64, -0.58, "Engram  (1.50B)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=TEAL)
    ax.text(2.64, -0.87, r"$8 \times 1.46\mathrm{M} \times 128$ ($N$-gram)", ha="center", va="center", fontsize=6.7, color=NAVY)
    ax.text(2.64, -1.14, "zero-init DWConv1d(k=4) + SiLU", ha="center", va="center", fontsize=6.1, color=SLATE)

    # 4. Prelude
    draw_box(ax, 3.94, 1.25, 1.18, 1.30, fc=BLUE_BG, ec=NAVY, lw=1.35, r=0.14, shadow=True)
    ax.text(4.53, 2.14, "Prelude", ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY)
    ax.text(4.53, 1.81, "Dual-stream", ha="center", va="center", fontsize=7.0, color=SLATE)
    ax.text(4.53, 1.55, r"split $(x_1, x_2)$", ha="center", va="center", fontsize=7.0, color=NAVY)
    ax.text(4.53, 1.35, r"$2 \times 1{,}024$", ha="center", va="center", fontsize=6.4, color=SLATE)

    # ---- Reversible Core Internals (shifted +0.30 right) ----
    dx = 0.30
    # Top rail (x1 stream) at y_c = 2.86
    draw_box(ax, 5.55 + dx, 2.53, 1.05, 0.66, fc=WHITE, ec=SLATE, lw=1.15, r=0.11)
    ax.text(6.075 + dx, 2.95, "FiLM", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(6.075 + dx, 2.69, r"$s_1, b_1$", ha="center", va="center", fontsize=7.0, color=SLATE)

    c_add1 = Circle((7.78 + dx, 2.86), 0.22, facecolor=WHITE, edgecolor=NAVY, linewidth=1.35, zorder=4)
    ax.add_patch(c_add1)
    ax.text(7.78 + dx, 2.86, "+", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY, zorder=5)

    draw_box(ax, 10.96 + dx, 2.51, 1.36, 0.70, fc=AMBER_BG, ec=AMBER, lw=1.2, r=0.11)
    ax.text(11.64 + dx, 2.96, r"Contraction $c_g$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=AMBER)
    ax.text(11.64 + dx, 2.68, r"step-RMS $[0.65, 1]$", ha="center", va="center", fontsize=6.3, color=SLATE)

    # Bottom rail (x2 stream) at y_c = 0.60
    draw_box(ax, 5.55 + dx, 0.27, 1.05, 0.66, fc=WHITE, ec=SLATE, lw=1.15, r=0.11)
    ax.text(6.075 + dx, 0.69, "FiLM", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(6.075 + dx, 0.43, r"$s_2, b_2$", ha="center", va="center", fontsize=7.0, color=SLATE)

    c_add2 = Circle((9.88 + dx, 0.60), 0.22, facecolor=WHITE, edgecolor=NAVY, linewidth=1.35, zorder=4)
    ax.add_patch(c_add2)
    ax.text(9.88 + dx, 0.60, "+", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY, zorder=5)

    draw_box(ax, 10.96 + dx, 0.25, 1.36, 0.70, fc=WHITE, ec=NAVY, lw=1.2, r=0.11)
    ax.text(11.64 + dx, 0.70, "Sandwich", ha="center", va="center", fontsize=7.7, fontweight="bold", color=NAVY)
    ax.text(11.64 + dx, 0.43, "RMSNorm", ha="center", va="center", fontsize=6.8, color=SLATE)

    # Middle coupling blocks at y_c = 1.73
    draw_box(ax, 6.72 + dx, 1.24, 2.12, 0.98, fc=BLUE_BG, ec=BLUE, lw=1.35, r=0.13, shadow=True)
    ax.text(7.78 + dx, 1.94, "SWGDN2-G1", ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
    ax.text(7.78 + dx, 1.67, "HiSA (SWA + MoLA)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE)
    ax.text(7.78 + dx, 1.40, r"4-tap | $W{=}256$, $M{=}16$", ha="center", va="center", fontsize=6.4, color=SLATE)

    draw_box(ax, 9.04 + dx, 1.24, 1.68, 0.98, fc=BLUE_BG, ec=BLUE, lw=1.35, r=0.13, shadow=True)
    ax.text(9.88 + dx, 1.91, "SwiGLU FFN", ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(9.88 + dx, 1.63, r"$H_{\mathrm{ffn}} = 2{,}688$", ha="center", va="center", fontsize=7.0, color=BLUE)
    ax.text(9.88 + dx, 1.39, r"learnable scale $\gamma_2$", ha="center", va="center", fontsize=6.4, color=SLATE)

    # UltraMemV2 -> OrthoInj+ZOH below core
    draw_box(ax, 5.28 + dx, -1.35, 2.42, 1.04, fc=TEAL_BG, ec=TEAL, lw=1.4, r=0.14, shadow=True)
    ax.text(6.49 + dx, -0.58, "UltraMemV2  (10.00B)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.text(6.49 + dx, -0.87, r"$H{=}2 \times 3{,}125^2 \times 512$ (TDQKR)", ha="center", va="center", fontsize=6.6, color=NAVY)
    ax.text(6.49 + dx, -1.14, "top-16/head  |  32 slots / chunk", ha="center", va="center", fontsize=6.2, color=SLATE)

    draw_box(ax, 8.04 + dx, -1.25, 1.66, 0.84, fc=WHITE, ec=TEAL, lw=1.35, r=0.12, shadow=True)
    ax.text(8.87 + dx, -0.70, "OrthoInj + ZOH", ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEAL)
    ax.text(8.87 + dx, -0.99, r"$y = u + (1{-}p)q$", ha="center", va="center", fontsize=6.7, color=NAVY)

    # Mid-Loop Probe below core (right)
    draw_box(ax, 10.14 + dx, -1.35, 2.40, 1.04, fc=PURPLE_BG, ec=PURPLE, lw=1.35, r=0.14, shadow=True)
    ax.text(11.34 + dx, -0.58, "Mid-Loop Exit Probe", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PURPLE)
    ax.text(11.34 + dx, -0.87, "rmid_loss (32 seqs)", ha="center", va="center", fontsize=6.8, family="monospace", color=NAVY)
    ax.text(11.34 + dx, -1.14, "Monotonicity hinge margin +0.01", ha="center", va="center", fontsize=6.2, color=SLATE)

    # 5. Coda
    draw_box(ax, 13.48, 1.18, 1.44, 1.44, fc=BLUE_BG, ec=NAVY, lw=1.4, r=0.14, shadow=True)
    ax.text(14.20, 2.22, "Coda", ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.text(14.20, 1.88, "Final block:", ha="center", va="center", fontsize=7.2, color=SLATE)
    ax.text(14.20, 1.60, r"$T_L = \mathrm{coda}[-1]$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=BLUE)
    ax.text(14.20, 1.34, r"$D_{\mathrm{total}}=2{,}048$", ha="center", va="center", fontsize=6.5, color=SLATE)

    # 6. Tied LM Head (NTP t+1)
    draw_box(ax, 15.96, 2.38, 3.04, 1.14, fc=WHITE, ec=NAVY, lw=1.4, r=0.14, shadow=True)
    ax.text(17.48, 3.18, "Tied LM Head  (t + 1)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(17.48, 2.88, "Shared tok_emb.weight", ha="center", va="center", fontsize=7.0, family="monospace", color=BLUE)
    ax.text(17.48, 2.59, r"$\mathcal{L}_{\mathrm{lm}}$ (256 seqs, QuACK CE)", ha="center", va="center", fontsize=6.7, color=SLATE)

    # 7. ECHO-1 Self-Recursion Head (t+2) (widened for generous padding)
    draw_box(ax, 15.96, 0.24, 3.04, 1.28, fc=AMBER_BG, ec=AMBER, lw=1.45, ls=(0, (4, 2.5)), r=0.14, shadow=True)
    ax.text(17.48, 1.20, "ECHO-1 Self-Recursion  (t + 2)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=AMBER)
    ax.text(17.48, 0.89, r"Reuses $T_L = \mathrm{coda}[-1]$ + tied emb.", ha="center", va="center", fontsize=6.8, color=NAVY)
    ax.text(17.48, 0.61, r"$b_{\mathrm{echo}}=32$ (12.5% batch), $\mathrm{dds}=1$", ha="center", va="center", fontsize=6.5, color=SLATE)
    ax.text(17.48, 0.38, "No detach on h_t (full grad flow)", ha="center", va="center", fontsize=6.4, fontweight="bold", color=AMBER)

    # ---- Arrows & Clean Routing ----
    draw_arrow(ax, (1.36, 1.90), (1.68, 1.90), color=NAVY, lw=1.5)
    draw_arrow(ax, (3.60, 1.90), (3.94, 1.90), color=NAVY, lw=1.5)

    # Engram -> Emb & Prelude
    draw_arrow(ax, (2.64, -0.31), (2.64, 1.24), color=TEAL, lw=1.35, ls=(0, (4, 2.5)))
    ax.text(2.73, 0.48, "N-gram\nlookup", ha="left", va="center", fontsize=6.4, color=TEAL)
    draw_poly_arrow(ax, [(3.82, -0.83), (4.53, -0.83), (4.53, 1.25)], color=TEAL, lw=1.3, ls=(0, (4, 2.5)))

    # Prelude -> split into x1, x2 (labels sit cleanly to left of dashed frame)
    ax.plot([5.12, 5.32], [1.90, 1.90], color=NAVY, lw=1.5)
    draw_poly_arrow(ax, [(5.32, 1.90), (5.32, 2.86), (5.55 + dx, 2.86)], color=NAVY, lw=1.5)
    draw_poly_arrow(ax, [(5.32, 1.90), (5.32, 0.60), (5.55 + dx, 0.60)], color=NAVY, lw=1.5)
    ax.text(5.32, 3.04, r"$x_1$", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)
    ax.text(5.32, 0.41, r"$x_2$", ha="center", va="top", fontsize=7.9, fontweight="bold", color=NAVY)

    # Top rail inside core
    draw_arrow(ax, (6.60 + dx, 2.86), (7.56 + dx, 2.86), color=NAVY, lw=1.45)
    ax.text(7.08 + dx, 3.01, r"$\tilde{x}_1$", ha="center", va="bottom", fontsize=7.6, color=NAVY)
    draw_arrow(ax, (8.00 + dx, 2.86), (10.96 + dx, 2.86), color=NAVY, lw=1.45)
    ax.text(9.35 + dx, 3.01, r"$\tilde{y}_1$", ha="center", va="bottom", fontsize=7.6, color=NAVY)

    # Bottom rail inside core
    draw_arrow(ax, (6.60 + dx, 0.60), (9.66 + dx, 0.60), color=NAVY, lw=1.45)
    ax.text(7.05 + dx, 0.43, r"$\tilde{x}_2$", ha="center", va="top", fontsize=7.6, color=NAVY)
    draw_arrow(ax, (10.10 + dx, 0.60), (10.96 + dx, 0.60), color=NAVY, lw=1.45)

    # Cross-coupling arrows inside core
    draw_poly_arrow(ax, [(6.98 + dx, 0.60), (6.98 + dx, 1.24)], color=BLUE, lw=1.35)
    draw_arrow(ax, (7.78 + dx, 2.22), (7.78 + dx, 2.64), color=BLUE, lw=1.35)
    draw_poly_arrow(ax, [(8.68 + dx, 2.86), (8.68 + dx, 2.40), (9.88 + dx, 2.40), (9.88 + dx, 2.22)], color=BLUE, lw=1.35)
    draw_arrow(ax, (9.88 + dx, 1.24), (9.88 + dx, 0.82), color=BLUE, lw=1.35)

    # UltraMemV2 -> OrthoInj+ZOH -> Core residual
    draw_arrow(ax, (7.70 + dx, -0.83), (8.04 + dx, -0.83), color=TEAL, lw=1.4)
    draw_poly_arrow(ax, [(8.87 + dx, -0.41), (8.87 + dx, 0.96), (8.36 + dx, 0.96), (8.36 + dx, 1.24)],
                    color=TEAL, lw=1.35, ls=(0, (4, 2.5)))

    # Mid-loop probe dotted tap
    draw_arrow(ax, (11.34 + dx, -0.05), (11.34 + dx, -0.31), color=PURPLE, lw=1.4, ls=(0, (2, 2)))

    # Core -> join -> Coda
    ax.plot([12.32 + dx, 13.14, 13.14], [2.86, 2.86, 1.90], color=NAVY, lw=1.5)
    ax.plot([12.32 + dx, 13.14, 13.14], [0.60, 0.60, 1.90], color=NAVY, lw=1.5)
    draw_arrow(ax, (13.14, 1.90), (13.48, 1.90), color=NAVY, lw=1.5)

    # K-loop loopback arrow over top of Core
    draw_poly_arrow(ax, [(12.50, 4.07), (12.50, 4.58), (5.95, 4.58), (5.95, 4.07)],
                    color=BLUE, lw=1.75, ms=13)
    ax.text(9.225, 4.72, r"K-Loop Recurrence ($k = 1 \dots K$): sinusoidal phase $2\pi$, $0.25\tanh$ FiLM, contraction reg. $0.01$",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.18", fc=BLUE_BG, ec=BLUE, lw=0.7))

    # Coda -> NTP & ECHO-1
    ax.plot([14.92, 15.40], [1.90, 1.90], color=NAVY, lw=1.5)
    draw_poly_arrow(ax, [(15.40, 1.90), (15.40, 2.95), (15.96, 2.95)], color=NAVY, lw=1.5)
    ax.text(15.42, 3.13, r"$h_{\mathrm{backbone}}$", ha="center", va="bottom", fontsize=7.1, color=NAVY)

    draw_poly_arrow(ax, [(15.40, 1.90), (15.40, 0.88), (15.96, 0.88)], color=AMBER, lw=1.5)
    ax.text(15.40, 0.67, r"$h_t[:32]$" + "\n(un-detached)", ha="center", va="top", fontsize=6.1, color=AMBER, fontweight="bold")

    # Dashed weight-reuse feedback from Coda T_L to ECHO-1
    draw_poly_arrow(ax, [(14.20, 1.18), (14.20, -0.58), (17.48, -0.58), (17.48, 0.24)],
                    color=AMBER, lw=1.35, ls=(0, (4, 2.5)))
    ax.text(15.84, -0.73, r"reuses $T_L = \mathrm{coda}[-1]$ (zero extra head params)",
            ha="center", va="top", fontsize=6.7, color=AMBER, fontweight="bold")

    # Bottom Legend Strip
    draw_box(ax, 0.45, -2.28, 18.20, 0.56, fc=BG, ec=BORDER, lw=1.0, r=0.10, zorder=1)
    leg_items = [
        (0.85, NAVY, "-", "Dense reversible stream (D_stream = 1,024)"),
        (5.70, TEAL, (0, (4, 2.5)), "Conditional sparse memory (11.50B, 98.5%)"),
        (10.50, BLUE, "-", "Shared-weight K-loop & coupling"),
        (14.35, AMBER, (0, (4, 2.5)), "ECHO-1 causal self-recursion (t+2)"),
    ]
    for lx, col, lstyle, label in leg_items:
        draw_arrow(ax, (lx, -2.00), (lx + 0.62, -2.00), color=col, lw=1.6, ls=lstyle, ms=10)
        ax.text(lx + 0.74, -2.00, label, ha="left", va="center", fontsize=7.6, color=NAVY)

    save_fig(fig, "fig1_macro_arch")


# =============================================================================
# FIGURE 2: UltraMemV2 TDQKR + OrthoInj + ZOH Pipeline
# =============================================================================
def make_fig2() -> None:
    fig, ax = plt.subplots(figsize=(16.6, 5.75))
    ax.set_facecolor(WHITE)
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(-0.25, 19.35)
    ax.set_ylim(-2.18, 4.15)
    ax.axis("off")

    ax.text(9.55, 3.82, "UltraMemV2 TDQKR Retrieval  &  Exact OrthoInj + ZOH Injection Pipeline",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color=NAVY)
    ax.text(9.55, 3.47, "10.00B product-key memory (2 × 3,125² × 512 BF16)  |  Auxiliary-loss-free bias balancing  |  Measured NVIDIA B300 kernel timings",
            ha="center", va="center", fontsize=8.6, color=SLATE)

    def step_badge(cx, num, title):
        ax.text(cx, 2.94, f"{num}. {title}", ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=SLATE,
                bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=BORDER, lw=0.75))

    y_mid = 1.25

    step_badge(0.95, 1, "QUERY")
    draw_box(ax, 0.05, 0.52, 1.80, 1.46, fc=BG, ec=NAVY, lw=1.35, r=0.14, shadow=True)
    ax.text(0.95, 1.57, "Gated Tokens", ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax.text(0.95, 1.25, "Mean chunk query", ha="center", va="center", fontsize=7.0, color=SLATE)
    ax.text(0.95, 0.99, "EMA-centered", ha="center", va="center", fontsize=6.9, color=NAVY)
    ax.text(0.95, 0.74, r"$L_2$-normalized $\hat{q}$", ha="center", va="center", fontsize=7.0, color=BLUE)

    step_badge(3.38, 2, "FP16 SCORES")
    draw_box(ax, 2.38, 1.44, 2.00, 0.96, fc=TEAL_BG, ec=TEAL, lw=1.35, r=0.13, shadow=True)
    ax.text(3.38, 2.08, "Row FP16 Scores", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(3.38, 1.80, r"$q_r K_r^\top \in \mathbb{R}^{3125}$", ha="center", va="center", fontsize=7.1, color=NAVY)
    ax.text(3.38, 1.57, "factorized row keys", ha="center", va="center", fontsize=6.3, color=SLATE)

    draw_box(ax, 2.38, 0.10, 2.00, 0.96, fc=TEAL_BG, ec=TEAL, lw=1.35, r=0.13, shadow=True)
    ax.text(3.38, 0.74, "Col FP16 Scores", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(3.38, 0.46, r"$q_c K_c^\top \in \mathbb{R}^{3125}$", ha="center", va="center", fontsize=7.1, color=NAVY)
    ax.text(3.38, 0.23, "factorized col keys", ha="center", va="center", fontsize=6.3, color=SLATE)

    step_badge(5.98, 3, "BIAS + TOP-K")
    draw_box(ax, 4.92, 0.44, 2.12, 1.62, fc=WHITE, ec=TEAL, lw=1.5, r=0.14, shadow=True)
    ax.text(5.98, 1.74, "Fused 1-Pass Radix", ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(5.98, 1.46, "Bias + Top-K", ha="center", va="center", fontsize=8.1, fontweight="bold", color=TEAL)
    ax.text(5.98, 1.15, r"$+ b_r,\ + b_c$ (FP16)", ha="center", va="center", fontsize=7.0, color=AMBER, fontweight="bold")
    ax.text(5.98, 0.88, r"top-$k_0{=}32 \to I_r, I_c$", ha="center", va="center", fontsize=6.9, color=NAVY)
    ax.text(5.98, 0.62, "per head (H = 2)", ha="center", va="center", fontsize=6.3, color=SLATE)

    # Slightly wider Aux-Loss-Free Bias Feedback Box for generous padding
    draw_box(ax, 4.42, -1.62, 3.12, 0.98, fc=AMBER_BG, ec=AMBER, lw=1.35, r=0.13, shadow=True)
    ax.text(5.98, -0.88, "Aux-Loss-Free Bias Controller", ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER)
    ax.text(5.98, -1.16, r"$\gamma = 3.5 \times 10^{-2}$, clamp $[-2.5, +2.5]$", ha="center", va="center", fontsize=6.7, color=NAVY)
    ax.text(5.98, -1.42, r"target load cap $6.0\times$  (MemEnt $\approx 0.995$)", ha="center", va="center", fontsize=6.3, color=SLATE)

    step_badge(8.46, 4, "GATHER-DOT")
    draw_box(ax, 7.52, 0.52, 1.88, 1.46, fc=BLUE_BG, ec=BLUE, lw=1.35, r=0.14, shadow=True)
    ax.text(8.46, 1.57, "Fused\nGather-Dot", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.text(8.46, 1.07, "Sub-key scores", ha="center", va="center", fontsize=6.8, color=SLATE)
    ax.text(8.46, 0.81, r"$s^{\mathrm{row}}_{I_r},\ s^{\mathrm{col}}_{I_c}$", ha="center", va="center", fontsize=7.4, color=BLUE)

    step_badge(10.82, 5, "TUCKER CORE")
    draw_box(ax, 9.86, 0.52, 1.92, 1.46, fc=BLUE_BG, ec=NAVY, lw=1.35, r=0.14, shadow=True)
    ax.text(10.82, 1.60, "Tucker Core G", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.text(10.82, 1.32, r"$32 \times 32$ bilinear grid", ha="center", va="center", fontsize=7.0, color=BLUE, fontweight="bold")
    ax.text(10.82, 1.03, r"$G \in \mathbb{R}^{H \times R \times R}$", ha="center", va="center", fontsize=7.0, color=NAVY)
    ax.text(10.82, 0.74, r"$S_{n,h,i,j} = \sum s^{\mathrm{row}} G s^{\mathrm{col}}$", ha="center", va="center", fontsize=6.3, color=SLATE)

    step_badge(13.06, 6, "SELECT")
    draw_box(ax, 12.22, 0.52, 1.68, 1.46, fc=TEAL_BG, ec=TEAL, lw=1.35, r=0.14, shadow=True)
    ax.text(13.06, 1.58, "Top-16 / Head", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL)
    ax.text(13.06, 1.27, "32 active slots", ha="center", va="center", fontsize=7.0, color=NAVY)
    ax.text(13.06, 1.04, "per chunk", ha="center", va="center", fontsize=6.6, color=SLATE)
    ax.text(13.06, 0.76, r"$\mathrm{softmax}(\tau^{-1} z^{\mathrm{top}})$", ha="center", va="center", fontsize=6.7, color=NAVY)

    step_badge(15.26, 7, "SPARSE TABLE")
    draw_box(ax, 14.32, 0.44, 1.88, 1.62, fc=TEAL_BG, ec=NAVY, lw=1.45, r=0.14, shadow=True)
    ax.text(15.26, 1.72, "Sparse Table", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.text(15.26, 1.42, "19.53M × 512", ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEAL)
    ax.text(15.26, 1.16, "BF16  (10.00B params)", ha="center", va="center", fontsize=6.6, color=NAVY)
    ax.text(15.26, 0.89, "weighted gather-reduce", ha="center", va="center", fontsize=6.4, color=SLATE)
    ax.text(15.26, 0.64, r"output $a \in \mathbb{R}^{512}$", ha="center", va="center", fontsize=6.8, color=BLUE)

    step_badge(17.74, 8, "FUSION")
    draw_box(ax, 16.66, 0.14, 2.16, 2.22, fc=BG, ec=NAVY, lw=1.55, r=0.16, shadow=True)
    ax.text(17.74, 2.09, "OrthoInj + ZOH", ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    draw_box(ax, 16.84, 1.47, 1.80, 0.42, fc=WHITE, ec=BLUE, lw=0.95, r=0.07)
    ax.text(17.74, 1.68, r"$q = g \odot a,\ u = \lambda \odot x$", ha="center", va="center", fontsize=6.8, color=NAVY)
    draw_box(ax, 16.84, 0.88, 1.80, 0.46, fc=WHITE, ec=TEAL, lw=0.95, r=0.07)
    ax.text(17.74, 1.11, r"$p = \langle u, q\rangle / (\|q\|_2^2 + \varepsilon)$", ha="center", va="center", fontsize=6.5, color=NAVY)
    draw_box(ax, 16.84, 0.31, 1.80, 0.43, fc=BLUE_BG, ec=NAVY, lw=1.05, r=0.07)
    ax.text(17.74, 0.525, r"$y = u + (1 - p)\,q$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=NAVY)

    ax.text(17.74, 2.66, r"Stream $x$ (ZOH $\lambda$)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY)
    draw_arrow(ax, (17.74, 2.62), (17.74, 2.36), color=NAVY, lw=1.4, ms=10)
    draw_arrow(ax, (18.82, 0.525), (19.16, 0.525), color=NAVY, lw=1.6, ms=12)
    ax.text(19.20, 0.525, r"$y$", ha="left", va="center", fontsize=9.8, fontweight="bold", color=NAVY)

    ax.plot([1.85, 2.11], [y_mid, y_mid], color=NAVY, lw=1.45)
    draw_poly_arrow(ax, [(2.11, y_mid), (2.11, 1.92), (2.38, 1.92)], color=NAVY, lw=1.4)
    draw_poly_arrow(ax, [(2.11, y_mid), (2.11, 0.58), (2.38, 0.58)], color=NAVY, lw=1.4)

    draw_poly_arrow(ax, [(4.38, 1.92), (4.65, 1.92), (4.65, 1.50), (4.92, 1.50)], color=TEAL, lw=1.4)
    draw_poly_arrow(ax, [(4.38, 0.58), (4.65, 0.58), (4.65, 1.00), (4.92, 1.00)], color=TEAL, lw=1.4)

    draw_poly_arrow(ax, [(6.48, 0.44), (6.48, -0.64)], color=AMBER, lw=1.35, ls=(0, (4, 2.2)), ms=10)
    ax.text(6.58, -0.10, "slot load\ncounts", ha="left", va="center", fontsize=6.2, color=AMBER)
    draw_poly_arrow(ax, [(5.48, -0.64), (5.48, 0.44)], color=AMBER, lw=1.35, ls=(0, (4, 2.2)), ms=10)
    ax.text(5.38, -0.10, "updated\n" + r"$b_r, b_c$", ha="right", va="center", fontsize=6.2, color=AMBER)

    draw_arrow(ax, (7.04, y_mid), (7.52, y_mid), color=NAVY, lw=1.45)
    draw_arrow(ax, (9.40, y_mid), (9.86, y_mid), color=BLUE, lw=1.45)
    draw_arrow(ax, (11.78, y_mid), (12.22, y_mid), color=NAVY, lw=1.45)
    draw_arrow(ax, (13.90, y_mid), (14.32, y_mid), color=TEAL, lw=1.45)
    draw_arrow(ax, (16.20, y_mid), (16.66, y_mid), color=NAVY, lw=1.45)
    ax.text(16.43, 1.43, r"$a$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    pills = [
        (5.98, -1.97, "FP16 radix bias+topk: 3.50 ms vs. 4.88 ms (1.39×)", TEAL, TEAL_BG),
        (8.46, -0.34, "Gather-dot:\n0.40 vs 1.23 ms\n(3.1×)", BLUE, BLUE_BG),
        (15.26, -0.34, "BF16 gather: 1.12 ms\n(FP8 dwt slower:\n1.96 vs 1.51 ms)", SLATE, BG),
        (17.74, -0.52, "Exact replacement:\ny − q ⊥ q (ε→0)\n1024-CTA bwd <6.4 ms", NAVY, BG),
    ]
    for px, py, txt, col, bgc in pills:
        ax.text(px, py, txt, ha="center", va="center", fontsize=6.4, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", fc=bgc, ec=col, lw=0.8))

    save_fig(fig, "fig2_tdqkr")


# =============================================================================
# FIGURE 3: Total Parameters (11.67B) & Active Training FLOPs (1.013 GFLOPs/tok)
# =============================================================================
def make_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.95), gridspec_kw={"width_ratios": [1.0, 1.28]})
    fig.patch.set_facecolor(WHITE)

    labels_p = ["Dense Active\nBackbone", "Engram\n(N-gram)", "UltraMemV2\n(TDQKR)"]
    vals_p = [0.17, 1.50, 10.00]
    shares_p = ["1.5%", "12.9%", "85.7%"]
    colors_p = [NAVY, AMBER, TEAL]

    x_pos = np.arange(len(labels_p))
    bars = ax1.bar(x_pos, vals_p, width=0.56, color=colors_p, edgecolor=NAVY, linewidth=0.9, zorder=3)
    ax1.set_ylim(0, 13.2)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_p, fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Parameters (Billions)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Total Parameter Budget (11.67B)", fontsize=11.0, fontweight="bold", color=NAVY, pad=12)
    ax1.grid(axis="y", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax1.set_facecolor(BG)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, v, s, col in zip(bars, vals_p, shares_p, colors_p):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}B\n({s})",
                 ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=col)

    bx0, bx1, by, bh = 0.68, 2.32, 11.78, 0.30
    ax1.plot([bx0, bx0, bx1, bx1], [by - bh, by, by, by - bh], color=TEAL, linewidth=1.6, zorder=4)
    ax1.text((bx0 + bx1) / 2, by + 0.22, "Sparse Memory: 11.50B (98.5%)",
             ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.2", fc=TEAL_BG, ec=TEAL, lw=0.7))

    comp_names = ["Attn / GDN", "Prelude", "Coda", "SharedNG", "SharedG", "LM Head"]
    comp_vals = [18, 75, 94, 103, 308, 409]
    comp_pcts = [v / 1013.0 * 100 for v in comp_vals]
    comp_cols = [LIGHT_SLATE, SLATE, BLUE, "#3B82C4", TEAL, NAVY]

    y_pos = np.arange(len(comp_names))
    hbars = ax2.barh(y_pos, comp_vals, height=0.60, color=comp_cols, edgecolor=NAVY, linewidth=0.85, zorder=3)
    ax2.set_xlim(0, 520)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(comp_names, fontsize=9.4, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Active Training Compute (MFLOPs / Token)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Active FLOPs Breakdown (1.013 GFLOPs/tok, 10L)", fontsize=11.0, fontweight="bold", color=NAVY, pad=12)
    ax2.grid(axis="x", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax2.set_facecolor(BG)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, v, pct in zip(hbars, comp_vals, comp_pcts):
        ax2.text(v + 8, b.get_y() + b.get_height() / 2, f"{v}M  ({pct:.1f}%)",
                 ha="left", va="center", fontsize=8.6, fontweight="bold", color=NAVY)

    ax2.text(0.98, 0.06, "Primary 6 blocks = 1,007M\n(+6M minor/aux ops = 1,013M)\nMean depth 10.00L, TBPTT = 2",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.6, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.35", fc=WHITE, ec=BORDER, lw=0.9))

    fig.suptitle("Parameter vs. Active Compute Disaggregation in Cortex-OSS-Flash-1.0",
                 fontsize=12.8, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout(w_pad=3.0)
    save_fig(fig, "fig3_flops_params")


# =============================================================================
# FIGURE 4: Hardware Throughput Ladder & Stacked CUDA Kernel Breakdown
# =============================================================================
def make_fig4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.35), gridspec_kw={"width_ratios": [1.14, 1.06]})
    fig.patch.set_facecolor(WHITE)

    # Panel (a): Throughput Ladder
    cfgs = ["4× A100\n(med.)", "B300\nv1", "B300\nv2a", "B300\nv2b", "B300\nv3.1", "B300 v4\n(prof.)", "B300 v4\n(peak)"]
    toks = [338.9, 296.0, 378.0, 419.3, 480.2, 496.6, 504.3]
    cols = [LIGHT_SLATE, "#7EA6D4", "#5B8EC9", "#3B77BD", BLUE, TEAL, AMBER]

    xp = np.arange(len(cfgs))
    bars = ax1.bar(xp, toks, width=0.60, color=cols, edgecolor=NAVY, linewidth=0.85, zorder=3)
    ax1.axhline(338.9, color=SLATE, linestyle="--", linewidth=1.25, zorder=2)
    # Place baseline label in open area directly above v1 bar
    ax1.text(1.0, 349.0, "4× A100 baseline", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color=SLATE,
             bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec=BORDER, lw=0.6, alpha=0.92))

    ax1.set_ylim(0, 620)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(cfgs, fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Throughput (k tokens / s)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Training Throughput Ladder (B=256, T=1,024)", fontsize=10.9, fontweight="bold", color=NAVY, pad=12)
    ax1.grid(axis="y", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax1.set_facecolor(BG)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, (b, v) in enumerate(zip(bars, toks)):
        txt_col = TEAL if i == 5 else (AMBER if i == 6 else (SLATE if i == 0 else NAVY))
        ax1.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f}k",
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=txt_col)

    # Speedup badge cleanly ABOVE 496.6k text with non-overlapping arrow
    ax1.annotate("1.47× vs 4× A100\n1.68× vs B300 v1",
                 xy=(5.0, 529), xytext=(2.45, 562),
                 ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEAL,
                 bbox=dict(boxstyle="round,pad=0.28", fc=TEAL_BG, ec=TEAL, lw=0.9),
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.25, connectionstyle="arc3,rad=-0.10"))

    # Panel (b): Stacked CUDA Kernel Breakdown (v2b vs v3.1, note v4 = 511.7 ms)
    categories = [
        ("GEMM",           [171.6, 177.4], NAVY),
        ("Triton",         [119.8, 119.0], BLUE),
        ("Elem",           [123.4,  90.0], TEAL),
        ("GDN2",           [ 85.9,  77.6], AMBER),
        ("Sparse",         [ 47.1,  31.1], CORAL),
        ("LigerCE",        [ 29.5,   0.0], PURPLE),
        ("Other+FA4+MoLA", [ 42.4,  40.3], SLATE),
    ]

    x2 = np.array([0.0, 1.0])
    bottoms = np.zeros(2)
    for name, vals, col in categories:
        arr = np.array(vals)
        ax2.bar(x2, arr, width=0.50, bottom=bottoms, color=col, edgecolor=WHITE, linewidth=0.7, label=name, zorder=3)
        for j in range(2):
            if arr[j] >= 29.0:
                ax2.text(x2[j], bottoms[j] + arr[j] / 2, f"{arr[j]:.1f}",
                         ha="center", va="center", fontsize=7.5, fontweight="bold", color=WHITE, zorder=4)
        bottoms += arr

    ax2.text(0.0, 619.7 + 11, "619.7 ms", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=NAVY)
    ax2.text(1.0, 535.4 + 11, "535.4 ms", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=TEAL)

    # Delta arrow between bar edges (no overlap with 535.4 ms label)
    ax2.annotate("", xy=(0.74, 540.0), xytext=(0.27, 619.0),
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.3, ls="--"))
    ax2.text(0.56, 612.0, "−84.3 ms\n(−13.6%)", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color=CORAL,
             bbox=dict(boxstyle="round,pad=0.18", fc=CORAL_BG, ec=CORAL, lw=0.75))

    # v4 reference horizontal line with callout cleanly parked in right gutter
    ax2.axhline(511.7, color=AMBER, linestyle=":", linewidth=1.65, zorder=2)
    ax2.annotate("v4 kernel sum:\n511.7 ms\n(−108.0 vs v2b)",
                 xy=(1.26, 511.7), xytext=(1.38, 511.7),
                 ha="left", va="center", fontsize=7.1, fontweight="bold", color=AMBER,
                 bbox=dict(boxstyle="round,pad=0.25", fc=AMBER_BG, ec=AMBER, lw=0.8),
                 arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.1))

    ax2.set_xlim(-0.46, 2.08)
    ax2.set_ylim(0, 710)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["B300 v2b\n(625.2 ms wall)", "B300 v3.1\n(545.9 ms wall)"],
                        fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Summed CUDA Kernel Time (ms / step)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Stacked Kernel Breakdown (v2b vs. v3.1)", fontsize=10.9, fontweight="bold", color=NAVY, pad=12)
    ax2.grid(axis="y", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax2.set_facecolor(BG)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.02, 0.45),
               frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=7.9, title="Kernel Class",
               title_fontproperties={"weight": "bold", "size": 8.1})

    fig.suptitle("Single-GPU NVIDIA B300 SXM6 AC Throughput Scaling & Kernel Profiling (~$0.63 / 1B tok)",
                 fontsize=12.6, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig4_hw_speedup")


# =============================================================================
# FIGURE 5: Fixed Held-Out Validation Loss Trajectory (0.92B -> 8.13B Tokens)
# =============================================================================
def make_fig5() -> None:
    low_pts = [
        (0.92, 3.4225), (1.57, 3.2444), (2.23, 3.1354), (3.01, 3.0963),
        (3.80, 3.0476), (4.33, 3.0066), (5.11, 3.0038), (5.90, 3.0116),
        (6.68, 2.9783), (7.47, 2.9747), (8.13, 2.9604),
    ]
    med_pts = [
        (0.92, 3.4133), (1.57, 3.2234), (2.23, 3.1197), (3.01, 3.0765),
        (3.80, 3.0228), (4.33, 2.9885), (5.11, 2.9825), (5.90, 2.9831),
        (6.68, 2.9513), (7.47, 2.9536), (8.13, 2.9372),
    ]
    high_pts = [
        (1.57, 3.5370), (2.23, 3.4943), (3.01, 3.5172), (3.80, 3.1779),
        (4.33, 3.1991), (5.11, 3.1339), (5.90, 3.0754), (6.68, 3.0221),
        (7.47, 3.0228), (8.13, 3.0031),
    ]

    lx, ly = zip(*low_pts)
    mx, my = zip(*med_pts)
    hx, hy = zip(*high_pts)

    fig, ax = plt.subplots(figsize=(11.2, 5.25))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(BG)

    ax.fill_between(hx, ly[1:], hy, color=AMBER, alpha=0.10, zorder=1, label="_nolegend_")
    ax.fill_between(lx, my, ly, color=TEAL, alpha=0.14, zorder=1, label="_nolegend_")

    ax.plot(lx, ly, color=NAVY, linewidth=2.2, marker="o", markersize=6.0,
            markerfacecolor=WHITE, markeredgewidth=1.8, zorder=4,
            label="low (8L)   [step 500 @ 0.13B: 4.3836]")
    ax.plot(mx, my, color=TEAL, linewidth=2.3, marker="s", markersize=5.8,
            zorder=5, label="medium (16L)   [step 500 @ 0.13B: 4.4180]")
    ax.plot(hx, hy, color=AMBER, linewidth=2.1, linestyle="--", marker="^", markersize=6.8,
            zorder=4, label="high (24L, extrapolated from 1.57B)")

    # Place +0.2926 pill to the RIGHT of the double arrow in wide-open shaded space
    ax.annotate("", xy=(1.57, 3.528), xytext=(1.57, 3.254),
                arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.45))
    ax.text(1.66, 3.390, "+0.2926 nats\n(initial 24L − 8L)", ha="left", va="center",
            fontsize=7.7, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.20", fc=AMBER_BG, ec=AMBER, lw=0.75))

    ax.annotate("Fixed-point stabilization\n(3.5172 → 3.1779, −0.339 nats)",
                xy=(3.42, 3.345), xytext=(4.05, 3.38),
                ha="left", va="center", fontsize=8.0, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc=WHITE, ec=BORDER, lw=0.9),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.25))

    ax.text(6.65, 3.23, "24L − 8L extrapolation gap\nshrinks 85.4%\n(+0.2926 → +0.0427 nats)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.32", fc=AMBER_BG, ec=AMBER, lw=0.85))

    ax.text(8.23, 3.014, "3.0031  (24L, +0.0427)", ha="left", va="center", fontsize=8.1, fontweight="bold", color=AMBER)
    ax.text(8.23, 2.963, "2.9604  (8L baseline)", ha="left", va="center", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(8.23, 2.918, "2.9372  (16L, −0.0232)", ha="left", va="center", fontsize=8.1, fontweight="bold", color=TEAL)

    ax.set_xlim(0.60, 9.75)
    ax.set_ylim(2.87, 3.63)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax.set_xticklabels(["1B", "2B", "3B", "4B", "5B", "6B", "7B", "8B"], fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_yticks(np.arange(2.9, 3.65, 0.1))
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_xlabel("Pretraining Tokens Seen (Billions, Constant Peak LR)", fontsize=10.3, fontweight="bold", color=NAVY)
    ax.set_ylabel("Fixed Held-Out Validation Loss (nats)", fontsize=10.3, fontweight="bold", color=NAVY)
    ax.set_title("Stage 1 Fixed Held-Out Validation Loss Across Inference Depths (0.92B → 8.13B Tokens)",
                 fontsize=12.0, fontweight="bold", color=NAVY, pad=12)

    ax.grid(True, which="major", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper right", frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=8.4)
    fig.tight_layout()
    save_fig(fig, "fig5_val_curve")


# =============================================================================
# FIGURE 6: 8L -> 16L Test-Time Depth Scaling at 7.86B Tokens
# =============================================================================
def make_fig6() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.05), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor(WHITE)

    ppl_names = ["WikiText-2\n(test)", "HumanEval\n(test)", "GSM8K Math\n(test)", "LAMBADA\n(OpenAI)"]
    ppl_deltas = [-1.8, -1.9, -7.8, -15.0]
    ppl_pairs = ["34.05 → 33.45", "5.18 → 5.08", "8.96 → 8.26", "27.65 → 23.50"]
    ppl_cols = [BLUE, BLUE, TEAL, NAVY]

    yp = np.arange(len(ppl_names))
    hbars = ax1.barh(yp, ppl_deltas, height=0.56, color=ppl_cols, edgecolor=NAVY, linewidth=0.9, zorder=3)
    ax1.axvline(0, color=NAVY, linewidth=1.3, zorder=4)
    ax1.set_xlim(-22.8, 1.0)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(ppl_names, fontsize=9.0, fontweight="bold", color=NAVY)
    ax1.yaxis.tick_right()
    ax1.set_xlabel("Relative PPL Change, 16L vs. 8L (%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Perplexity Reduction (lower is better)", fontsize=10.9, fontweight="bold", color=NAVY, pad=12)
    ax1.grid(axis="x", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax1.set_facecolor(BG)
    ax1.spines["top"].set_visible(False)
    ax1.spines["left"].set_visible(False)

    for b, d, pair in zip(hbars, ppl_deltas, ppl_pairs):
        cy = b.get_y() + b.get_height() / 2
        if d <= -10.0:
            ax1.text(d - 0.45, cy, f"{d:.1f}%", ha="right", va="center",
                     fontsize=9.2, fontweight="bold", color=NAVY)
            ax1.text(d / 2, cy, pair, ha="center", va="center",
                     fontsize=7.6, fontweight="bold", color=WHITE)
        else:
            ax1.text(d - 0.45, cy, f"{d:.1f}%  ({pair})", ha="right", va="center",
                     fontsize=8.3, fontweight="bold", color=NAVY)

    ax1.text(0.03, 0.06, "4 / 4 domains improved\nStrongest on multi-hop tasks",
             transform=ax1.transAxes, ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.28", fc=TEAL_BG, ec=TEAL, lw=0.8))

    zs_names = ["ARC-E", "ARC-C", "PIQA", "WinoG", "BoolQ", "HellaS", "LAMB", "MMLU"]
    zs_vals = [0.67, 1.19, 0.81, 1.18, -0.31, 0.32, 1.26, -0.57]
    zs_cols = [TEAL if v >= 0 else AMBER for v in zs_vals]

    xz = np.arange(len(zs_names))
    vbars = ax2.bar(xz, zs_vals, width=0.60, color=zs_cols, edgecolor=NAVY, linewidth=0.85, zorder=3)
    ax2.axhline(0, color=NAVY, linewidth=1.3, zorder=4)
    ax2.set_ylim(-0.96, 1.72)
    ax2.set_xticks(xz)
    ax2.set_xticklabels(zs_names, fontsize=8.9, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Raw Accuracy Δ  (16L − 8L, pts)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Full-Split Zero-Shot Raw Accuracy Gain", fontsize=10.9, fontweight="bold", color=NAVY, pad=12)
    ax2.grid(axis="y", linestyle="--", color=BORDER, linewidth=0.8, zorder=0)
    ax2.set_facecolor(BG)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, v in zip(vbars, zs_vals):
        cx = b.get_x() + b.get_width() / 2
        if v >= 0:
            ax2.text(cx, v + 0.048, f"+{v:.2f}", ha="center", va="bottom",
                     fontsize=8.3, fontweight="bold", color=TEAL)
        else:
            ax2.text(cx, v - 0.052, f"{v:.2f}", ha="center", va="top",
                     fontsize=8.3, fontweight="bold", color=AMBER)

    pos_patch = mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, linewidth=0.8, label="Improved (6 / 8)")
    neg_patch = mpatches.Patch(facecolor=AMBER, edgecolor=NAVY, linewidth=0.8, label="Slight dip (2 / 8)")
    ax2.legend(handles=[pos_patch, neg_patch], loc="upper left", frameon=True,
               facecolor=WHITE, edgecolor=BORDER, fontsize=8.1)

    # Bottom-left open space below positive bars (zero overlap with MMLU -0.57)
    ax2.text(0.025, 0.055, "Evaluated on ALL official splits\n(zero sub-sampling; pre-cooldown)",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=7.4, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.26", fc=WHITE, ec=BORDER, lw=0.8))

    fig.suptitle("Test-Time Depth Scaling (8L → 16L) at 7.86B Tokens (3.9% of 200B Budget, Constant Peak LR)",
                 fontsize=12.4, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout(w_pad=3.2)
    save_fig(fig, "fig6_depth_scaling")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 figures regenerated cleanly.")


if __name__ == "__main__":
    main()
