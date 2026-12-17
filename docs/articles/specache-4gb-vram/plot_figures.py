#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate publication-grade figures for the Mantle SpeCache HF Article.

All data points come directly from verified runs documented in
`research/specache.md` (commits `0495fe7` through `89a506e` on `helix`,
RTX 3050 Laptop 4 GiB).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"

RED = "#DC2626"
RED_SOFT = "#FEE2E2"
AMBER = "#D97706"
AMBER_SOFT = "#FEF3C7"
BLUE = "#2563EB"
TEAL = "#0D9488"
TEAL_SOFT = "#CCFBF1"
GREEN = "#16A34A"
GREEN_SOFT = "#DCFCE7"
SLATE = "#64748B"
INDIGO = "#4F46E5"
INDIGO_SOFT = "#E0E7FF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.facecolor": PANEL_BG,
    "figure.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": True,
    "legend.facecolor": BG,
    "legend.edgecolor": BORDER,
})


def fig1_pure_vs_proxy() -> None:
    """Why pure 1-2 bit KV fails and calibrated proxy + exact fetch matches Oracle."""
    methods = [
        "Pure 1-bit\n(no fetch)",
        "Pure 2-bit\n(no fetch)",
        "1-bit Proxy\n+ Exact Fetch",
        "2-bit Proxy\n+ Exact Fetch",
        "Oracle Top-K\n(exact F32)",
    ]
    qwen_kl = [16.92, 0.671, 0.00888, 0.00057, 0.00033]
    gran_kl = [10.26, 4.177, 0.00870, 0.00500, 0.00430]

    qwen_t1 = [0.0, 84.4, 100.0, 100.0, 100.0]
    gran_t1 = [6.2, 37.5, 100.0, 100.0, 100.0]
    needles = ["0/4", "0/4", "4/4", "4/4", "4/4"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.5), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.subplots_adjust(left=0.065, right=0.98, top=0.79, bottom=0.16, wspace=0.20)

    x = np.arange(len(methods))
    w = 0.36

    b1 = ax1.bar(x - w / 2, qwen_kl, w, label="Qwen3-1.7B", color=BLUE, zorder=3)
    b2 = ax1.bar(x + w / 2, gran_kl, w, label="Granite-3B", color=TEAL, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, 280)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9.1)
    ax1.set_ylabel("Mean KL Divergence vs Dense (log scale, lower is better)")
    ax1.set_title("Output Distribution Error (Mean KL)", pad=10)
    ax1.grid(axis="y", which="major", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.axvspan(-0.5, 1.5, color=RED_SOFT, alpha=0.45, zorder=1)
    ax1.axvspan(1.5, 4.5, color=GREEN_SOFT, alpha=0.35, zorder=1)
    ax1.axvline(1.5, color=BORDER, linestyle="--", linewidth=1.0, zorder=2)

    ax1.text(0.5, 115, "Retrieval collapse\n(0/4 needles)", ha="center", va="center",
             fontsize=8.8, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=RED, alpha=0.95))
    ax1.text(3.0, 115, "Matches exact Oracle\n(4/4 needles, 100% Top-1)", ha="center", va="center",
             fontsize=8.8, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GREEN, alpha=0.95))

    for bars, vals in [(b1, qwen_kl), (b2, gran_kl)]:
        for bar, v in zip(bars, vals):
            lbl = f"{v:.2f}" if v >= 1 else (f"{v:.3f}" if v >= 0.01 else f"{v:.4f}")
            ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.24, lbl,
                     ha="center", va="bottom", fontsize=7.6, color=TEXT)
    ax1.legend(loc="lower left", fontsize=9)

    b3 = ax2.bar(x - w / 2, qwen_t1, w, label="Qwen3-1.7B", color=BLUE, zorder=3)
    b4 = ax2.bar(x + w / 2, gran_t1, w, label="Granite-3B", color=TEAL, zorder=3)
    ax2.set_ylim(0, 128)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=9.1)
    ax2.set_ylabel("Greedy Top-1 Token Agreement (%)")
    ax2.set_title("Greedy Parity & 4-Needle Retrieval", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.axvspan(-0.5, 1.5, color=RED_SOFT, alpha=0.45, zorder=1)
    ax2.axvspan(1.5, 4.5, color=GREEN_SOFT, alpha=0.35, zorder=1)
    ax2.axvline(1.5, color=BORDER, linestyle="--", linewidth=1.0, zorder=2)

    for bars, vals in [(b3, qwen_t1), (b4, gran_t1)]:
        for bar, v in zip(bars, vals):
            y_pos = max(v + 2.0, 2.5)
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos,
                     f"{v:.0f}%" if v in (0.0, 100.0) else f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, color=TEXT)

    for i, n_lbl in enumerate(needles):
        ok = n_lbl == "4/4"
        ax2.text(i, 117, f"Needles: {n_lbl}", ha="center", va="center",
                 fontsize=8.1, fontweight="bold", color=GREEN if ok else RED,
                 bbox=dict(boxstyle="round,pad=0.26",
                           facecolor=GREEN_SOFT if ok else RED_SOFT,
                           edgecolor=GREEN if ok else RED, linewidth=0.9))

    fig.suptitle(
        "Why Pure Low-Bit KV Fails, and Calibrated Proxy + Exact Host Fetch Matches Oracle",
        fontsize=13.8, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "4,096-token multi-turn trajectories with 4 middle needles, K = 128 (commit 0495fe7, engine/examples/specache_exp.rs)",
        ha="center", fontsize=9.6, color=MUTED,
    )

    out = OUT_DIR / "fig1-pure-vs-proxy.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def _box(ax, x, y, w, h, title, body, fc, ec, title_color=TEXT, title_fs=10.2, body_fs=8.3):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x + 0.014, y + h - 0.022, title, ha="left", va="top",
            fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + 0.014, y + h - 0.062, body, ha="left", va="top",
            fontsize=body_fs, color=TEXT, linespacing=1.38, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", color=MUTED, rad=0.0, lx=None, ly=None, lw=1.7, style="-|>"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"{style},head_length=6.5,head_width=4.0",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.20", facecolor=BG, edgecolor=color, linewidth=0.85, alpha=0.96),
                zorder=6)


def fig2_architecture() -> None:
    """Three-tier CUDA SpeCache architecture diagram with clean non-overlapping channels."""
    fig, ax = plt.subplots(figsize=(13.4, 6.6), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "Mantle Three-Tier CUDA SpeCache Architecture",
            ha="center", va="top", fontsize=14.5, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.928,
            "Full exact KV lives in lazily paged host RAM; VRAM holds only 1-2 bit key proxies and a head-major exact working set",
            ha="center", va="top", fontsize=9.6, color=MUTED)

    # Outer containers
    host_bg = FancyBboxPatch((0.015, 0.075), 0.305, 0.815,
                             boxstyle="round,pad=0.008,rounding_size=0.018",
                             facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.3, linestyle="--", zorder=1)
    gpu_bg = FancyBboxPatch((0.365, 0.075), 0.620, 0.815,
                            boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor="#EFF6FF", edgecolor=BLUE, linewidth=1.3, linestyle="--", zorder=1)
    ax.add_patch(host_bg)
    ax.add_patch(gpu_bg)

    ax.text(0.028, 0.875, "HOST RAM (64 GiB CPU)", fontsize=9.5, fontweight="bold", color=MUTED, va="top")
    ax.text(0.378, 0.875, "GPU VRAM (RTX 3050 · 4 GiB)", fontsize=9.5, fontweight="bold", color=BLUE, va="top")

    # Top row y = 0.54 .. 0.83 (h = 0.29)
    # Middle routing corridor y = 0.43 .. 0.53 (clean empty channel for Top-K arrow!)
    # Bottom row y = 0.10 .. 0.41 (h = 0.31)

    _box(
        ax, 0.032, 0.54, 0.272, 0.295,
        "Tier 1 · Paged Host KV",
        "Exact F16 or Q8 (K, V) for all positions\n"
        "• Lazily allocated 1,024-token pages\n"
        "• Zero RAM committed until written\n"
        "• Reversible on every decode token\n"
        "• Restores wrapped rings on rewind\n"
        "Qwen3-1.7B @ 40K: 4.38G F16 / 2.46G Q8",
        BG, SLATE, title_color=TEXT, body_fs=8.1,
    )

    _box(
        ax, 0.032, 0.10, 0.272, 0.315,
        "Host LRU Map & Pinned Staging",
        "• Per-(layer, kv_head) O(1) slot map\n"
        "• Two-pass epoch-pinned CLOCK/LRU\n"
        "• Packs ONLY cache misses into\n"
        "  reusable PinnedBuffer (512 B/miss)\n"
        "• Zero per-step heap allocations\n"
        "• 8x less PCIe traffic (head-major)",
        AMBER_SOFT, AMBER, title_color="#92400E", body_fs=8.1,
    )

    _box(
        ax, 0.382, 0.54, 0.275, 0.295,
        "Tier 2 · VRAM Key Proxy",
        "Channel-calibrated 1-bit or 2-bit keys\n"
        "• Calibrated once: mean, rms, inv_rms\n"
        "• 2-bit: 12 B / 32 elems (10.7x smaller)\n"
        "• 1-bit:  6 B / 32 elems (21.3x smaller)\n"
        "• Qwen3-1.7B @ 40K:\n"
        "  420 MiB (2b) / 210 MiB (1b)",
        INDIGO_SOFT, INDIGO, title_color="#3730A3", body_fs=8.1,
    )

    _box(
        ax, 0.688, 0.54, 0.280, 0.295,
        "Proxy Score & GQA Top-K",
        "specache_score_proxy_topk\n"
        "• Fold q_eff = q * rms (shift-invariant)\n"
        "• Sum softmax mass per GQA group\n"
        "• O(1)-bounded scratch (<= 545 KiB)\n"
        "• Deterministic sorted Top-K per head\n"
        "  (default K = 128 middle positions)",
        BG, INDIGO, title_color="#3730A3", body_fs=8.1,
    )

    _box(
        ax, 0.382, 0.10, 0.335, 0.315,
        "Tier 3 · Head-Major VRAM Exact Cache",
        "Shape: [kv_heads, S + W + C, head_dim] (F16 or Q8)\n"
        "• S = 4 pinned sinks        [0 .. S)\n"
        "• W = 128 recent ring       [S .. S+W)\n"
        "• C = 1024 CLOCK/LRU slots  [S+W .. S+W+C)\n"
        "• Qwen3-1.7B: 126.4 MiB F16 / 71.1 MiB Q8\n"
        "• Updated by append_kv & scatter_misses",
        TEAL_SOFT, TEAL, title_color="#115E59", body_fs=8.1,
    )

    _box(
        ax, 0.745, 0.10, 0.223, 0.315,
        "Exact Attention Kernels",
        "Decode (O(1) in ctx len):\n"
        "• specache_attend_gathered\n"
        "  over S + K + W (~260 rows)\n"
        "Long Prefill (100% exact):\n"
        "• 2 x 2048-row VRAM tiles\n"
        "  (~16 MiB) + aux_stream H2D\n"
        "• specache_prefill_tile_merge",
        GREEN_SOFT, GREEN, title_color="#166534", body_fs=8.0,
    )

    # Clean orthogonal / corridor arrows (ZERO overlap with boxes!)
    # Tier 2 -> Proxy Score
    _arrow(ax, 0.669, 0.688, 0.676, 0.688, "", color=INDIGO, lw=2.0)

    # VRAM -> Host D2H mirror / prefill tile H2D (bidirectional between Tier 1 & GPU)
    _arrow(ax, 0.370, 0.71, 0.316, 0.71, "D2H mirror", color=SLATE, lx=0.343, ly=0.755, lw=1.6)
    _arrow(ax, 0.316, 0.64, 0.370, 0.64, "prefill tile", color=BLUE, lx=0.343, ly=0.595, lw=1.6)

    # Proxy Score -> Host LRU cleanly routed through the middle corridor y = 0.478
    ax.plot([0.828, 0.828, 0.255], [0.528, 0.478, 0.478], color=AMBER, linewidth=1.8, zorder=5)
    _arrow(ax, 0.255, 0.478, 0.255, 0.427, "", color=AMBER, lw=1.8)
    ax.text(0.55, 0.478, "Top-K indices D2H (<= 4 KiB / layer)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=AMBER, linewidth=0.9), zorder=6)

    # Tier 1 -> Host LRU (miss rows read in host RAM)
    _arrow(ax, 0.13, 0.528, 0.13, 0.427, "miss rows", color=SLATE, lx=0.13, ly=0.478, lw=1.6)

    # Host LRU -> Tier 3 (selective miss H2D)
    _arrow(ax, 0.316, 0.255, 0.370, 0.255, "miss H2D\n(11-20%)", color=TEAL, lx=0.343, ly=0.175, lw=1.9)

    # Tier 3 -> Exact Attention
    _arrow(ax, 0.729, 0.255, 0.733, 0.255, "", color=GREEN, lw=2.0)

    ax.text(
        0.5, 0.032,
        "Dense softmax.cu is untouched: zero regression when --specache is off (LFM3-1.7B.k4: 1,057 / 166.7 tok/s vs 1,066 / 167.0 baseline)",
        ha="center", va="center", fontsize=8.8, color=MUTED, style="italic",
    )

    out = OUT_DIR / "fig2-three-tier-architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig3_vram_budget() -> None:
    """Breaking the 4 GiB VRAM wall on RTX 3050 Laptop (Qwen3-1.7B.k4.mcf, -c 40960)."""
    labels = [
        "Dense F16 @ 40,960 ctx\n(REFUSED — OOM)",
        "Dense F16 @ 21.5K cap\n(auto-fit limit)",
        "SpeCache 2-bit · F16 KV\n(40,960 ctx)",
        "SpeCache 2-bit · Q8 KV\n(40,960 ctx · -44% host RAM)",
        "SpeCache 1-bit · F16 KV\n(40,960 ctx)",
    ]
    weights = np.array([0.864, 0.864, 0.864, 0.864, 0.864])
    dense_kv = np.array([4.380, 2.300, 0.0, 0.0, 0.0])
    proxy_kv = np.array([0.0, 0.0, 420.3 / 1024, 420.3 / 1024, 210.3 / 1024])
    exact_kv = np.array([0.0, 0.0, 126.4 / 1024, 71.1 / 1024, 126.4 / 1024])
    scratch = np.array([0.0, 0.0, 17.2 / 1024, 9.9 / 1024, 17.2 / 1024])
    totals = weights + dense_kv + proxy_kv + exact_kv + scratch

    fig, ax = plt.subplots(figsize=(12.8, 5.4), dpi=300)
    fig.subplots_adjust(left=0.23, right=0.97, top=0.79, bottom=0.24)

    y = np.arange(len(labels))[::-1]
    h = 0.54

    ax.barh(y, weights, h, label="Model weights (885 MiB)", color=SLATE, zorder=3)
    ax.barh(y, dense_kv, h, left=weights, label="Dense F16 KV cache", color=RED, alpha=0.82, zorder=3)
    ax.barh(y, proxy_kv, h, left=weights + dense_kv, label="Tier 2: VRAM key proxy (1b / 2b)", color=INDIGO, zorder=3)
    ax.barh(y, exact_kv + scratch, h, left=weights + dense_kv + proxy_kv,
            label="Tier 3: Head-major exact cache + tiles", color=TEAL, zorder=3)

    ax.axvline(3.6, color=RED, linestyle="--", linewidth=2.0, zorder=4)
    ax.axvspan(3.6, 7.2, color=RED_SOFT, alpha=0.35, zorder=1)
    ax.annotate(
        "3.6 GiB free VRAM wall\n(RTX 3050 Laptop 4 GiB)\nSpeCache keeps >2.1 GiB free",
        xy=(3.60, 0.52),
        xytext=(4.35, 0.95),
        ha="left", va="center", fontsize=8.9, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=RED, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    notes = [
        "5.24 GiB total  (+1.64 GiB over VRAM)",
        "3.16 GiB total  (caps at 21.5K / 41.0K)",
        "1.42 GiB total  (KV 563.9 MiB · 4.38 GiB host)",
        "1.35 GiB total  (KV 501.3 MiB · 2.46 GiB host)",
        "1.21 GiB total  (KV 353.9 MiB · 4.38 GiB host)",
    ]
    for yi, tot, note, is_oom in zip(y, totals, notes, [True, False, False, False, False]):
        ax.text(tot + 0.08, yi, note, ha="left", va="center",
                fontsize=8.6, fontweight="bold", color=RED if is_oom else TEXT, zorder=5)

    ax.set_xlim(0, 7.15)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlabel("GPU VRAM Required (GiB)")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.18), fontsize=8.8, ncol=4)

    fig.suptitle(
        "Breaking the 4 GiB VRAM Wall: Full 40,960 Context with >2.1 GiB Headroom",
        fontsize=13.8, fontweight="bold", y=0.95,
    )
    fig.text(
        0.54, 0.88,
        "Measured via mantle run --show-plan on Qwen3-1.7B.k4.mcf (28 full-attention layers, 8 KV heads, hd = 128, commit 89a506e)",
        ha="center", fontsize=9.5, color=MUTED,
    )

    out = OUT_DIR / "fig3-vram-budget-40k.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig4_niah_and_scaling() -> None:
    """Real RTX 3050 4 GiB NIAH (F16 & Q8 up to 39.5K) + mantle benchmark scaling."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.7), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(left=0.06, right=0.935, top=0.78, bottom=0.22, wspace=0.28)

    # Left panel: 4-needle NIAH F16 vs Q8 across 5K, 20K, 39.5K
    ctx_k = np.array([5.040, 19.802, 39.499])
    f16_gen = np.array([43.35, 16.96, 9.56])
    q8_gen = np.array([42.29, 16.71, 9.52])

    ax1.axvspan(21.5, 45.5, color=GREEN_SOFT, alpha=0.38, zorder=1)
    ax1.axvline(21.5, color=RED, linestyle="--", linewidth=1.6, zorder=2)
    ax1.text(
        22.5, 46.5,
        "Past 21.5K dense F16 wall\n(impossible without SpeCache)",
        ha="left", va="top", fontsize=8.5, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=RED, alpha=0.94),
        zorder=5,
    )

    ax1.plot(ctx_k, f16_gen, "-o", color=BLUE, linewidth=2.3, markersize=7.5,
             label="SpeCache 2b · F16 KV (gen tok/s)", zorder=4)
    ax1.plot(ctx_k, q8_gen, "--s", color=TEAL, linewidth=2.1, markersize=6.8,
             label="SpeCache 2b · Q8 KV (gen tok/s)", zorder=4)

    offsets = [(1.2, 3.0), (0.0, 3.0), (-0.5, 3.0)]
    for cx, fg, qg, (dx, dy) in zip(ctx_k, f16_gen, q8_gen, offsets):
        ax1.text(
            cx + dx, fg + dy,
            f"4/4 needles\n{fg:.1f} / {qg:.1f} tok/s",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=BG, edgecolor=GREEN, linewidth=0.9, alpha=0.96),
            zorder=6,
        )

    ax1.set_xlim(0.0, 45.5)
    ax1.set_ylim(0, 58)
    ax1.set_xlabel("Prompt Context Length (thousands of tokens)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("6/6 Four-Needle NIAH on CUDA (F16 vs Q8)", pad=10)
    ax1.grid(color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5, ncol=2)

    # Right panel: mantle benchmark scaling + CLOCK/LRU hit rate separated vertically
    bench_labels = ["4K\nPrompt", "16K\nPrompt", "32K\nPrompt*", "chat-4k\n(warm 5.8K)"]
    bench_gen = [53.0, 20.6, 11.3, 42.6]
    bench_prompt = [825.6, 232.2, 118.8, 261.6]
    bench_lru = [89.0, 84.0, 79.8, 88.2]
    bx = np.arange(len(bench_labels))

    bars = ax2.bar(bx, bench_gen, width=0.50, color=[BLUE, BLUE, INDIGO, TEAL], alpha=0.88,
                   label="Decode tok/s (1.82 GiB VRAM)", zorder=3)
    ax2.set_ylim(0, 92)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bench_labels, fontsize=9.1)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("Benchmark Scaling & CLOCK/LRU Hit Rate", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)

    for bar, gt, pt in zip(bars, bench_gen, bench_prompt):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            gt + 1.8,
            f"{gt:.1f} gen\n({pt:.0f} p/s)",
            ha="center", va="bottom", fontsize=7.9, color=TEXT, fontweight="bold",
        )

    ax2r = ax2.twinx()
    ax2r.plot(bx, bench_lru, "-D", color=AMBER, linewidth=2.2, markersize=6.8,
              label="CLOCK/LRU hit rate (%)", zorder=5)
    # Place 79-90% hit rate cleanly in the top band (y_rel 0.72..0.90), completely above bars!
    ax2r.set_ylim(15, 102)
    ax2r.set_yticks([20, 40, 60, 80, 100])
    ax2r.set_ylabel("CLOCK/LRU Hit Rate (%)", color="#92400E")
    ax2r.tick_params(axis="y", colors="#92400E")
    ax2r.spines["top"].set_visible(False)
    for x_i, hit in zip(bx, bench_lru):
        ax2r.text(x_i, hit + 2.8, f"{hit:.1f}%", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color="#92400E")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5, ncol=2)

    fig.suptitle(
        "RTX 3050 4 GiB Live Results: 4/4 Retrieval at 39.5K Tokens & 80–89% Cache Hit Rates",
        fontsize=13.8, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.88,
        "Qwen3-1.7B.k4.mcf (-c 40960 --specache, constant 1.82 GiB VRAM, commit 89a506e; *32K exceeds the 21.5K dense F16 limit)",
        ha="center", fontsize=9.4, color=MUTED,
    )

    out = OUT_DIR / "fig4-niah-and-scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    fig1_pure_vs_proxy()
    fig2_architecture()
    fig3_vram_budget()
    fig4_niah_and_scaling()
