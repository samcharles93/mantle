#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate publication-grade figures for the Mantle Qwen4 Engram HF Article.

All measurements come directly from commits `1112a46` and `781f853` plus
`research/qwen4-engram.md` on `helix` (i5-12500H, 64 GiB RAM, RTX 3050 4 GiB,
Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf with 11.52 GiB IQ4_NL Engram table).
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


def fig1_cold_ssd_ttft() -> None:
    """Interleaved CUDA A/B on Qwen4-35B-A3B (RTX 3050 4 GiB, cold SSD vs warm)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.5), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    fig.subplots_adjust(left=0.065, right=0.98, top=0.79, bottom=0.19, wspace=0.24)

    # Left panel: Cold SSD TTFT (seconds) across Run 1 & Run 2
    labels = ["Cold SSD\nOFF (Run 1)", "Cold SSD\nOFF (Run 2)", "Cold SSD\nON (Run 1)", "Cold SSD\nON (Run 2)"]
    ttfts = [110.1, 104.4, 20.83, 20.44]
    colors = [RED, RED, GREEN, GREEN]
    x = np.arange(len(labels))

    bars = ax1.bar(x, ttfts, width=0.55, color=colors, alpha=0.88, zorder=3)
    ax1.set_ylim(0, 134)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.1)
    ax1.set_ylabel("Time to First Token (seconds, lower is better)")
    ax1.set_title("Cold NVMe TTFT (3,318-token prompt)", pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, v in zip(bars, ttfts):
        txt = f"1m {v - 60:.1f}s\n({v:.1f}s)" if v >= 60 else f"{v:.2f}s"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.5, txt,
                 ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=TEXT)

    # Speedup annotation spanning OFF -> ON
    ax1.annotate(
        "5.1-5.3x faster TTFT\n(-86.6s avg for +8 MiB VRAM)",
        xy=(2.5, 29),
        xytext=(2.5, 86),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=GREEN_SOFT, edgecolor=GREEN, linewidth=1.1),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.8),
        zorder=5,
    )

    # Right panel: Prefill & Decode tok/s (Cold OFF, Cold ON, Warm OFF, Warm ON)
    arms = ["Cold SSD\nOFF", "Cold SSD\nON (+8 MiB)", "Warm Cache\nOFF", "Warm Cache\nON (+8 MiB)"]
    prefill = [30.95, 160.8, 193.8, 191.75]
    decode = [26.45, 26.8, 27.35, 27.15]
    x2 = np.arange(len(arms))
    w = 0.36

    b1 = ax2.bar(x2 - w / 2, prefill, w, label="Prefill tok/s (mean of 2 runs)", color=BLUE, zorder=3)
    b2 = ax2.bar(x2 + w / 2, decode, w, label="Decode tok/s (64 tokens)", color=TEAL, zorder=3)
    ax2.set_ylim(0, 232)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(arms, fontsize=9.1)
    ax2.set_ylabel("Throughput (tok/s, higher is better)")
    ax2.set_title("Cold NVMe vs Warm Page Cache Throughput", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.axvline(1.5, color=BORDER, linestyle="--", linewidth=1.1, zorder=2)

    for bar, v in zip(b1, prefill):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3.5, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=BLUE)
    for bar, v in zip(b2, decode):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3.5, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)

    ax2.text(
        0.5, 206, "84% of warm RAM speed\nfrom cold NVMe (0.000e0)",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=BLUE, linewidth=0.9),
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.8, ncol=2)

    fig.suptitle(
        "Qwen4-35B-A3B on RTX 3050 (4 GiB): 5.2x Faster Cold NVMe Prefill for +8 MiB VRAM",
        fontsize=13.8, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "Interleaved A/B on Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf (11.52 GiB Engram, --cache-type q8 --preset agent-2k --cold, commit 781f853)",
        ha="center", fontsize=9.3, color=MUTED,
    )

    out = OUT_DIR / "fig1-cold-ssd-ttft.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def _box(ax, x, y, w, h, title, body, fc, ec, title_color=TEXT, title_fs=10.2, body_fs=8.2):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x + 0.014, y + h - 0.024, title, ha="left", va="top",
            fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + 0.014, y + h - 0.068, body, ha="left", va="top",
            fontsize=body_fs, color=TEXT, linespacing=1.42, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", color=MUTED, lx=None, ly=None, lw=1.8):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7.0,head_width=4.2",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center",
                fontsize=8.1, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=color, linewidth=0.85, alpha=0.96),
                zorder=6)


def fig2_pipeline() -> None:
    """Three-tier NVMe -> Host RAM -> 8 MiB VRAM Engram pipeline diagram."""
    fig, ax = plt.subplots(figsize=(13.4, 6.2), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "Mantle Three-Tier Engram Pipeline: NVMe to 8 MiB VRAM",
            ha="center", va="top", fontsize=14.5, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.918,
            "160M-row n-gram table (11.52 GiB IQ4_NL) prefetched ahead of layer 0 and cached hot in 8 MiB of VRAM",
            ha="center", va="top", fontsize=9.6, color=MUTED)

    # Top bar: Token window hashing & lookahead planner
    _box(
        ax, 0.03, 0.67, 0.94, 0.19,
        "Pre-Layer-0 Lookahead Planner (CPU, Allocation-Free in Decode)",
        "• Hashes bigram (n=2) + trigram (n=3) windows across 16 prime head vocabularies (~10M each) using 64-bit container multipliers\n"
        "• Prefill: hashes chunk c+1 with exact token history before layer 0 runs  |  Decode: hashes next-token misses + Generator::run_lookup drafts\n"
        "• Derives exact byte ranges via RowByteLayout (dense + Q/K/GQ/NQ/TQ/TC), coalesces adjacent 4 KiB pages, and issues 1 single-threaded madvise pass",
        AMBER_SOFT, AMBER, title_color="#92400E", body_fs=8.4,
    )

    # Three tier boxes across the bottom (y = 0.12 .. 0.53)
    _box(
        ax, 0.03, 0.12, 0.275, 0.41,
        "Tier 1 · NVMe SSD (mmap)",
        "11.52 GiB IQ4_NL shard (160M rows)\n"
        "• Mapped lazily with MADV_RANDOM\n"
        "  (stops 128 KiB sequential readahead)\n"
        "• Chunk c+1 MADV_WILLNEED hides\n"
        "  NVMe latency behind layer 0..N\n"
        "• 16 rows/tok = 1,152 B payload,\n"
        "  up to 16 scattered 4 KiB pages\n"
        "• Cold ru_majflt: 5,992 -> 0",
        BG, SLATE, title_color=TEXT, body_fs=8.2,
    )

    _box(
        ax, 0.362, 0.12, 0.275, 0.41,
        "Tier 2 · Host RAM & Staging",
        "OS Page Cache + Pinned H2D Staging\n"
        "• Checks VRAM CLOCK map first;\n"
        "  gathers ONLY cache misses\n"
        "• Intra-batch miss deduplication\n"
        "• Rayon-parallel dequant gather\n"
        "  (gather_engram_rows_into)\n"
        "• Event-tracked PinnedBuffer\n"
        "  (StreamEvent, zero stalls)",
        INDIGO_SOFT, INDIGO, title_color="#3730A3", body_fs=8.2,
    )

    _box(
        ax, 0.695, 0.12, 0.275, 0.41,
        "Tier 3 · 8 MiB VRAM Cache",
        "CLOCK VramRowCache (16,384 rows)\n"
        "• Auto-sized with 512 MiB reserve\n"
        "  so Batch::new chunk_rows stays full\n"
        "• Single fused float4 CUDA kernel:\n"
        "  mantleCudaGatherEngramRowsF32\n"
        "• Assembles hits + misses AND\n"
        "  inserts misses in one launch\n"
        "• Layer 1 PLE output: 0.000e0 exact",
        TEAL_SOFT, TEAL, title_color="#115E59", body_fs=8.2,
    )

    # Arrows from Planner down to Tiers
    _arrow(ax, 0.168, 0.658, 0.168, 0.542, "MADV_WILLNEED", color=AMBER, lx=0.168, ly=0.60, lw=1.7)
    _arrow(ax, 0.500, 0.658, 0.500, 0.542, "miss row IDs", color=INDIGO, lx=0.500, ly=0.60, lw=1.7)
    _arrow(ax, 0.832, 0.658, 0.832, 0.542, "hit/victim slots", color=TEAL, lx=0.832, ly=0.60, lw=1.7)

    # Tier 1 -> Tier 2 -> Tier 3
    _arrow(ax, 0.317, 0.325, 0.350, 0.325, "NVMe\nDMA", color=SLATE, lx=0.333, ly=0.41, lw=1.8)
    _arrow(ax, 0.649, 0.325, 0.683, 0.325, "pinned\nH2D", color=INDIGO, lx=0.666, ly=0.41, lw=1.8)

    ax.text(
        0.5, 0.04,
        "Controlled by MANTLE_ENGRAM_PREFETCH=1 (default) and MANTLE_ENGRAM_VRAM_MB (auto: 8 MiB on 4 GiB cards, scales when >512 MiB free)",
        ha="center", va="center", fontsize=8.8, color=MUTED, style="italic",
    )

    out = OUT_DIR / "fig2-three-tier-engram-pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig3_madvise_and_vma_lock() -> None:
    """Isolated cold gather speedup (14.5-54.8x) and single-thread vs rayon VMA lock."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.79, bottom=0.19, wspace=0.25)

    # Left panel: Isolated cold gather (log scale)
    groups = ["Single Token\n(B = 1, 16 rows)", "Prefill Chunk\n(B = 256, 4,096 rows)"]
    cold_off = [87.42, 1900.9]
    cold_on = [1.59, 130.7]
    warm_ovh = [0.014, 5.12]
    x = np.arange(len(groups))
    w = 0.25

    b1 = ax1.bar(x - w, cold_off, w, label="Cold NVMe (no prefetch)", color=RED, alpha=0.88, zorder=3)
    b2 = ax1.bar(x, cold_on, w, label="Cold NVMe + MADV_WILLNEED (0 majflt)", color=GREEN, alpha=0.90, zorder=3)
    b3 = ax1.bar(x + w, warm_ovh, w, label="Warm cache prefetch overhead", color=BLUE, alpha=0.85, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.004, 32000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.4)
    ax1.set_ylabel("Gather Latency (ms, log scale, lower is better)")
    ax1.set_title("Isolated Engram Gather (11.52 GiB mmap)", pad=10)
    ax1.grid(axis="y", which="major", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bars, vals in [(b1, cold_off), (b2, cold_on), (b3, warm_ovh)]:
        for bar, v in zip(bars, vals):
            lbl = f"{v:.0f} ms" if v >= 100 else (f"{v:.2f} ms" if v >= 0.1 else f"{v:.3f} ms")
            ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.28, lbl,
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEXT)

    ax1.text(0, 1600, "54.8x faster\n(ru_majflt -> 0)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=GREEN_SOFT, edgecolor=GREEN))
    ax1.text(1, 12500, "14.5x faster\n(ru_majflt -> 0)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=GREEN_SOFT, edgecolor=GREEN))

    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.2, ncol=2)

    # Right panel: VMA lock surprise (single-thread vs rayon madvise)
    sched_labels = ["Single-threaded\ncoalesced madvise", "Rayon parallel\nmadvise (4T)"]
    sched_ms = [67.0, 111.0]
    sb = ax2.bar([0, 1], sched_ms, width=0.48, color=[TEAL, AMBER], zorder=3)
    ax2.set_ylim(0, 168)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(sched_labels, fontsize=9.4)
    ax2.set_ylabel("Prefetch Call Time (ms, lower is better)")
    ax2.set_title("Kernel VMA Lock Contention on madvise", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, v in zip(sb, sched_ms):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.0f} ms",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TEXT)

    ax2.text(
        0.5, 147,
        "1.66x slower with Rayon threads:\nparallel madvise() contends on Linux mmap_lock",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=AMBER_SOFT, edgecolor=AMBER),
    )

    fig.suptitle(
        "Why Coalesced MADV_WILLNEED Eliminates Cold NVMe Faults — and Beats Parallel Threads",
        fontsize=13.5, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "Measured on Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf (commit 1112a46; E2E CPU prefill(256) saved -3.90s, 5,992 -> 0 major faults)",
        ha="center", fontsize=9.2, color=MUTED,
    )

    out = OUT_DIR / "fig3-cold-gather-and-vma-lock.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def fig4_vram_sizing_trap() -> None:
    """Visualizing the 64 MiB vs 8 MiB VRAM reserve trap on 4 GiB RTX 3050."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.05]}
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.77, bottom=0.18, wspace=0.25)

    configs = ["Naive 64 MiB\nEngram Cache", "Compact 8 MiB Cache\n(512 MiB reserve)"]
    free_after = [326, 382]
    moe_passes = [720, 400]
    x = np.arange(len(configs))

    # Left: Free VRAM left for Batch::new
    b1 = ax1.bar(x, free_after, width=0.46, color=[RED, GREEN], alpha=0.88, zorder=3)
    ax1.axhline(360, color=AMBER, linestyle="--", linewidth=1.6, zorder=4)
    ax1.annotate(
        "Batch::new full chunk_rows threshold",
        xy=(0.28, 360),
        xytext=(0.0, 418),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=AMBER_SOFT, edgecolor=AMBER),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.4),
        zorder=5,
    )
    ax1.set_ylim(0, 468)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=9.4)
    ax1.set_ylabel("Free VRAM After Load (MiB)")
    ax1.set_title("Headroom Left for Prefill Scratch", pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, v in zip(b1, free_after):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 8, f"{v} MiB",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TEXT)

    # Right: Resulting MoE weight passes during prefill
    b2 = ax2.bar(x, moe_passes, width=0.46, color=[RED, GREEN], alpha=0.88, zorder=3)
    ax2.set_ylim(0, 880)
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=9.4)
    ax2.set_ylabel("MoE Weight Passes in Prefill (lower is better)")
    ax2.set_title("Hidden Cost of Halving chunk_rows", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    notes = ["720 passes\n(-31% prefill regression!)", "400 passes\n(full speed + 16,384 hot rows)"]
    for bar, v, note in zip(b2, moe_passes, notes):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 18, note,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                 color=RED if v > 500 else GREEN)

    fig.suptitle(
        "The 64 MiB Cache Trap: Why Auto-Sizing Reserves 512 MiB Before Growing Past 8 MiB",
        fontsize=13.4, fontweight="bold", y=0.94,
    )
    fig.text(
        0.5, 0.87,
        "Taking 64 MiB on a 4 GiB GPU dropped free VRAM from 390 -> 326 MiB and forced Batch::new to halve prefill chunk_rows",
        ha="center", fontsize=9.3, color=MUTED,
    )

    out = OUT_DIR / "fig4-vram-sizing-trap.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    fig1_cold_ssd_ttft()
    fig2_pipeline()
    fig3_madvise_and_vma_lock()
    fig4_vram_sizing_trap()
