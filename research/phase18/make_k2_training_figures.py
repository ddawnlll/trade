"""Figures for the issue #11 PR page (measured numbers only, never illustrative).

Run from the repo root:  PYTHONPATH=src python research/phase18/make_k2_training_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("research/phase18/figures")
OUT.mkdir(parents=True, exist_ok=True)

# CPU smoke measured on 2 threads, batch=1 decision day.
CPU_SMOKE = {
    "6m": {"N": 8, "chunks_per_step": 10752, "chunks_per_hour": 1062918, "s_per_step": 36.4},
    "25m": {"N": 4, "chunks_per_step": 5376, "chunks_per_hour": 398033, "s_per_step": 48.6},
    "100m": {"N": 2, "chunks_per_step": 2688, "chunks_per_hour": 111921, "s_per_step": 86.5},
}
# GPU smoke measured on Modal NVIDIA A100-SXM4-80GB (ap-RuL570INwLzNKZ5f1AoRVq),
# batch_days=4, N=32, 3 timed steps (14.08 s), fp32.
A100_SMOKE_100M = {
    "window_chunks_per_hour": 131_948_174,
    "unique_day_chunks_per_hour": 9_424_870,  # window_chunks_per_hour / 14
    "peak_memory_mb": 74_795.3,
    "s_per_step": 4.69,
}
# Round chunk counts (upper bound, 96 chunks/coin-day) from the real universe.
ROUNDS = {"Round 1": 4159200, "Round 2": 8846208, "Round 3": 14732736}
A100_HOURLY_USD = 2.69


def main() -> None:
    # Figure 1: Measured smoke throughput (CPU 6m/25m/100m + A100-80GB 100m, log scale)
    labels = ["CPU 6m\n(N=8)", "CPU 25m\n(N=4)", "CPU 100m\n(N=2)", "A100-80GB 100m\nunique-day (N=32)", "A100-80GB 100m\nwindow (N=32)"]
    cph = [
        CPU_SMOKE["6m"]["chunks_per_hour"],
        CPU_SMOKE["25m"]["chunks_per_hour"],
        CPU_SMOKE["100m"]["chunks_per_hour"],
        A100_SMOKE_100M["unique_day_chunks_per_hour"],
        A100_SMOKE_100M["window_chunks_per_hour"],
    ]
    colors = ["#8b949e", "#8b949e", "#d29922", "#2f81f7", "#2da44e"]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    bars = ax.bar(labels, cph, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("chunks / hour (log scale)")
    ax.set_title("K2 measured smoke throughput: CPU baseline vs Modal A100-80GB (100m)")
    for b, v in zip(bars, cph):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(5e4, max(cph) * 4.0)
    fig.tight_layout()
    fig.savefig(OUT / "issue-11-cpu-throughput.png", dpi=150)
    plt.close(fig)

    # Figure 2: Measured A100-80GB training cost per round (1 epoch and 10 epochs, conservative unique-day rate)
    rounds = list(ROUNDS)
    chunks = np.array([ROUNDS[r] for r in rounds], dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(rounds))
    w = 0.35
    usd_1ep = chunks / A100_SMOKE_100M["unique_day_chunks_per_hour"] * 1.15 * A100_HOURLY_USD
    usd_10ep = usd_1ep * 10.0
    b1 = ax.bar(x - w / 2, usd_1ep, w, color="#2da44e", label="1 epoch (A100-80GB, conservative unique-day rate)")
    b10 = ax.bar(x + w / 2, usd_10ep, w, color="#2f81f7", label="10 epochs (A100-80GB, conservative unique-day rate)")
    for bars_group in (b1, b10):
        for b in bars_group:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"${v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(50, color="#d29922", linestyle="--", linewidth=1.2, label="$50 stop-2 ceiling")
    ax.set_xticks(x, rounds)
    ax.set_ylabel("Estimated USD (+15% overhead, $2.69/h)")
    ax.set_title("K2 100M full-training cost estimate from measured A100-80GB smoke")
    ax.set_ylim(0, max(usd_10ep) * 1.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.text(
        0.01, 0.01,
        "Measured on NVIDIA A100-SXM4-80GB (ap-RuL570INwLzNKZ5f1AoRVq): 9.42M unique-day chunks/h (131.9M window chunks/h).",
        fontsize=7.5, ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "issue-11-cost-scenarios.png", dpi=150)
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
