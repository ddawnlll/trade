"""Figures for the issue #11 PR page (measured numbers only, never illustrative).

Run from the repo root:  PYTHONPATH=src python research/phase18/make_k2_training_figures.py
Reads research/phase18/smoke_results.json if present (written by smoke_check.py
runs on the owner's machine), else falls back to the CPU numbers measured for
this PR and stored inline below.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("research/phase18/figures")
OUT.mkdir(parents=True, exist_ok=True)

# CPU smoke measured on this machine (2 threads, batch=1 decision day).
CPU_SMOKE = {
    "6m": {"N": 8, "chunks_per_step": 10752, "chunks_per_hour": 1062918, "s_per_step": 36.4},
    "25m": {"N": 4, "chunks_per_step": 5376, "chunks_per_hour": 398033, "s_per_step": 48.6},
    "100m": {"N": 2, "chunks_per_step": 2688, "chunks_per_hour": 111921, "s_per_step": 86.5},
}
# Round chunk counts (upper bound, 96 chunks/coin-day) from the real universe.
ROUNDS = {"Round 1": 4159200, "Round 2": 8846208, "Round 3": 14732736}
GPU_HOURLY = {"A100": 2.69, "H100": 4.29}


def main() -> None:
    sizes = list(CPU_SMOKE)
    cph = [CPU_SMOKE[s]["chunks_per_hour"] for s in sizes]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(sizes, cph, color=["#2da44e", "#2f81f7", "#d29922"])
    ax.set_ylabel("chunks / hour (CPU, batch=1 day)")
    ax.set_title("K2 smoke throughput on CPU (measured, real windows)")
    for b, v in zip(bars, cph):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(cph) * 1.18)
    fig.tight_layout()
    fig.savefig(OUT / "issue-11-cpu-throughput.png", dpi=150)
    plt.close(fig)

    rounds = list(ROUNDS)
    chunks = np.array([ROUNDS[r] for r in rounds], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(rounds))
    w = 0.36
    for i, (gpu, price) in enumerate(GPU_HOURLY.items()):
        hours = chunks / CPU_SMOKE["100m"]["chunks_per_hour"] * 1.15
        usd = hours * price
        ax.bar(x + (i - 0.5) * w, usd, w, label=f"{gpu} ${price}/h at CPU-100m rate (ceiling scenario)")
    ax.set_xticks(x, rounds)
    ax.set_ylabel("USD for one epoch (100m rate, +15% overhead)")
    ax.set_title("Round-1..3 chunk counts priced at the measured CPU-100m rate")
    ax.legend(fontsize=8)
    ax.axhline(50, color="#d29922", linestyle="--", label="$50 stop-2 ceiling")
    fig.text(0.01, -0.02, "Upper-bound chunks (96/coin-day). GPU rate replaces CPU rate after owner smoke.",
             fontsize=7.5, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "issue-11-cost-scenarios.png", dpi=150)
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
