"""Regenerate the three Phase-18 issue #4 figures from the committed coverage tables.

Run from the work folder:
    PYTHONPATH=src /home/quant/venv/bin/python scripts/make_issue4_figures.py

Inputs (measured, never illustrative):
  * research/phase18/spot_1m_summary.json
  * research/phase18/spot_1m_coverage_by_year.csv
  * research/phase18/spot_1m_coverage_by_month.csv
Outputs:
  * research/phase18/figures/issue-4-coverage-by-year.png
  * research/phase18/figures/issue-4-training-candles.png
  * research/phase18/figures/issue-4-coverage-by-month.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PHASE18 = REPO / "research" / "phase18"
FIGDIR = PHASE18 / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

GREEN = "#2da44e"
AMBER = "#d29922"
BLUE = "#2f81f7"
GREY = "#57606a"
NAVY = "#34495e"


def _save(fig, name: str) -> None:
    out = FIGDIR / name
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", out, out.stat().st_size, "bytes")


def fig_by_year() -> None:
    yr = pd.read_csv(PHASE18 / "spot_1m_coverage_by_year.csv", dtype={"year": str})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    bars = ax1.bar(yr["year"], yr["candles"] / 1e6, color=BLUE, width=0.65)
    for b, v in zip(bars, yr["candles"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0,
                 f"{v / 1e6:.2f}M", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, 175)
    ax1.set_xlabel("calendar year (UTC)")
    ax1.set_ylabel("one-minute candles (millions)")
    ax1.set_title("Spot 1m candles per year, 2017-08 .. 2024-12 (measured)", fontsize=10, loc="left")
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)

    colors = [AMBER if v < 99 else GREEN for v in yr["coverage_pct"]]
    bars2 = ax2.bar(yr["year"], yr["coverage_pct"], color=colors, width=0.65)
    for b, v in zip(bars2, yr["coverage_pct"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.axhline(100, color=GREY, lw=0.8, ls="--")
    ax2.set_ylim(75, 104)
    ax2.set_xlabel("calendar year (UTC)")
    ax2.set_ylabel("candles / expected minutes (%)")
    ax2.set_title("Coverage of each year against the calendar (measured)", fontsize=10, loc="left")
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=1.5)
    _save(fig, "issue-4-coverage-by-year.png")


def fig_training_candles() -> None:
    s = json.loads((PHASE18 / "spot_1m_summary.json").read_text(encoding="utf-8"))
    rounds = s["rounds"]["training_candles"]
    total = s["totals"]["candles"]
    names = list(rounds)
    labels = ["test 2022\ntrain < 2021-12-25", "test 2023\ntrain < 2022-12-25",
              "test 2024\ntrain < 2023-12-25"]
    vals = [rounds[n] / 1e6 for n in names]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bars = ax.bar(labels, vals, color=[GREEN, BLUE, NAVY], width=0.55)
    for b, n in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
                f"{rounds[n]:,}\n({rounds[n] / total * 100:.1f}% of all)", ha="center", va="bottom",
                fontsize=8.5)
    ax.axhline(total / 1e6, color=AMBER, lw=1.2, ls="--")
    ax.text(2.45, total / 1e6 + 4, f"all spot candles: {total:,}", ha="right", va="bottom",
            fontsize=8, color=AMBER)
    ax.set_ylim(0, 620)
    ax.set_ylabel("training candles (millions)")
    ax.set_title("One-minute candles available for training in each Phase-18 round (measured)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "issue-4-training-candles.png")


def fig_by_month() -> None:
    mo = pd.read_csv(PHASE18 / "spot_1m_coverage_by_month.csv", dtype={"month": str})
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    x = range(len(mo))
    ax.bar(x, mo["candles"] / 1e6, color=BLUE, width=0.85, label="candles in the month")
    ax.set_xticks(list(x)[::6])
    ax.set_xticklabels(mo["month"].iloc[::6], rotation=0, fontsize=7.5)
    ax.set_xlim(-0.8, len(mo) - 0.2)
    ax.set_ylim(0, 16.5)
    ax.set_xlabel("month (UTC), 2017-08 .. 2024-12")
    ax.set_ylabel("candles (millions)")
    ax.set_title("Spot 1m candle coverage per month (measured, all 12,824 coin-months read back)",
                 fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(list(x), mo["spot_symbols"], color=GREEN, lw=1.6, label="spot coins active")
    ax2.set_ylabel("spot coins with data (count)", color=GREEN)
    ax2.tick_params(axis="y", colors=GREEN)
    ax2.set_ylim(0, 340)
    for cut, lab in ((mo.index[mo["month"] == "2022-01"][0], "round 1 cutoff"),
                     (mo.index[mo["month"] == "2023-01"][0], "round 2 cutoff"),
                     (mo.index[mo["month"] == "2024-01"][0], "round 3 cutoff")):
        ax.axvline(cut - 0.5, color=GREY, lw=0.8, ls="--")
        ax.text(cut + 0.4, 14.6, lab, fontsize=7, color=GREY, rotation=0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    _save(fig, "issue-4-coverage-by-month.png")


def main() -> None:
    fig_by_year()
    fig_training_candles()
    fig_by_month()


if __name__ == "__main__":
    main()
