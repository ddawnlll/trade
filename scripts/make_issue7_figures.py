"""Regenerate the issue #7 GDELT pilot figures from the measured tables.

Run from the work folder:
    PATH=/home/quant/venv/bin:$PATH kos python scripts/make_issue7_figures.py

Inputs (measured, committed):
  research/phase18/gdelt_pilot_summary.json
  research/phase18/gdelt_pilot_daily.csv.gz   (or pilot_daily.parquet on Modal)
Outputs:
  research/phase18/figures/issue-7-coverage.png   (articles per coin, Oct 2024)
  research/phase18/figures/issue-7-audit.png      (kept / rejected audit rates)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PHASE18 = REPO / "research" / "phase18"
FIGDIR = PHASE18 / "figures"
GREEN = "#2da44e"
AMBER = "#d29922"
GREY = "#57606a"
BLUE = "#2f81f7"


def main() -> int:
    summary = json.loads((PHASE18 / "gdelt_pilot_summary.json").read_text(encoding="utf-8"))
    per_coin = pd.DataFrame(summary["per_coin"]).T.reset_index().rename(columns={"index": "base"})
    if len(per_coin):
        per_coin = per_coin.sort_values("n_articles", ascending=True).tail(20)
        fig, ax = plt.subplots(figsize=(10, 5.2))
        colors = [GREEN if b in ("BTC", "ETH", "SOL", "LINK", "NEAR") else BLUE for b in per_coin["base"]]
        ax.barh(per_coin["base"], per_coin["n_articles"].astype(float), color=colors, edgecolor="none")
        ax.set_xlabel("matched articles in October 2024 (articles)")
        ax.set_title("Issue #7 GDELT pilot — articles per coin (top 20, Oct 2024)")
        for i, v in enumerate(per_coin["n_articles"].astype(float)):
            ax.text(v + max(1, 0.01 * v), i, f"{int(v)}", va="center", fontsize=8)
        fig.tight_layout()
        out = FIGDIR / "issue-7-coverage.png"
        fig.savefig(out, dpi=110)
        print("wrote", out, out.stat().st_size, "bytes")

    labels = ["kept\nprecision", "rejected\ncorrect"]
    vals = [float(summary["audit_kept_precision"]), float(summary["audit_rejected_correct_rate"])]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, vals, color=[GREEN, GREY], edgecolor="none", width=0.55)
    ax.set_ylabel("fraction correct (100 hand-checked each)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Issue #7 audit — 100 kept + 100 rejected near-misses")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    out = FIGDIR / "issue-7-audit.png"
    fig.savefig(out, dpi=110)
    print("wrote", out, out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
