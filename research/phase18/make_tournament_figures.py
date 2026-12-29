"""Tournament-arm figures (issue #16): expectancy by variant and the cost wall.

Reads the committed trades CSV only (never re-runs the strategy); every plotted
value is a number measured in tournament_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIGDIR = REPO / "research" / "phase18" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

res = json.loads((REPO / "research/phase18/tournament_results.json").read_text(encoding="utf-8"))
trades = pd.read_csv(REPO / "research/phase18/tournament_trades.csv")

# --- Figure 1: mean net per trade at 1x and 2x cost, by variant ---
labels = [v["variant"].replace("T16-", "") for v in res["variants"]]
m1 = [v["summary"]["mean_bps"] for v in res["variants"]]
m2 = [v["summary"]["mean_cost2_bps"] for v in res["variants"]]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(x - 0.21, m1, width=0.42, color="#2f81f7", label="mean net, 1x cost (bps/trade)")
ax.bar(x + 0.21, m2, width=0.42, color="#d29922", label="mean net, 2x cost (bps/trade)")
ax.axhline(0, color="#8b949e", linewidth=1)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
ax.set_ylabel("mean net return (bps per trade)")
ax.set_title("Tournament arm: expectancy per trade, 1x vs 2x cost (all 8 variants negative at 2x)")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(FIGDIR / "issue-16-expectancy.png", dpi=130)
plt.close(fig)

# --- Figure 2: distribution of 2x-cost outcomes (TRAIL pair) ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, vid, title in [
    (axes[0], "T16-TOP30-S05-TRAIL", "TOP30, 0.5x ATR stop, trail (n=424)"),
    (axes[1], "T16-TOP30-S10-TRAIL", "TOP30, 1.0x ATR stop, trail (n=424)"),
]:
    vals = trades.loc[trades.variant == vid, "net2_frac"].to_numpy() * 1e4
    ax.hist(vals, bins=45, color="#2f81f7", edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#d29922", linewidth=1.2)
    ax.axvline(float(np.mean(vals)), color="#2da44e", linewidth=1.4, linestyle="--")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("net return per trade at 2x cost (bps)")
axes[0].set_ylabel("trades")
fig.suptitle("Outcome distribution: small wins frequent, mean (green dashed) below zero", fontsize=10)
fig.tight_layout()
fig.savefig(FIGDIR / "issue-16-outcomes.png", dpi=130)
plt.close(fig)
print("wrote figures:", sorted(p.name for p in FIGDIR.glob("issue-16-*.png")))
