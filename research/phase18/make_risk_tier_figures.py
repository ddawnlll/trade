"""Issue #17 figures from measured results only.

Usage (from the repository root, after run_risk_tiers.py):
    PYTHONPATH=src:. python research/phase18/make_risk_tier_figures.py
"""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
res = json.loads((REPO / "research/phase18/risk_tiers_2022_2024.json").read_text())
rows = res["cost1x"]
vols = [r["vol_target"] * 100 for r in rows]
labels = [f"{v:.0f}%" for v in vols]

fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(rows)); w = 0.35
ax.bar(x - w/2, [r["base"]["median_return_pct"] for r in rows], w, color="#2da44e", label="median return (base)")
ax.bar(x + w/2, [r["sharpe_minus25pct"]["median_return_pct"] for r in rows], w, color="#d29922", alpha=0.85,
       label="median return (Sharpe -25%)")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_xlabel("target annual volatility"); ax.set_ylabel("median 12m return (%)")
ax.set_title("Issue #17: median 12-month return by vol tier (block bootstrap, measured)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig(REPO / "research/phase18/figures/issue-17-median-return.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(x - w/2, [r["base"]["median_max_dd_pct"] for r in rows], w, color="#2f81f7", label="median max DD (base)")
ax.bar(x + w/2, [r["base"]["p95_max_dd_pct"] for r in rows], w, color="#8250df", alpha=0.75, label="p95 max DD (base)")
ax.axhline(50, color="#d29922", lw=1.2, ls="--", label="50% line")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_xlabel("target annual volatility"); ax.set_ylabel("max drawdown over 12 months (%)")
ax.set_title("Issue #17: drawdown by vol tier (measured)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig(REPO / "research/phase18/figures/issue-17-drawdown.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(x - w/2, [r["base"]["p_dd50_pct"] for r in rows], w, color="#d29922", label="P(DD>=50%) base")
ax.bar(x + w/2, [r["sharpe_minus25pct"]["p_dd50_pct"] for r in rows], w, color="#cf222e", alpha=0.8,
       label="P(DD>=50%) Sharpe -25%")
ax2 = ax.twinx()
ax2.plot(x, [r["base"]["p_ruin_liq_pct"] for r in rows], "o-", color="#57606a", lw=1.5, label="P(liquidation) base")
ax2.set_ylabel("P(liquidation) (%)")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_xlabel("target annual volatility"); ax.set_ylabel("P(max DD >= 50%) over 12 months (%)")
ax.set_title("Issue #17: tail probabilities by vol tier (measured)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig(REPO / "research/phase18/figures/issue-17-tail-probs.png", dpi=130); plt.close(fig)

for f in ("issue-17-median-return.png", "issue-17-drawdown.png", "issue-17-tail-probs.png"):
    p = REPO / "research/phase18/figures" / f
    print(f, p.stat().st_size, "bytes")
