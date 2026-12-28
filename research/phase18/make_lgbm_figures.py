"""Issue #9 figures from measured results only (run after the 6 rounds).

Usage (from the repository root, hourly npz present beside lgbm_results.json):
    PYTHONPATH=src python research/phase18/make_lgbm_figures.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
res = json.loads((REPO / "research/phase18/lgbm_results.json").read_text())
base = res["baseline"]
print("baseline stitched 1x:", base["stitched_sharpe_1x"])


def series(br, y, cm="1x"):
    z = np.load(REPO / "research/phase18/lgbm_hourly.npz")
    return z[f"lgbm_{br}_{y}_{cm}"]


def cum(s):
    return np.cumprod(1.0 + np.asarray(s)) - 1.0


fig, ax = plt.subplots(figsize=(8, 3.2))
z = np.load(REPO / "research/phase18/lgbm_hourly.npz")
for y in (2022, 2023, 2024):
    ax.plot(cum(z[f"k1v2_{y}_1x"]), ".", ms=1, label=f"K1 v2 {y}")
    for br in ("no_oi", "with_oi"):
        s = series(br, y)
        ax.plot(cum(s), ".", ms=1, alpha=0.7, label=f"LGBM {br} {y}")
ax.set_title("Issue #9: cumulative hourly net return at 1x cost (measured)")
ax.set_xlabel("hour"); ax.set_ylabel("cumulative return (fraction)")
ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig(REPO / "research/phase18/figures/issue-9-equity.png", dpi=130)
plt.close(fig)

rows = []
for br in ("no_oi", "with_oi"):
    for y in (2022, 2023, 2024):
        r = res["branches"][br]["rounds"][str(y)]
        rows.append((f"LGBM {br} {y}", r["sharpe_1x"], r["sharpe_2x_cost"]))
        rows.append((f"K1v2 {y}", base["per_year_sharpe_1x"][str(y)], None))
fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(rows))
ax.bar(x, [r[1] for r in rows], color="#2f81f7", label="Sharpe 1x")
ax.bar([i for i, r in enumerate(rows) if r[2] is not None],
       [r[2] for r in rows if r[2] is not None], color="#d29922", alpha=0.75, label="Sharpe 2x cost (LGBM only)")
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("annualised Sharpe"); ax.axhline(0, color="#57606a", lw=0.8)
ax.set_title(f"Issue #9: per-year Sharpe, LGBM vs frozen K1 v2 (stitched K1 v2 1x={base['stitched_sharpe_1x']:.4f})")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
fig.savefig(REPO / "research/phase18/figures/issue-9-sharpe.png", dpi=130)
plt.close(fig)
for f in ("issue-9-equity.png", "issue-9-sharpe.png"):
    p = REPO / "research/phase18/figures" / f
    print(f, p.stat().st_size)
