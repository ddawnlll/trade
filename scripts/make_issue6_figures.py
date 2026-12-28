"""Regenerate the issue #6 coverage figure from the committed measured table.

Run from the work folder:
    PATH=/home/quant/venv/bin:$PATH kos python scripts/make_issue6_figures.py

Input (measured): research/phase18/internet_measured.csv
Output: research/phase18/figures/issue-6-coverage.png
"""

from __future__ import annotations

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


def main() -> int:
    m = pd.read_csv(PHASE18 / "internet_measured.csv")
    # Exam window coverage: rows present in 2022-01-01..2024-12-31 (1096 days).
    m = m.sort_values("exam_n", ascending=True)
    labels = [f"{s} · {ser}" for s, ser in zip(m["source"], m["series"])]
    vals = m["exam_n"].to_numpy(dtype=float)
    allowed = m["model_allowed"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    colors = [GREEN if a else AMBER for a in allowed]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars = ax.barh(labels, vals, color=colors, edgecolor="none")
    ax.set_xlabel("days present in exam window 2022-01-01..2024-12-31 (days)")
    ax.set_title("Issue #6 daily internet series — measured exam-window coverage")
    ax.set_xlim(0, 1150)
    for b, v in zip(bars, vals):
        ax.text(v + 12, b.get_y() + b.get_height() / 2, f"{int(v)}", va="center", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEN, label="model-allowed"),
                       Patch(color=AMBER, label="recorded, model-blocked (licence)")],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    out = FIGDIR / "issue-6-coverage.png"
    fig.savefig(out, dpi=110)
    print("wrote", out, out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
