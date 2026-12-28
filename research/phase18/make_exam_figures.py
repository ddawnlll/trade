"""Generate the issue #2 figure under ``research/phase18/figures/`` from measured numbers.

Usage (from the repository root)::

    PYTHONPATH=src python research/phase18/make_exam_figures.py

Every plotted value is read from ``research/phase18/k1v2_baseline_2022_2024.json``,
the report written by ``exam.py`` after the frozen K1 v2 2x baseline was re-run on
panel_v3 for 2022, 2023 and 2024. No number is typed in by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from research.phase18.exam import SHARPE_MIN  # noqa: E402

OUT = HERE / "figures"
REPORT = HERE / "k1v2_baseline_2022_2024.json"
NAVY, TEAL, AMBER = "#34495e", "#1f77b4", "#d29922"


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path, f"({path.stat().st_size / 1024:.0f} KB)")


def baseline_figure() -> None:
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    years = ["2022", "2023", "2024"]
    s1 = [rep["per_year"][y]["sharpe_1x"] for y in years]
    s2 = [rep["per_year"][y]["sharpe_2x_cost"] for y in years]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]}
    )
    x = list(range(len(years)))
    w = 0.36
    b1 = ax1.bar([i - w / 2 for i in x], s1, width=w, color=NAVY, label="cost 1x")
    b2 = ax1.bar([i + w / 2 for i in x], s2, width=w, color=TEAL, label="cost 2x")
    for bars, vals in ((b1, s1), (b2, s2)):
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.03,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_xticks(x, years)
    ax1.set_ylim(0, 2.45)
    ax1.set_xlabel("test year")
    ax1.set_ylabel("annualized Sharpe (hourly net returns)")
    ax1.set_title(
        "K1 v2 2x baseline per year (gate 3 reference), measured",
        fontsize=10.5,
        loc="left",
        fontweight="bold",
    )
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)

    vals = [rep["stitched_1x_sharpe"], rep["stitched_2x_cost_sharpe"]]
    labels = ["stitched\ncost 1x", "stitched\ncost 2x"]
    bars = ax2.bar(labels, vals, color=[NAVY, TEAL], width=0.55)
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.03,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax2.axhline(SHARPE_MIN, color=AMBER, linestyle="--", linewidth=1.6)
    ax2.text(1.42, SHARPE_MIN + 0.04, f"gate 1 floor {SHARPE_MIN:g}", color=AMBER, fontsize=8.5, ha="right")
    ax2.set_ylim(0, 2.1)
    ax2.set_ylabel("2022-2024 stitched Sharpe")
    ax2.set_title("Stitched 26304 h, measured", fontsize=10.5, loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)

    n_hours = sum(rep["per_year"][y]["n_hours"] for y in years)
    fig.text(
        0.01,
        -0.03,
        f"panel_v3, 10,000 USDT, top30_pit | hours 8760 + 8760 + 8784 = {n_hours} | "
        f"Phase 17 reference {rep['reference_sharpe_phase17']:.16f} | "
        f"liquidations {rep['liquidations_1x']}",
        fontsize=8.5,
        color="#57606a",
    )
    fig.tight_layout()
    _save(fig, "issue-2-baseline.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_figure()
