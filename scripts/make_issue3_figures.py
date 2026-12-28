"""Figures for issue #3 (full 1-minute futures corpus verification).

Reads only measured evidence:
  * /home/quant/data/phase18_1m/coverage.csv
  * /home/quant/data/phase18_1m/verification_summary.json (+ by-coin-month CSV)
  * /home/quant/data/phase18_1m/compression_summary.json

Writes PNGs under research/phase18/figures/issue-3-*.png (< 300 KB each).
Nothing dated 2025-01-01 or later is read.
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

ROOT = Path("/home/quant/data/phase18_1m")
OUT = Path(__file__).resolve().parents[1] / "research" / "phase18" / "figures"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cov = pd.read_csv(ROOT / "coverage.csv")
    summ = json.loads((ROOT / "verification_summary.json").read_text())
    bycm = pd.read_csv(ROOT / "verification_by_coin_month.csv")

    # 1) rows per month + missing minutes
    import calendar

    def exp(ym):
        return calendar.monthrange(int(ym[:4]), int(ym[5:7]))[1] * 1440

    g = cov.groupby("month").agg(rows=("n_rows", "sum"), missing=("n_missing_minutes", "sum"))
    g["expected"] = [exp(m) * (cov["month"] == m).sum() for m in g.index]
    fig, ax1 = plt.subplots(figsize=(10, 3.6))
    ax1.bar(g.index, g["rows"] / 1e6, color="#2f81f7", label="stored 1m rows (M)")
    ax1.set_ylabel("rows (millions)")
    ax1.tick_params(axis="x", rotation=60, labelsize=7)
    ax2 = ax1.twinx()
    ax2.bar(g.index, g["missing"] / 1e3, color="#d29922", alpha=0.85,
            label="missing minutes (k)")
    ax2.set_ylabel("missing minutes (thousands)")
    ax1.set_title("Stored 1-minute rows and missing minutes by month (2020-07..2024-12)")
    fig.tight_layout()
    p1 = OUT / "issue-3-coverage-by-month.png"
    fig.savefig(p1, dpi=110)
    plt.close(fig)

    # 2) field match rates (complete hours)
    f = summ["comparison"]["fields"]
    labels = ["open", "high", "low", "close", "volume", "quote_volume",
              "trades", "taker_buy_vol", "taker_buy_quote_vol"]
    keys = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
            "taker_buy_volume", "taker_buy_quote_volume"]
    rates = [f[k]["tol_match_rate"] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bars = ax.bar(labels, [100 * (1 - r) for r in rates], color="#d29922")
    ax.set_ylabel("mismatching complete hours (%)")
    ax.set_title("Hourly field mismatches vs v3 panel (complete hours only, % of compared hours)")
    for b, k in zip(bars, keys):
        n_bad = f[k]["n_both_complete"] - f[k]["n_tol_match"]
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n_bad:,}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(0.05, max(100 * (1 - r) for r in rates) * 1.4))
    fig.tight_layout()
    p2 = OUT / "issue-3-field-mismatches.png"
    fig.savefig(p2, dpi=110)
    plt.close(fig)

    # 3) compression examples
    comp = json.loads((ROOT / "compression_summary.json").read_text())["cases"]
    labels3 = [f"{c['symbol']}\n{c['month']}" for c in comp]
    x = np.arange(len(comp))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(x - 0.2, [c["zip_bytes"] / 1024 for c in comp], width=0.4,
           color="#8250df", label="zip (Binance archive)")
    ax.bar(x + 0.2, [c["lossless_float64_zstd3_bytes"] / 1024 for c in comp], width=0.4,
           color="#2f81f7", label="parquet lossless float64 zstd-3 (shipped)")
    ax.set_xticks(x, labels3)
    ax.set_ylabel("KiB per coin-month")
    ax.set_title("Storage per example coin-month: zip vs shipped lossless parquet")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p3 = OUT / "issue-3-compression.png"
    fig.savefig(p3, dpi=110)
    plt.close(fig)

    for p in (p1, p2, p3):
        print(p, p.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
