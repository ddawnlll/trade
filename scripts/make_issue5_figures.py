"""Regenerate the three Phase-18 issue #5 figures from the committed coverage tables + pilot store.

Run from the work folder:
    PYTHONPATH=src /home/quant/venv/bin/python scripts/make_issue5_figures.py

Inputs (measured, never illustrative):
  * research/phase18/oi_coverage.csv.gz         (S3 listing coverage, coin x month)
  * research/phase18/oi_measured.csv            (pilot download, measured rows/days)
  * /home/quant/data/phase18_metrics/ETHUSDT/ETHUSDT-metrics-2021-12.parquet (pilot)
Outputs:
  * research/phase18/figures/issue-5-coverage-by-month.png
  * research/phase18/figures/issue-5-missing-and-lag.png
  * research/phase18/figures/issue-5-pilot-gaps.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from trade.data import open_interest as oi  # noqa: E402

PHASE18 = REPO / "research" / "phase18"
FIGDIR = PHASE18 / "figures"
STORE = Path("/home/quant/data/phase18_metrics")

GREEN = "#2da44e"
AMBER = "#d29922"
PURPLE = "#8250df"
BLUE = "#2f81f7"
GREY = "#57606a"


def fig_coverage_by_month() -> None:
    cov = pd.read_csv(PHASE18 / "oi_coverage.csv.gz", dtype={"symbol": str, "month": str})
    cov = cov[cov["in_universe"].astype(bool)]
    months = sorted(cov["month"].unique())
    comp = [int((cov.loc[cov["month"] == m, "status"] == "complete").sum()) for m in months]
    part = [int((cov.loc[cov["month"] == m, "status"] == "partial").sum()) for m in months]
    miss = [int((cov.loc[cov["month"] == m, "status"] == "missing").sum()) for m in months]

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    x = range(len(months))
    ax.bar(x, comp, color=GREEN, label="complete (all days archived)")
    ax.bar(x, part, bottom=comp, color=PURPLE, label="partial (some days archived)")
    ax.bar(x, miss, bottom=[c + p for c, p in zip(comp, part)], color=AMBER, label="missing (no archived day)")
    ax.set_xticks(list(x)[::6])
    ax.set_xticklabels(months[::6], rotation=0, fontsize=8)
    ax.set_ylabel("v3-universe coin-months (count)")
    ax.set_xlabel("month (UTC), 2020-07 .. 2024-12")
    ax.set_title("Binance Vision daily/metrics archive coverage by month (v3 universe, coin-months)", fontsize=10)
    ax.axvline(months.index("2021-12"), color=GREY, lw=0.8, ls="--")
    ax.text(months.index("2021-12") + 0.4, ax.get_ylim()[1] * 0.93,
            "2021-12: first month with archive\nfor almost every coin (130 on 12-01)", fontsize=7, color=GREY)
    ax.axvspan(months.index("2023-01"), len(months) - 0.5, color=BLUE, alpha=0.06, lw=0)
    ax.text(months.index("2023-01") + 3, ax.get_ylim()[1] * 0.06, "testable years 2023-2024 (all coin-months archived)",
            fontsize=7, color=BLUE)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = FIGDIR / "issue-5-coverage-by-month.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out, out.stat().st_size, "bytes")


def fig_missing_and_lag() -> None:
    df = oi.read_month(STORE, "ETHUSDT", "2021-12")
    start = oi.date_bounds_ms("2021-11-30")[0] + 18 * 3_600_000  # 18:00 UTC
    end = oi.date_bounds_ms("2021-12-01")[0] + 6 * 3_600_000  # 06:00 UTC
    g = oi.align_to_grid(df, start, end)
    t = pd.to_datetime(g["ts_ms"], unit="ms", utc=True)

    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=150)
    miss = g["missing"].to_numpy()
    val = g["sum_open_interest"].to_numpy(dtype=float)
    ax.plot(t, val, color=BLUE, lw=1.4, label="aligned sum_open_interest (grid time)")
    first_present = g.loc[~g["missing"], "ts_ms"].iloc[0]
    ax.axvspan(t.iloc[0], pd.Timestamp(first_present, unit="ms", tz="UTC"), color=AMBER, alpha=0.25, lw=0,
               label="missing=True, value NaN (never 0)")
    ax.axvline(pd.Timestamp("2021-12-01 00:00", tz="UTC"), color=GREY, ls=":", lw=1.2)
    ax.axvline(pd.Timestamp(first_present, unit="ms", tz="UTC"), color=GREEN, ls="--", lw=1.2)
    ax.text(pd.Timestamp("2021-12-01 00:00", tz="UTC"), ax.get_ylim()[1], "snapshot stamped 00:00\n(not visible yet)",
            fontsize=7, color=GREY, va="top", ha="right")
    ax.text(pd.Timestamp(first_present, unit="ms", tz="UTC"), ax.get_ylim()[1],
            "  first visible slot 00:05\n  (lag = 1 x 5 min)", fontsize=7, color=GREEN, va="top")
    ax.annotate(f"{int(miss.sum())} missing slots in this window (all NaN)",
                xy=(t.iloc[5], ax.get_ylim()[1] * 0.55), fontsize=7, color=AMBER)
    ax.set_title("ETHUSDT: archive starts 2021-12-01; pre-2021-12 slots are 'missing', first value at 00:05 UTC", fontsize=10)
    ax.set_xlabel("decision grid time (UTC)")
    ax.set_ylabel("sum_open_interest (BTC-lot / ETH contracts)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = FIGDIR / "issue-5-missing-and-lag.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out, out.stat().st_size, "bytes")


def fig_pilot_gaps() -> None:
    m = pd.read_csv(PHASE18 / "oi_measured.csv", dtype={"symbol": str, "month": str})
    m = m[m["status"] != "ok"].copy()
    m["label"] = m["symbol"] + " " + m["month"]
    m = m.sort_values(["days_http_404", "status"], ascending=[True, True])
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    y = range(len(m))
    ax.barh(y, m["days_ok"], color=GREEN, label="days with archive (ok)")
    ax.barh(y, m["days_http_404"], left=m["days_ok"], color=AMBER, label="days missing (HTTP 404, recorded)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(m["label"], fontsize=6.5)
    ax.set_xlabel("days in the calendar month")
    ax.set_title("Pilot: measured archive gaps (11 partial + 5 empty coin-months; 42 ok not shown)", fontsize=10)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = FIGDIR / "issue-5-pilot-gaps.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig_coverage_by_month()
    fig_missing_and_lag()
    fig_pilot_gaps()
