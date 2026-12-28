"""Download Binance Vision USDT-M 1m monthly archives (2020-07..2024-12) losslessly.

Usage (from repo root, with the project venv):
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_1m.py --limit 24 --workers 3
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_1m.py --workers 3 --verify-panel
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_1m.py --verify-only

Safety:
  * Only months 2020-07..2024-12 are ever requested (trade.data.minute_klines enforces it).
  * Every zip is SHA-256-verified against Binance `.CHECKSUM` before parsing.
  * Missing archives (404) are recorded in the coverage table, never filled.
  * Output lives OUTSIDE the repo by default (/home/quant/data/phase18_1m) because
    parquet payloads are gitignored and far above GitHub's 100 MB file limit.
  * At most `--workers` (default 3) concurrent downloads; resumable (cached files skipped).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trade.data.minute_klines import (  # noqa: E402
    CoinMonthPlan,
    assert_unsealed_inclusive,
    coverage_table,
    download_coin_month,
    expected_minutes,
    list_vision_symbols,
    load_universe,
    month_bounds_ms,
    plan_from_universe,
    read_parquet,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSE = REPO_ROOT / "data" / "panel_v3" / "monthly_universe.parquet"
DEFAULT_PANEL = REPO_ROOT / "data" / "panel_v3" / "hourly_panel.parquet"
DEFAULT_OUT = Path("/home/quant/data/phase18_1m")


def _load_panel_subset(symbols: set[str], months: set[str]) -> dict[tuple[str, str], int]:
    """Count v3 hourly rows per (symbol, month) without loading the whole panel twice."""
    import pandas as pd

    hp = pd.read_parquet(DEFAULT_PANEL, columns=["open_time_ms", "symbol", "month"])
    hp = hp[hp["symbol"].isin(symbols) & hp["month"].isin(months)]
    return hp.groupby(["symbol", "month"]).size().to_dict()


def verify_against_panel(out_root: Path, plans: list[CoinMonthPlan], cov) -> dict:
    """Aggregate downloaded 1m to hourly and compare with the v3 panel (report diffs)."""
    import pandas as pd

    from trade.data.minute_klines import compare_hourly

    have = cov[cov["parquet_bytes"] > 0]
    if have.empty:
        return {"n_compared_coin_months": 0, "note": "no parquet files to compare"}
    symbols = set(have["symbol"])
    months = set(have["month"])
    panel = pd.read_parquet(
        DEFAULT_PANEL,
        columns=["open_time_ms", "symbol", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"],
    )
    panel = panel[panel["symbol"].isin(symbols)]
    panel["month"] = pd.to_datetime(panel["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
    panel = panel[panel["month"].isin(months)]

    per_month, totals = [], {"hours_both": 0, "hours_only_1m": 0, "hours_only_panel": 0}
    for _, row in have.iterrows():
        sym, ym = row["symbol"], row["month"]
        p = panel[(panel["symbol"] == sym) & (panel["month"] == ym)]
        if p.empty:
            continue
        path = out_root / sym / f"{sym}-1m-{ym}.parquet"
        try:
            df1m = read_parquet(path)
        except Exception as exc:  # report, never hide
            per_month.append({"symbol": sym, "month": ym, "error": str(exc)})
            continue
        m = compare_hourly(df1m, p)
        rec = {
            "symbol": sym, "month": ym,
            "hours_both": int(m["in_both"].sum()),
            "hours_only_1m": int(m["only_1m"].sum()),
            "hours_only_panel": int(m["only_panel"].sum()),
            "n_1m_rows": int(len(df1m)),
        }
        for c in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"):
            sub = m[m["in_both"]]
            rec[f"{c}_match_rate"] = float(sub[f"{c}_match"].mean()) if len(sub) else None
            rec[f"{c}_max_absdiff"] = float(sub[f"{c}_absdiff"].max()) if len(sub) else None
            rec[f"{c}_max_reldiff"] = float(sub[f"{c}_reldiff"].max()) if len(sub) else None
        per_month.append(rec)
        for k in totals:
            totals[k] += rec[k]
    totals["n_compared_coin_months"] = len([r for r in per_month if "hours_both" in r])
    totals["per_month"] = per_month
    assert_unsealed_inclusive(panel["open_time_ms"])
    return totals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="Only first N coin-months (pilot).")
    ap.add_argument("--workers", type=int, default=3, help="Concurrent downloads (max 3).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    ap.add_argument("--verify-panel", action="store_true", help="Compare aggregated hourly vs v3 panel.")
    ap.add_argument("--verify-only", action="store_true", help="Skip downloading; just verify existing files.")
    ap.add_argument("--list-symbols", action="store_true", help="Also compare universe vs Vision symbol names.")
    args = ap.parse_args()
    if args.workers > 3:
        raise SystemExit("--workers capped at 3 on this shared machine")

    uni = load_universe(args.universe)
    plans = plan_from_universe(uni)
    print(f"[1m] universe: {len(plans)} coin-months, {len({p.symbol for p in plans})} symbols, "
          f"{sum(expected_minutes(p.ym) for p in plans)} expected minutes (upper bound)", flush=True)
    if args.list_symbols:
        vision = set(list_vision_symbols())
        have = {p.symbol for p in plans}
        print(f"[1m] vision symbols={len(vision)} universe-not-in-vision={sorted(have - vision)}", flush=True)

    queue = plans[: args.limit] if args.limit else plans
    results = []
    t0 = time.time()
    if not args.verify_only:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(download_coin_month, p, args.out): p for p in queue}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if i % 10 == 0 or r.status not in ("ok", "cached"):
                    print(f"[1m] {i}/{len(queue)} {r.symbol} {r.ym} {r.status} rows={r.n_rows} "
                          f"miss={r.n_missing_minutes} elapsed={time.time()-t0:.0f}s", flush=True)
        print(f"[1m] download done in {time.time()-t0:.0f}s", flush=True)
    else:
        for p in queue:  # cheap cached accounting only
            results.append(download_coin_month(p, args.out))

    cov = coverage_table(results)
    cov_path = args.out / "coverage.csv"
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(cov_path, index=False)
    by_status = cov.groupby("status").agg(n=("symbol", "size"), rows=("n_rows", "sum"),
                                           zip_b=("zip_bytes", "sum"), pq_b=("parquet_bytes", "sum")).to_dict("index")
    summary = {
        "n_planned": len(plans), "n_attempted": len(queue),
        "total_rows": int(cov["n_rows"].sum()), "total_missing_minutes": int(cov["n_missing_minutes"].sum()),
        "expected_minutes_upper_bound": int(sum(expected_minutes(p.ym) for p in queue)),
        "total_zip_bytes": int(cov["zip_bytes"].sum()), "total_parquet_bytes": int(cov["parquet_bytes"].sum()),
        "elapsed_s": round(time.time() - t0, 1), "by_status": by_status,
        "max_open_time_ms": int(cov["last_ms"].max()) if cov["last_ms"].notna().any() else None,
        "sealed_cutoff_ms": 1735689600000,
    }
    print("[1m] summary:", json.dumps(summary, indent=1), flush=True)
    (args.out / "download_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    if args.verify_panel:
        verdict = verify_against_panel(args.out, queue, cov)
        (args.out / "panel_comparison.json").write_text(json.dumps(verdict, indent=1, default=str), encoding="utf-8")
        print("[1m] panel comparison:", json.dumps({k: v for k, v in verdict.items() if k != "per_month"}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
