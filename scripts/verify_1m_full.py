"""Full verification of the Phase-18 1-minute futures corpus (issue #3).

Reads every stored parquet under ``/home/quant/data/phase18_1m`` (no downloads),
re-checks it against the final ``coverage.csv`` and against the v3 hourly panel
(``data/panel_v3/hourly_panel.parquet``), and writes measured evidence:

* ``verification_summary.json``       - totals, seal check, comparison verdict
* ``verification_ledger.csv``         - one integrity row per coin-month (all files)
* ``verification_by_coin_month.csv``  - one comparison row per panel coin-month
* ``verification_mismatches.json``    - capped list of mismatching hours

Comparison semantics (honest, no filling):
  1m bars are aggregated to hourly bars with ``aggregate_hourly``.  Field-by-field
  comparison against the panel uses only *complete* hours (60 distinct minutes);
  hours with fewer than 60 minutes are counted separately and never silently
  compared.  A field "matches" under the pre-existing ``compare_hourly``
  tolerance (price/volume fields: ``|a-b| <= |panel|*1e-7 + 1e-9``; trades:
  exact).  Exact-equality counts are reported alongside.
  An ``open`` mismatch is classified *explained* when the hour's first traded
  minute is not the hour's first minute (leading zero-trade / missing minutes)
  and that first traded minute's open equals the panel open - i.e. the native
  hourly bar opens at the first trade while the 1m aggregation opens at the
  carried quote of the first (untraded) minute.  Every other mismatch in a
  complete hour is *unexplained* and listed.

Seal: every ``open_time_ms`` must be ``< 2025-01-01`` (1735689600000).  Nothing
dated 2025-01-01 or later is read.

Usage (pilot = first N plans in universe order):
    PYTHONPATH=src /home/quant/venv/bin/python scripts/verify_1m_full.py --limit-plans 40
    PYTHONPATH=src /home/quant/venv/bin/python scripts/verify_1m_full.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trade.data.minute_klines import (  # noqa: E402
    HOURLY_COLUMNS,
    PARQUET_COLUMNS,
    aggregate_hourly,
    assert_unsealed_inclusive,
    compare_hourly,
    expected_minutes,
    load_universe,
    plan_from_universe,
    read_parquet,
)
from trade.data.splits import V3_SEALED_CUTOFF_MS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL = REPO_ROOT / "data" / "panel_v3" / "hourly_panel.parquet"
DEFAULT_UNIVERSE = REPO_ROOT / "data" / "panel_v3" / "monthly_universe.parquet"
DEFAULT_ROOT = Path("/home/quant/data/phase18_1m")
HOUR_MS = 3_600_000
MAX_LISTED_MISMATCHES = 200


def first_traded_opens(df1m: pd.DataFrame) -> dict[int, tuple[int, float]]:
    """{hour_ms: (first_traded_minute_ms, its open)} for hours with any trades>0."""
    traded = df1m[df1m["trades"] > 0]
    if traded.empty:
        return {}
    traded = traded.sort_values("open_time_ms")
    hours = (traded["open_time_ms"].to_numpy(dtype=np.int64) // HOUR_MS) * HOUR_MS
    first_idx = {}
    opens = traded["open"].to_numpy(dtype=np.float64)
    times = traded["open_time_ms"].to_numpy(dtype=np.int64)
    for h, t, o in zip(hours.tolist(), times.tolist(), opens.tolist()):
        if h not in first_idx:
            first_idx[h] = (int(t), float(o))
    return first_idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    ap.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--limit-plans", type=int, default=None,
                    help="Pilot: only the first N universe plans (universe sort order).")
    args = ap.parse_args()

    t0 = time.time()
    uni = load_universe(args.universe)
    plans = plan_from_universe(uni)
    if args.limit_plans is not None:
        plans = plans[: args.limit_plans]
    plan_set = {(p.symbol, p.ym) for p in plans}
    cov = pd.read_csv(args.root / "coverage.csv")
    cov_by_key = {(r.symbol, r.month): r for r in cov.itertuples(index=False)}
    cov_status_counts = cov["status"].value_counts().to_dict()
    cov_rows_total = int(cov["n_rows"].sum())
    cov_missing_total = int(cov["n_missing_minutes"].sum())
    cov_parquet_bytes = int(cov["parquet_bytes"].sum())

    panel = pd.read_parquet(
        args.panel,
        columns=["open_time_ms", "symbol", "month", *HOURLY_COLUMNS],
    )
    assert_unsealed_inclusive(panel["open_time_ms"])
    panel_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    for key, grp in panel.groupby(["symbol", "month"], sort=False):
        panel_by_key[(str(key[0]), str(key[1]))] = grp

    ledger_rows: list[dict] = []
    compare_rows: list[dict] = []
    listed_mismatches: list[dict] = []
    n_unexplained_open = 0
    n_explained_open = 0
    n_other_unexplained_hours = 0
    err_counter: Counter = Counter()
    totals = {
        "files_read": 0, "rows_read": 0, "missing_minutes_read": 0,
        "parquet_bytes_read": 0, "dup_minutes_read": 0,
        "hours_complete_both": 0, "hours_complete_only_1m": 0,
        "hours_complete_only_panel": 0, "hours_incomplete_1m_side": 0,
        "hours_incomplete_panel_present": 0,
    }
    field_stats = {
        c: {"n_both_complete": 0, "n_exact": 0, "n_tol_match": 0,
            "max_absdiff": 0.0, "max_reldiff": 0.0}
        for c in HOURLY_COLUMNS
    }
    max_open_time = -1

    for idx, plan in enumerate(plans, 1):
        sym, ym = plan.symbol, plan.ym
        path = args.root / sym / f"{sym}-1m-{ym}.parquet"
        crow = cov_by_key.get((sym, ym))
        exp_min = expected_minutes(ym)
        rec: dict = {
            "symbol": sym, "month": ym, "expected_minutes": exp_min,
            "cov_status": None if crow is None else crow.status,
            "cov_n_rows": None if crow is None else int(crow.n_rows),
            "cov_n_missing": None if crow is None else int(crow.n_missing_minutes),
            "cov_parquet_bytes": None if crow is None else int(crow.parquet_bytes),
            "file_present": path.exists(),
            "ok": False, "error": None,
        }
        ledger_rows.append(rec)
        if not path.exists():
            rec["error"] = "missing_file"
            err_counter["missing_file"] += 1
            continue
        try:
            df1m = read_parquet(path)
        except Exception as exc:  # report, never hide
            rec["error"] = f"read_error:{type(exc).__name__}:{exc}"[:300]
            err_counter["read_error"] += 1
            continue
        totals["files_read"] += 1
        n_rows = int(len(df1m))
        totals["rows_read"] += n_rows
        totals["parquet_bytes_read"] += int(path.stat().st_size)
        ts = df1m["open_time_ms"].to_numpy(dtype=np.int64) if n_rows else np.empty(0, dtype=np.int64)
        n_uniq = int(len(np.unique(ts))) if n_rows else 0
        n_dup = n_rows - n_uniq
        totals["dup_minutes_read"] += n_dup
        missing_own = exp_min - n_uniq
        totals["missing_minutes_read"] += missing_own
        if n_rows:
            max_open_time = max(max_open_time, int(ts.max()))
        start_ms = int(pd.Timestamp(ym + "-01", tz="UTC").timestamp() * 1000)
        n_out_of_month = int(((ts < start_ms) | (ts >= start_ms + exp_min * 60_000)).sum()) if n_rows else 0
        rec.update({
            "n_rows": n_rows, "n_unique": n_uniq, "n_dup": n_dup,
            "n_missing_own": missing_own, "n_out_of_month": n_out_of_month,
            "first_ms": int(ts.min()) if n_rows else None,
            "last_ms": int(ts.max()) if n_rows else None,
            "parquet_bytes": int(path.stat().st_size),
            "sorted": bool(n_rows <= 1 or np.all(np.diff(ts) >= 0)),
            "month_aligned": bool(n_out_of_month == 0),
        })
        ok = True
        if crow is not None:
            if int(crow.n_rows) != n_rows: ok = False; rec["err_cov_rows"] = True
            if int(crow.n_missing_minutes) != missing_own: ok = False; rec["err_cov_missing"] = True
            if int(crow.parquet_bytes) != int(path.stat().st_size): ok = False; rec["err_cov_bytes"] = True
        else:
            ok = False; rec["err_no_cov_row"] = True
        if n_out_of_month: ok = False
        if n_dup: ok = False
        rec["ok"] = bool(ok)
        if not ok:
            err_counter["ledger_mismatch"] += 1

        # ---- panel comparison (only for coin-months present in the panel) ----
        pkey = (sym, ym)
        if pkey not in panel_by_key:
            continue
        p = panel_by_key[pkey]
        agg = aggregate_hourly(df1m) if n_rows else \
            pd.DataFrame(columns=["open_time_ms", *HOURLY_COLUMNS, "n_minutes"])
        agg_complete = agg[agg["n_minutes"] == 60] if len(agg) else agg
        agg_incomplete_n = int((agg["n_minutes"] < 60).sum()) if len(agg) else 0
        totals["hours_incomplete_1m_side"] += agg_incomplete_n
        full_keys = set(agg_complete["open_time_ms"].astype(int).tolist()) if len(agg_complete) else set()
        p_complete_keys = full_keys  # panel hours are complete by construction below
        # Panel-side completeness: a panel hour is "complete" for comparison
        # purposes when the 1m side has all 60 minutes; count panel hours that
        # have no complete 1m counterpart as only_panel, and any 1m hour
        # (complete or not) missing from the panel as only_1m.
        p_hours = set(p["open_time_ms"].astype(int).tolist())
        a_hours = set(agg["open_time_ms"].astype(int).tolist()) if len(agg) else set()
        both_complete = full_keys & p_hours
        only_1m_complete = full_keys - p_hours
        only_panel_complete = p_hours - full_keys
        incomplete_panel_present = (a_hours & p_hours) - both_complete
        totals["hours_complete_both"] += len(both_complete)
        totals["hours_complete_only_1m"] += len(only_1m_complete)
        totals["hours_complete_only_panel"] += len(only_panel_complete)
        totals["hours_incomplete_panel_present"] += len(incomplete_panel_present)

        crow2 = {"symbol": sym, "month": ym,
                 "panel_hours": int(len(p)), "agg_hours": int(len(agg)),
                 "hours_both_complete": int(len(both_complete)),
                 "hours_only_1m_complete": int(len(only_1m_complete)),
                 "hours_only_panel": int(len(only_panel_complete)),
                 "hours_incomplete_1m": agg_incomplete_n,
                 "hours_incomplete_panel_present": int(len(incomplete_panel_present)),
                 "n_1m_rows": n_rows}
        compare_rows.append(crow2)

        if both_complete:
            m = compare_hourly(df1m, p)
            m = m[m["open_time_ms"].isin(both_complete)].copy()
            # complete-hour set from aggregation must equal 'both' here
            first_traded = first_traded_opens(df1m)
            for c in HOURLY_COLUMNS:
                sub = m
                st = field_stats[c]
                st["n_both_complete"] += int(len(sub))
                exact = (sub[f"{c}_1m"] == sub[f"{c}_panel"])
                st["n_exact"] += int(exact.sum())
                st["n_tol_match"] += int(sub[f"{c}_match"].sum())
                if len(sub):
                    st["max_absdiff"] = max(st["max_absdiff"], float(sub[f"{c}_absdiff"].max()))
                    st["max_reldiff"] = max(st["max_reldiff"], float(sub[f"{c}_reldiff"].max()))
            bad_open = m[~m["open_match"]]
            for _, r in bad_open.iterrows():
                h = int(r["open_time_ms"])
                ft = first_traded.get(h)
                explained = bool(ft is not None and ft[0] != h
                                 and abs(ft[1] - float(r["open_panel"])) <= abs(float(r["open_panel"])) * 1e-7 + 1e-9)
                if explained:
                    n_explained_open += 1
                else:
                    n_unexplained_open += 1
                    if len(listed_mismatches) < MAX_LISTED_MISMATCHES:
                        listed_mismatches.append({
                            "symbol": sym, "month": ym, "open_time_ms": h,
                            "field": "open", "agg": float(r["open_1m"]),
                            "panel": float(r["open_panel"]),
                            "absdiff": float(r["open_absdiff"]),
                            "reldiff": float(r["open_reldiff"]) if pd.notna(r["open_reldiff"]) else None,
                            "first_traded_ms": None if ft is None else ft[0],
                            "first_traded_open": None if ft is None else ft[1],
                        })
            # any non-open field mismatch in a complete hour is unexplained
            other_bad = m[(~m["high_match"]) | (~m["low_match"]) | (~m["close_match"])
                          | (~m["volume_match"]) | (~m["quote_volume_match"])
                          | (~m["trades_match"]) | (~m["taker_buy_volume_match"])
                          | (~m["taker_buy_quote_volume_match"])]
            n_other_unexplained_hours += int(len(other_bad))
            for _, r in other_bad.iterrows():
                if len(listed_mismatches) >= MAX_LISTED_MISMATCHES:
                    break
                bad_fields = [c for c in ("high", "low", "close", "volume", "quote_volume",
                                           "trades", "taker_buy_volume", "taker_buy_quote_volume")
                              if not bool(r[f"{c}_match"])]
                listed_mismatches.append({
                    "symbol": sym, "month": ym, "open_time_ms": int(r["open_time_ms"]),
                    "field": ",".join(bad_fields),
                    "agg": {c: float(r[f"{c}_1m"]) for c in bad_fields},
                    "panel": {c: float(r[f"{c}_panel"]) for c in bad_fields},
                })
            crow2["n_open_mismatch_complete"] = int(len(bad_open))
            crow2["n_other_mismatch_hours"] = int(len(other_bad))
        else:
            crow2["n_open_mismatch_complete"] = 0
            crow2["n_other_mismatch_hours"] = 0

        if idx % 250 == 0:
            print(f"[verify] {idx}/{len(plans)} compared={len(compare_rows)} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    ledger = pd.DataFrame(ledger_rows)
    comp = pd.DataFrame(compare_rows)
    seal_ok = bool(max_open_time < V3_SEALED_CUTOFF_MS) if max_open_time >= 0 else True
    summary = {
        "plans_attempted": len(plans), "plans_total_universe": 8058,
        "pilot": args.limit_plans is not None,
        "files_read": totals["files_read"],
        "rows_read": totals["rows_read"],
        "missing_minutes_read": totals["missing_minutes_read"],
        "expected_upper_bound_minutes": sum(expected_minutes(p.ym) for p in plans),
        "duplicate_minutes": totals["dup_minutes_read"],
        "parquet_bytes_read": totals["parquet_bytes_read"],
        "max_open_time_ms": max_open_time if max_open_time >= 0 else None,
        "sealed_cutoff_ms": int(V3_SEALED_CUTOFF_MS),
        "seal_ok_max_lt_cutoff": seal_ok,
        "coverage_csv": {
            "status_counts": {str(k): int(v) for k, v in cov_status_counts.items()},
            "rows_total": cov_rows_total, "missing_total": cov_missing_total,
            "parquet_bytes_total": cov_parquet_bytes,
            "rows_match_plans_subset": (cov_rows_total == totals["rows_read"]) if args.limit_plans is None else None,
        },
        "ledger_errors": dict(err_counter),
        "ledger_ok_files": int(ledger["ok"].sum()) if len(ledger) else 0,
        "comparison": {
            "coin_months_compared": int(len(comp)),
            **{k: int(v) for k, v in totals.items()
               if k.startswith("hours_")},
            "explained_open_mismatches": n_explained_open,
            "unexplained_open_mismatches": n_unexplained_open,
            "other_unexplained_hours": n_other_unexplained_hours,
            "fields": {},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    for c, st in field_stats.items():
        summary["comparison"]["fields"][c] = {
            **st,
            "exact_rate": (st["n_exact"] / st["n_both_complete"]) if st["n_both_complete"] else None,
            "tol_match_rate": (st["n_tol_match"] / st["n_both_complete"]) if st["n_both_complete"] else None,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(args.out / "verification_ledger.csv", index=False)
    comp.to_csv(args.out / "verification_by_coin_month.csv", index=False)
    (args.out / "verification_summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8")
    (args.out / "verification_mismatches.json").write_text(
        json.dumps({"listed": listed_mismatches,
                    "n_unexplained_open": n_unexplained_open,
                    "n_explained_open": n_explained_open,
                    "n_other_unexplained_hours": n_other_unexplained_hours,
                    "cap": MAX_LISTED_MISMATCHES}, indent=1, default=str), encoding="utf-8")
    print("[verify] summary:", json.dumps(
        {k: v for k, v in summary.items() if k != "comparison"}, indent=1), flush=True)
    print("[verify] comparison:", json.dumps(summary["comparison"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
