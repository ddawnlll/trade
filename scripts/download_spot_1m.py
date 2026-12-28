"""Spot 1m: measure first, then download (Phase 18, issue #4).

Usage (from repo root, with the project venv):
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_spot_1m.py --measure-only
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_spot_1m.py --limit 24 --workers 3
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_spot_1m.py --workers 3
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_spot_1m.py --verify-only

Safety:
  * Only months 2017-08..2024-12 are ever requested (spot_minute_klines enforces it).
  * ``--measure-only`` lists S3 names/sizes only; no price bytes are fetched.
  * Every zip is SHA-256-verified against Binance `.CHECKSUM` before parsing.
  * Missing archives (404) are recorded in the coverage table, never filled.
  * Stablecoin / leveraged-token pairs are excluded and reported, never downloaded.
  * Output lives OUTSIDE the repo (/home/quant/data/phase18_spot_1m by default);
    at most --workers (default 3) concurrent downloads; resumable (cached skipped).
  * Writes coverage.csv, mapping.csv, measure.json, download_summary.json and
    round_training_counts.json (exact per-round training-row counts).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trade.data.spot_minute_klines import (  # noqa: E402
    PHASE18_ROUNDS,
    SpotCoinMonthPlan,
    assert_unsealed_inclusive,
    build_mapping,
    classify_spot_symbol,
    coverage_table,
    download_coin_month,
    expected_minutes,
    list_spot_1m_sizes,
    list_spot_symbols,
    plan_from_mapping,
    scan_open_times,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSE = REPO_ROOT / "data" / "panel_v3" / "monthly_universe.parquet"
DEFAULT_OUT = Path("/home/quant/data/phase18_spot_1m")


def _load_futures_symbols(universe_path: Path) -> list[str]:
    import pandas as pd

    df = pd.read_parquet(universe_path, columns=["symbol", "month"])
    assert df["month"].max() <= "2024-12", "v3 universe must end before the sealed cutoff"
    return sorted(df["symbol"].astype(str).unique().tolist())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="Only first N coin-months (pilot).")
    ap.add_argument("--workers", type=int, default=3, help="Concurrent downloads (max 3).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    ap.add_argument("--measure-only", action="store_true",
                    help="List names/sizes + mapping only; download nothing.")
    ap.add_argument("--verify-only", action="store_true",
                    help="Skip downloading; just verify/count existing files.")
    ap.add_argument("--no-measure", action="store_true",
                    help="Skip the S3 measurement; HEAD-probe plan months instead (slower).")
    args = ap.parse_args()
    if args.workers > 3:
        raise SystemExit("--workers capped at 3 on this shared machine")

    fut_syms = _load_futures_symbols(args.universe)
    print(f"[spot1m] futures universe: {len(fut_syms)} symbols", flush=True)

    measure_path = args.out / "measure.json"
    available: dict[str, list[str]] = {}
    sizes: dict[tuple[str, str], int] = {}
    if not args.no_measure:
        t0 = time.time()
        all_spot = list_spot_symbols()
        print(f"[spot1m] vision spot symbols (names): {len(all_spot)} in {time.time()-t0:.0f}s", flush=True)
        # Measure sizes only for candidates of the futures universe (fast path);
        # the full kept-USDT universe is measured by --measure-all below when set.
        from trade.data.spot_minute_klines import spot_candidates

        cands: set[str] = set()
        for s in fut_syms:
            cands.update(spot_candidates(s))
        cands = {c for c in cands if classify_spot_symbol(c) == "keep"}
        sizes = list_spot_1m_sizes(sorted(cands))
        for (sym, ym), _sz in sizes.items():
            available.setdefault(sym, []).append(ym)
        for v in available.values():
            v.sort()
        total_zip = sum(sizes.values())
        print(f"[spot1m] measured mapped candidates: {len(cands)} symbols, "
              f"{len(sizes)} 1m zips, {total_zip/1e9:.2f} GB zip (2017-08..2024-12)", flush=True)
    else:
        # Fall back: probe nothing; plan every month for exact candidates and
        # let the downloader record 404s. Mapping still needs availability=None.
        available = {}

    mapping = build_mapping(fut_syms, set(available.keys()) if not args.no_measure else None)
    # Keep only mapped rows in the plan; exclusions are reported via measure.json.
    plans = plan_from_mapping(mapping, available if not args.no_measure else None)
    # Stablecoin/leveraged exclusion accounting over the full vision name list.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mapping.csv").parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(args.out / "mapping.csv", index=False)

    reason_counts = mapping["reason"].value_counts().to_dict()
    measure = {
        "futures_symbols": len(fut_syms),
        "mapping_reason_counts": {str(k): int(v) for k, v in reason_counts.items()},
        "mapped_spot_symbols": sorted(set(p.spot_symbol for p in plans)),
        "n_planned_coin_months": len(plans),
        "expected_minutes_upper_bound": int(sum(expected_minutes(p.ym) for p in plans)),
        "measured_zip_bytes": int(sum(sizes.values())) if sizes else None,
        "measured_zip_files": len(sizes) if sizes else None,
        "vision_spot_symbols_total": None,  # filled below when listed
        "note": "Measurement = S3 names/sizes only (no price bytes). 2025+ never requested.",
    }
    if not args.no_measure:
        try:
            measure["vision_spot_symbols_total"] = len(all_spot)  # type: ignore[has-type]
            from collections import Counter

            measure["vision_class_counts"] = {
                str(k): int(v)
                for k, v in Counter(classify_spot_symbol(s) for s in all_spot).items()
            }
        except Exception:
            pass
    measure_path.write_text(json.dumps(measure, indent=1), encoding="utf-8")
    print(f"[spot1m] mapping: {reason_counts}; planned coin-months={len(plans)}", flush=True)
    if args.measure_only:
        print("[spot1m] --measure-only: nothing downloaded.", flush=True)
        return 0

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
                    print(f"[spot1m] {i}/{len(queue)} {r.spot_symbol} {r.ym} {r.status} "
                          f"rows={r.n_rows} miss={r.n_missing_minutes} elapsed={time.time()-t0:.0f}s",
                          flush=True)
        print(f"[spot1m] download done in {time.time()-t0:.0f}s", flush=True)
    else:
        for p in queue:
            # Verify-only never fetches: a file that is not on disk is 'missing'.
            results.append(download_coin_month(p, args.out, fetch_missing=False))

    cov = coverage_table(results)
    cov.to_csv(args.out / "coverage.csv", index=False)
    by_status = cov.groupby("status").agg(
        n=("spot_symbol", "size"), rows=("n_rows", "sum"),
        zip_b=("zip_bytes", "sum"), pq_b=("parquet_bytes", "sum"),
    ).to_dict("index") if not cov.empty else {}
    import pandas as pd

    n_symbols = int(cov["spot_symbol"].nunique()) if not cov.empty else 0
    max_ms = int(cov["last_ms"].max()) if not cov.empty and cov["last_ms"].notna().any() else None
    if max_ms is not None:
        assert_unsealed_inclusive(max_ms)
    # Whole output directory, one pass: same files for the row total and the
    # per-round training counts (a --limit pilot no longer mixes the two).
    files = sorted(args.out.rglob("*.parquet"))
    scan = scan_open_times(files)
    summary = {
        "n_planned": len(plans), "n_attempted": len(queue),
        "coverage_scope": "attempted coin-months (n_attempted); see coverage.csv",
        "n_spot_symbols": n_symbols,
        "total_rows": int(cov["n_rows"].sum()) if not cov.empty else 0,
        "total_missing_minutes": int(cov["n_missing_minutes"].sum()) if not cov.empty else 0,
        "expected_minutes_upper_bound": int(sum(expected_minutes(p.ym) for p in queue)),
        "total_zip_bytes": int(cov["zip_bytes"].sum()) if not cov.empty else 0,
        "zip_bytes_note": "cached rows keep zip_bytes=0 (the zip is dropped after conversion); "
                          "the planned zip size is measured_zip_bytes in measure.json",
        "total_parquet_bytes": int(cov["parquet_bytes"].sum()) if not cov.empty else 0,
        "n_files_on_disk": scan["n_files"],
        "n_rows_on_disk": scan["n_rows_total"],
        "elapsed_s": round(time.time() - t0, 1),
        "by_status": {str(k): {kk: (int(vv) if kk != "rows" else int(vv)) for kk, vv in v.items()}
                      for k, v in by_status.items()},
        "max_open_time_ms": max_ms,
        "sealed_cutoff_ms": 1735689600000,
        "mapping_reason_counts": measure["mapping_reason_counts"],
    }
    print("[spot1m] summary:", json.dumps(summary, indent=1), flush=True)
    (args.out / "download_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # Exact per-round training counts over the same disk file list as
    # n_rows_on_disk above (reads only open_time_ms).
    counts = {name: scan["counts"][cut] for name, cut in PHASE18_ROUNDS}
    payload = {
        "rounds": counts,
        "round_cutoffs_ms": {name: cut for name, cut in PHASE18_ROUNDS},
        "n_files": scan["n_files"],
        "n_rows_total": scan["n_rows_total"],
        "scope": "all .parquet files under the output directory",
        "note": "rows with open_time_ms < cutoff (train ends 2021/2022/2023-12-24 inclusive).",
    }
    (args.out / "round_training_counts.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print("[spot1m] round training counts:", json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
