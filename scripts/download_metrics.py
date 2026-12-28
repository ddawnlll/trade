"""Scan the Binance Vision ``daily/metrics`` archive and download 5-minute OI data (issue #5).

Usage (from the work folder):
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --scan-only
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --pilot --workers 12
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --all --workers 16
    PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --symbols ETHUSDT --months 2021-11,2021-12

Safety
  * Only 2020-01-01 .. 2024-12-31 is ever requested; 2025-01-01 and later are
    refused by ``trade.data.open_interest`` before a URL or path exists.
  * ``--scan-only`` reads S3 object *names + sizes only* (no market bytes).
  * Every zip is SHA-256 checked against its Binance ``.CHECKSUM`` before parsing.
  * Missing archive days (404) and bad files are recorded in the coverage table,
    never filled and never turned into zero rows.
  * Output lives OUTSIDE the repo by default: ``/home/quant/data/phase18_metrics``.
    Raw zips are never stored (parsed in memory); only lossless float64 parquet.
  * ``--all`` refuses to start if the projected parquet would push
    ``/home/quant/data`` over the 15 GB budget, unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from trade.data.open_interest import (  # noqa: E402
    VALUE_COLUMNS,
    MonthResult,
    assert_ym_allowed,
    coverage_by_month,
    coverage_by_symbol,
    coverage_by_symbol_month,
    download_month,
    measured_coverage_table,
    month_dates,
    scan_archive,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSE = REPO_ROOT / "data" / "panel_v3" / "monthly_universe.parquet"
DEFAULT_OUT = Path("/home/quant/data/phase18_metrics")
DEFAULT_TABLES = REPO_ROOT / "research" / "phase18"
DATA_BUDGET_BYTES = 15 * 10**9
SCAN_YEARS: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024)

# Small, purposeful pilot: the archive onset boundary, both testable years
# (2023 and 2024) for liquid coins, and measured edge cases (gaps, delistings,
# empty fields, one-row stub days).  ~60 coin-months, tens of MB.
PILOT_PLAN: tuple[tuple[str, str], ...] = (
    # -- archive boundary: before onset (404) / first month / next month ------
    ("BTCUSDT", "2020-08"),      # before archive -> all missing
    ("BTCUSDT", "2020-09"),      # first BTC archive month (2020-09-01)
    ("BTCUSDT", "2020-10"),
    ("ETHUSDT", "2021-11"),      # before archive -> all missing
    ("ETHUSDT", "2021-12"),      # first month for most coins (2021-12-01)
    ("ETHUSDT", "2022-01"),
    ("SOLUSDT", "2021-11"),
    ("SOLUSDT", "2021-12"),
    ("1000SHIBUSDT", "2021-11"),
    ("1000SHIBUSDT", "2021-12"),
    # -- testable years 2023 and 2024: 8 liquid coins x 4 months --------------
    ("BTCUSDT", "2023-01"), ("BTCUSDT", "2023-08"), ("BTCUSDT", "2024-01"), ("BTCUSDT", "2024-08"),
    ("ETHUSDT", "2023-01"), ("ETHUSDT", "2023-08"), ("ETHUSDT", "2024-01"), ("ETHUSDT", "2024-08"),
    ("SOLUSDT", "2023-01"), ("SOLUSDT", "2023-08"), ("SOLUSDT", "2024-01"), ("SOLUSDT", "2024-08"),
    ("BNBUSDT", "2023-01"), ("BNBUSDT", "2023-08"), ("BNBUSDT", "2024-01"), ("BNBUSDT", "2024-08"),
    ("XRPUSDT", "2023-01"), ("XRPUSDT", "2023-08"), ("XRPUSDT", "2024-01"), ("XRPUSDT", "2024-08"),
    ("DOGEUSDT", "2023-01"), ("DOGEUSDT", "2023-08"), ("DOGEUSDT", "2024-01"), ("DOGEUSDT", "2024-08"),
    ("ADAUSDT", "2023-01"), ("ADAUSDT", "2023-08"), ("ADAUSDT", "2024-01"), ("ADAUSDT", "2024-08"),
    ("AVAXUSDT", "2023-01"), ("AVAXUSDT", "2023-08"), ("AVAXUSDT", "2024-01"), ("AVAXUSDT", "2024-08"),
    # -- measured edge cases ---------------------------------------------------
    ("ICPUSDT", "2021-12"),        # archive starts 2021-12-23 (1 day)
    ("ICPUSDT", "2022-01"),        # 6-month archive hole starts here (no files)
    ("EDUUSDT", "2023-12"),        # exactly one missing day inside the month (12-17)
    ("AGIXUSDT", "2024-06"),       # stops 2024-06-26 (delisting)
    ("MATICUSDT", "2024-09"),      # stops mid-month (migration)
    ("RNDRUSDT", "2024-07"),       # hole around the RENDER migration
    ("BNXUSDT", "2023-02"),        # hole inside the month
    ("HNTUSDT", "2023-03"),        # hole inside the month
    ("TOMOUSDT", "2023-11"),       # hole inside the month
    ("WAVESUSDT", "2024-06"),      # stops 2024-06-25
    ("SFPUSDT", "2023-11"),        # 6 rows with an empty CSV field
    ("LUNA2USDT", "2024-08"),      # row with empty field + 0E-8
    ("AUDIOUSDT", "2024-06"),      # one-row stub day with empty fields
    ("ZRXUSDT", "2022-03"),        # whole day with empty top-trader ratio fields
    ("SRMUSDT", "2022-04"),        # whole day with empty top-trader ratio fields
    ("1000BONKUSDT", "2023-11"),   # archive starts 2023-11-22, before universe entry
)

# Small human-readable preview committed next to the full coin x month table
# (``research/phase18/oi_coverage.csv.gz``, 8,873 rows, gzip).  These 16 rows
# show the BTC archive onset (2020-09), the pre-2021-12 'missing' window, the
# 2021-12 archive onset for most coins, the ICPUSDT hole, LENDUSDT (no archive
# at all) and the two testable years (2023, 2024).
PREVIEW_ROWS: tuple[tuple[str, str], ...] = (
    ("BTCUSDT", "2020-07"),
    ("BTCUSDT", "2020-08"),
    ("BTCUSDT", "2020-09"),
    ("BTCUSDT", "2020-10"),
    ("ETHUSDT", "2021-11"),
    ("ETHUSDT", "2021-12"),
    ("ETHUSDT", "2022-01"),
    ("ICPUSDT", "2021-12"),
    ("ICPUSDT", "2022-01"),
    ("ICPUSDT", "2022-06"),
    ("AGIXUSDT", "2024-06"),
    ("SFPUSDT", "2023-11"),
    ("EDUUSDT", "2023-12"),
    ("BTCUSDT", "2023-01"),
    ("BTCUSDT", "2024-12"),
    ("LENDUSDT", "2020-10"),
)


def coverage_preview(sym_month: pd.DataFrame) -> pd.DataFrame:
    """Rows listed in ``PREVIEW_ROWS``, looked up in the full coin x month table."""
    indexed = sym_month.set_index(["symbol", "month"])
    missing = [key for key in PREVIEW_ROWS if key not in indexed.index]
    if missing:
        raise AssertionError(f"coverage preview rows absent from the full table: {missing}")
    keys = pd.MultiIndex.from_tuples(PREVIEW_ROWS, names=["symbol", "month"])
    return indexed.loc[keys].reset_index()


def _load_universe(path: Path) -> pd.DataFrame:
    u = pd.read_parquet(path, columns=["symbol", "month"])
    u["symbol"] = u["symbol"].astype(str)
    u["month"] = u["month"].astype(str)
    return u.drop_duplicates().reset_index(drop=True)


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _write_csv_gz(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` as a deterministic gzip CSV (mtime=0, no stored filename)."""
    body = df.to_csv(index=False).encode("utf-8")
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
            gz.write(body)


def _write_coverage(scan: pd.DataFrame, universe: pd.DataFrame, out: Path, tables: Path) -> pd.DataFrame:
    sym_month = coverage_by_symbol_month(scan, universe)
    by_month = coverage_by_month(sym_month)
    by_symbol = coverage_by_symbol(sym_month)
    tables.mkdir(parents=True, exist_ok=True)
    _write_csv_gz(sym_month, tables / "oi_coverage.csv.gz")
    coverage_preview(sym_month).to_csv(tables / "oi_coverage_preview.csv", index=False)
    by_month.to_csv(tables / "oi_coverage_by_month.csv", index=False)
    by_symbol.to_csv(tables / "oi_coverage_by_symbol.csv", index=False)
    sym_month.to_parquet(out / "oi_coverage.parquet", index=False)
    print(
        f"[scan] coverage: {len(sym_month)} symbol-months "
        f"(complete={int((sym_month['status'] == 'complete').sum())}, "
        f"partial={int((sym_month['status'] == 'partial').sum())}, "
        f"missing={int((sym_month['status'] == 'missing').sum())}); tables -> {tables}",
        flush=True,
    )
    return sym_month


def run_scan(args, universe: pd.DataFrame) -> pd.DataFrame:
    syms = sorted(universe["symbol"].unique().tolist())
    t0 = time.time()
    print(f"[scan] {len(syms)} symbols x years {SCAN_YEARS} (S3 listing only, names+sizes)", flush=True)
    scan = scan_archive(syms, years=SCAN_YEARS, max_workers=args.workers)
    print(f"[scan] {len(scan)} daily files, {scan['zip_bytes'].sum() / 1e9:.3f} GB zip in {time.time()-t0:.1f}s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scan.to_parquet(out / "archive_scan.parquet", index=False)
    _write_coverage(scan, universe, out, Path(args.tables_out))
    return scan


def _plan_all(scan: pd.DataFrame, universe: pd.DataFrame, first_month: str, last_month: str) -> list[tuple[str, str]]:
    fm = assert_ym_allowed(first_month)
    lm = assert_ym_allowed(last_month)
    if fm > lm:
        raise ValueError(f"--first-month {fm} > --last-month {lm}")
    cov = coverage_by_symbol_month(scan, universe)
    sel = cov[
        (cov["in_universe"])
        & (cov["month"] >= fm)
        & (cov["month"] <= lm)
        & (cov["days_with_file"] > 0)
    ]
    return [(str(r.symbol), str(r.month)) for r in sel.itertuples(index=False)]


def _run_download(args, plan: list[tuple[str, str]]) -> list[MonthResult]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = sorted(set(plan))
    print(f"[dl] {len(plan)} coin-months -> {out} (workers={args.workers}, overwrite={args.overwrite})", flush=True)
    results: list[MonthResult] = []
    t0 = time.time()

    def _one(sym: str, ym: str) -> MonthResult:
        return download_month(sym, ym, out, overwrite=args.overwrite)

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {ex.submit(_one, s, m): (s, m) for s, m in plan}
        for i, fut in enumerate(as_completed(futs), start=1):
            s, m = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001 - one failed month must not hide the rest
                print(f"[dl] ERROR {s} {m}: {type(exc).__name__}: {exc}", flush=True)
                res = MonthResult(symbol=s, ym=m, status="error", days_in_month=len(month_dates(m)))
            results.append(res)
            if i % 10 == 0 or i == len(plan):
                print(
                    f"[dl] {i}/{len(plan)} ({time.time()-t0:.0f}s) last={res.symbol} {res.ym} "
                    f"{res.status} rows={res.n_rows}",
                    flush=True,
                )
    results.sort(key=lambda r: (r.symbol, r.ym))
    return results


def _write_measured(args, results: list[MonthResult]) -> None:
    out = Path(args.out)
    tables = Path(args.tables_out)
    tables.mkdir(parents=True, exist_ok=True)
    measured = measured_coverage_table(results)
    measured.to_csv(tables / "oi_measured.csv", index=False)
    measured.to_parquet(out / "oi_measured.parquet", index=False)

    gaps = [
        {"symbol": r.symbol, "month": r.ym, "date": d, "status": st}
        for r in results
        for d, st in sorted(r.day_status.items())
        if st != "ok"
    ]
    pd.DataFrame(gaps, columns=["symbol", "month", "date", "status"]).to_csv(
        tables / "oi_measured_gaps.csv", index=False
    )

    summary = {
        "n_coin_months": len(results),
        "status_counts": {},
        "days_in_month_total": int(sum(r.days_in_month for r in results)),
        "days_ok_total": int(sum(r.days_ok for r in results)),
        "days_http_404_total": int(sum(r.days_http_404 for r in results)),
        "days_error_total": int(sum(r.days_error for r in results)),
        "n_rows_total": int(sum(r.n_rows for r in results)),
        "expected_rows_total": int(sum(r.expected_rows for r in results)),
        "n_missing_rows_total": int(sum(r.n_missing_rows for r in results)),
        "n_zero_values_total": int(sum(r.n_zero_values for r in results)),
        "n_duplicate_rows_removed_total": int(sum(r.n_duplicate_rows_removed for r in results)),
        "n_sealed_rows_dropped_total": int(sum(r.n_sealed_rows_dropped for r in results)),
        "parquet_bytes_total": int(sum(r.parquet_bytes for r in results)),
        "max_create_time_ms": max((r.last_ms for r in results if r.last_ms is not None), default=None),
        "sealed_cutoff_ms": 1735689600000,
        "nan_total_by_column": {c: int(sum(r.n_field_missing.get(c, 0) for r in results)) for c in VALUE_COLUMNS},
    }
    for r in results:
        summary["status_counts"][r.status] = summary["status_counts"].get(r.status, 0) + 1
    if summary["max_create_time_ms"] is not None:
        if int(summary["max_create_time_ms"]) >= summary["sealed_cutoff_ms"]:
            raise AssertionError("sealed data measured in download summary")
        summary["max_create_time_utc"] = pd.to_datetime(
            summary["max_create_time_ms"], unit="ms", utc=True
        ).isoformat()
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (tables / "oi_measured_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[dl] measured: rows={summary['n_rows_total']} missing_rows={summary['n_missing_rows_total']} "
        f"zeros={summary['n_zero_values_total']} nan={summary['nan_total_by_column']} "
        f"statuses={summary['status_counts']}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="parquet/data output dir (outside repo)")
    ap.add_argument("--tables-out", default=str(DEFAULT_TABLES), help="dir for committed coverage tables")
    ap.add_argument("--universe", default=str(DEFAULT_UNIVERSE), help="v3 monthly universe parquet")
    ap.add_argument("--workers", type=int, default=3, help="concurrent coin-month workers (default 3)")
    ap.add_argument("--overwrite", action="store_true", help="re-download months even if parquet exists")
    ap.add_argument("--scan-only", action="store_true", help="scan S3 listing and write coverage tables only")
    ap.add_argument("--no-scan", action="store_true", help="reuse existing <out>/archive_scan.parquet")
    ap.add_argument("--pilot", action="store_true", help="download the built-in pilot plan")
    ap.add_argument("--all", dest="all_months", action="store_true", help="download every archived universe coin-month")
    ap.add_argument("--first-month", default="2021-12", help="with --all: first YYYY-MM (default 2021-12)")
    ap.add_argument("--last-month", default="2024-12", help="with --all: last YYYY-MM (default 2024-12)")
    ap.add_argument("--symbols", default="", help="comma separated symbols (with --months)")
    ap.add_argument("--months", default="", help="comma separated YYYY-MM list (with --symbols)")
    ap.add_argument("--force", action="store_true", help="allow --all even if projected size exceeds the 15 GB budget")
    args = ap.parse_args(argv)

    universe = _load_universe(Path(args.universe))
    out = Path(args.out)
    tables = Path(args.tables_out)
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    # ---- coverage scan (S3 names + sizes only) -----------------------------
    scan_path = out / "archive_scan.parquet"
    if args.no_scan:
        if not scan_path.exists():
            ap.error(f"--no-scan but {scan_path} does not exist")
        scan = pd.read_parquet(scan_path)
        _write_coverage(scan, universe, out, tables)
    else:
        scan = run_scan(args, universe)

    if args.scan_only:
        return 0

    # ---- plan --------------------------------------------------------------
    plan: list[tuple[str, str]] = []
    if args.pilot:
        plan.extend((s, assert_ym_allowed(m)) for s, m in PILOT_PLAN)
    if args.all_months:
        full = _plan_all(scan, universe, args.first_month, args.last_month)
        cov = coverage_by_symbol_month(scan, universe)
        sel = cov[(cov["in_universe"]) & (cov["month"] >= args.first_month) & (cov["month"] <= args.last_month)]
        zip_bytes = int(sel["zip_bytes"].sum())
        est_pq = int(zip_bytes * 1.35)
        used = _dir_bytes(Path("/home/quant/data"))
        free = shutil.disk_usage("/home/quant/data").free
        print(
            f"[all] plan={len(full)} coin-months, zip={zip_bytes/1e9:.3f} GB, "
            f"estimated parquet={est_pq/1e9:.3f} GB; /home/quant/data used={used/1e9:.2f} GB "
            f"(budget 15 GB), free disk={free/1e9:.2f} GB",
            flush=True,
        )
        if used + est_pq > DATA_BUDGET_BYTES and not args.force:
            print(
                "[all] REFUSED: projected /home/quant/data usage would exceed the 15 GB budget. "
                "Run on a machine with disk headroom (owner) or pass --force to override.",
                flush=True,
            )
            return 2
        if est_pq > free and not args.force:
            print("[all] REFUSED: not enough free disk for the projected parquet. Pass --force to override.", flush=True)
            return 2
        plan.extend(full)
    if args.months or args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        months = [assert_ym_allowed(m.strip()) for m in args.months.split(",") if m.strip()]
        if not syms or not months:
            ap.error("--symbols and --months must both be given together")
        plan.extend((s, m) for s in syms for m in months)

    plan = sorted(set(plan))
    if not plan:
        ap.error("nothing to download: pass --pilot, --all, or --symbols/--months (or --scan-only)")

    results = _run_download(args, plan)
    _write_measured(args, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
