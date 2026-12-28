"""Publish the full Phase-18 spot 1m coverage reports into ``research/phase18/``.

The full download ran on Modal (CPU only): the 12,824 parquet files stay in the
Modal volume ``trade-phase18-data`` under ``/spot_1m`` because they do not fit
on the project server (18.2 GB).  Only the small, measured reports were copied
back to ``/home/quant/data/phase18_spot_1m_full``:

    coverage.csv               one row per (spot symbol, month), re-read from disk
    mapping.csv                futures -> spot mapping (334 futures symbols)
    measure.json               S3 names/sizes only (no price bytes)
    download_summary.json      totals of the report pass
    round_training_counts.json exact candles below each round cutoff

This script turns those reports into the versioned summary files committed
under ``research/phase18/``.  It never downloads anything and stores no price
rows: only counts, byte sizes and timestamps.  Every row is < 2025-01-01.

Usage (from the work folder):
    PYTHONPATH=src /home/quant/venv/bin/python scripts/publish_spot_1m_reports.py
    PYTHONPATH=src /home/quant/venv/bin/python scripts/publish_spot_1m_reports.py --src <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = Path("/home/quant/data/phase18_spot_1m_full")
DEFAULT_OUT = REPO_ROOT / "research" / "phase18"
SEALED_CUTOFF_MS = 1735689600000  # 2025-01-01T00:00:00Z


def _iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_gzip_csv(df: pd.DataFrame, path: Path) -> None:
    """Deterministic gzip CSV (mtime=0 and no filename in the header)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    raw = buf.getvalue().encode("utf-8")
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            gz.write(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    src, out = args.src, args.out
    out.mkdir(parents=True, exist_ok=True)

    cov = pd.read_csv(src / "coverage.csv").sort_values(
        ["spot_symbol", "month"]).reset_index(drop=True)
    mapping = pd.read_csv(src / "mapping.csv").sort_values("futures_symbol").reset_index(drop=True)
    measure = json.loads((src / "measure.json").read_text(encoding="utf-8"))
    dsum = json.loads((src / "download_summary.json").read_text(encoding="utf-8"))
    rounds = json.loads((src / "round_training_counts.json").read_text(encoding="utf-8"))

    # ---- hard checks before anything is published -------------------------
    assert int(cov["last_ms"].max()) < SEALED_CUTOFF_MS, "sealed row in coverage table"
    assert cov["month"].min() >= "2017-08" and cov["month"].max() <= "2024-12"
    assert not cov.duplicated(["spot_symbol", "month"]).any()
    assert int(cov["n_rows"].sum()) == int(dsum["total_rows"]) == int(rounds["n_rows_total"])
    assert len(cov) == int(rounds["n_files"]) == int(measure["n_planned_coin_months"])
    assert cov["spot_symbol"].nunique() == int(dsum["n_spot_symbols"])
    assert cov.groupby("spot_symbol")["futures_symbol"].nunique().max() == 1
    reasons = mapping["reason"].value_counts().to_dict()
    assert reasons == measure["mapping_reason_counts"]
    assert set(cov["spot_symbol"]) == set(mapping["spot_symbol"].dropna())

    cov = cov.copy()
    cov["year"] = cov["month"].str[:4]
    cov["expected_minutes"] = cov["n_rows"] + cov["n_missing_minutes"]
    cov["coverage_pct"] = (cov["n_rows"] / cov["expected_minutes"] * 100).round(3)

    # ---- committed tables --------------------------------------------------
    _write_gzip_csv(cov.drop(columns=["year", "expected_minutes", "coverage_pct"]),
                    out / "spot_1m_coverage.csv.gz")

    by_month = (
        cov.groupby("month", as_index=False)
        .agg(spot_symbols=("spot_symbol", "nunique"), coin_months=("spot_symbol", "size"),
             candles=("n_rows", "sum"), missing_minutes=("n_missing_minutes", "sum"),
             expected_minutes=("expected_minutes", "sum"), parquet_bytes=("parquet_bytes", "sum"))
        .sort_values("month")
    )
    by_month["coverage_pct"] = (by_month["candles"] / by_month["expected_minutes"] * 100).round(3)
    by_month.to_csv(out / "spot_1m_coverage_by_month.csv", index=False)

    by_year = (
        cov.groupby("year", as_index=False)
        .agg(spot_symbols=("spot_symbol", "nunique"), coin_months=("spot_symbol", "size"),
             candles=("n_rows", "sum"), missing_minutes=("n_missing_minutes", "sum"),
             expected_minutes=("expected_minutes", "sum"), parquet_bytes=("parquet_bytes", "sum"))
        .sort_values("year")
    )
    by_year["coverage_pct"] = (by_year["candles"] / by_year["expected_minutes"] * 100).round(3)
    by_year.to_csv(out / "spot_1m_coverage_by_year.csv", index=False)

    by_symbol = (
        cov.groupby("spot_symbol", as_index=False)
        .agg(futures_symbol=("futures_symbol", "first"), months=("month", "nunique"),
             first_month=("month", "min"), last_month=("month", "max"),
             candles=("n_rows", "sum"), missing_minutes=("n_missing_minutes", "sum"),
             expected_minutes=("expected_minutes", "sum"), parquet_bytes=("parquet_bytes", "sum"))
        .sort_values("spot_symbol")
    )
    by_symbol["coverage_pct"] = (by_symbol["candles"] / by_symbol["expected_minutes"] * 100).round(3)
    by_symbol.drop(columns=["expected_minutes"]).to_csv(out / "spot_1m_coverage_by_symbol.csv", index=False)

    mapping.to_csv(out / "spot_1m_mapping.csv", index=False)

    # ---- consolidated summary ---------------------------------------------
    stripped = mapping.loc[mapping["reason"] == "mapped_stripped_1000", ["futures_symbol", "spot_symbol"]]
    no_spot = mapping.loc[mapping["reason"] == "no_spot", "futures_symbol"].dropna().tolist()
    total_candles = int(cov["n_rows"].sum())
    expected = int(measure["expected_minutes_upper_bound"])
    summary = {
        "issue": 4,
        "source": "Modal volume trade-phase18-data:/spot_1m; reports copied to /home/quant/data/phase18_spot_1m_full",
        "period": {
            "first_month": str(cov["month"].min()), "last_month": str(cov["month"].max()),
            "n_months": int(cov["month"].nunique()),
        },
        "totals": {
            "coin_months": int(len(cov)),
            "spot_symbols": int(cov["spot_symbol"].nunique()),
            "futures_symbols": int(len(mapping)),
            "candles": total_candles,
            "expected_minutes_upper_bound": expected,
            "missing_minutes": int(cov["n_missing_minutes"].sum()),
            "coverage_pct": round(total_candles / expected * 100, 3),
            "parquet_bytes": int(cov["parquet_bytes"].sum()),
            "measured_zip_bytes": int(measure["measured_zip_bytes"]),
            "measured_zip_files": int(measure["measured_zip_files"]),
            "median_candles_per_coin_month": int(cov["n_rows"].median()),
            "coin_months_with_missing_minutes": int((cov["n_missing_minutes"] > 0).sum()),
        },
        "seal": {
            "cutoff_ms": SEALED_CUTOFF_MS,
            "cutoff_utc": _iso_utc(SEALED_CUTOFF_MS),
            "min_open_time_ms": int(cov["first_ms"].min()),
            "min_open_time_utc": _iso_utc(int(cov["first_ms"].min())),
            "max_open_time_ms": int(cov["last_ms"].max()),
            "max_open_time_utc": _iso_utc(int(cov["last_ms"].max())),
            "sealed_rows": 0,
            "files_checked": int(len(cov)),
            "status_counts": {str(k): int(v) for k, v in cov["status"].value_counts().items()},
        },
        "rounds": {
            "cutoffs_ms": rounds["round_cutoffs_ms"],
            "training_candles": rounds["rounds"],
            "rule": "rows with open_time_ms < cutoff; train ends 2021/2022/2023-12-24 inclusive (7-day gap)",
        },
        "mapping": {
            "mapped_exact": int(reasons.get("mapped_exact", 0)),
            "mapped_stripped_1000": int(reasons.get("mapped_stripped_1000", 0)),
            "no_spot": int(reasons.get("no_spot", 0)),
            "mapped_spot_symbols": int(cov["spot_symbol"].nunique()),
            "stripped_1000": {str(r.futures_symbol): str(r.spot_symbol) for r in stripped.itertuples()},
            "no_spot_symbols": sorted(no_spot),
        },
        "vision_class_counts": {str(k): int(v) for k, v in measure["vision_class_counts"].items()},
        "by_year": by_year.to_dict(orient="records"),
        "source_reports_sha256": {
            name: _sha256(src / name)
            for name in ("coverage.csv", "mapping.csv", "measure.json",
                         "download_summary.json", "round_training_counts.json")
        },
    }
    (out / "spot_1m_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[publish] wrote 6 files under {out}")
    print(f"[publish] coin-months={summary['totals']['coin_months']} "
          f"symbols={summary['totals']['spot_symbols']} candles={total_candles:,} "
          f"coverage={summary['totals']['coverage_pct']}%")
    print(f"[publish] rounds={summary['rounds']['training_candles']}")
    print(f"[publish] seal max_open_time={summary['seal']['max_open_time_utc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
