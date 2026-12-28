"""Re-measure storage for BTCUSDT 2024-12 and 1000PEPEUSDT 2023-08 (issue #3).

Downloads the three monthly zips from Binance Vision (months 2024-12, 2023-08
and 2022-06, all < 2025-01-01 and all in the v3 universe: 1000PEPEUSDT enters
the universe in 2023-08), verifies each against its ``.CHECKSUM``, then measures:

* zip bytes,
* lossless parquet (float64, zstd-3 defaults) - the shipped choice,
* all-float32 parquet (LOSSY: shown only to prove what was *rejected*),
* BYTE_STREAM_SPLIT parquet (lossless, float64).

Writes ``compression_summary.json`` next to this script's output dir and prints
a table.  Nothing is stored under the repo; zips are kept only in the output
scratch dir (a few MB) so the measurement can be repeated offline.

Usage:
    PYTHONPATH=src /home/quant/venv/bin/python scripts/measure_compression_1m.py [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from trade.data.minute_klines import (  # noqa: E402
    HOURLY_COLUMNS,
    archive_url,
    fetch_bytes,
    month_bounds_ms,
    parse_kline_zip,
    verify_checksum,
)

CASES = [("BTCUSDT", "2024-12"), ("1000PEPEUSDT", "2023-08"), ("BNXUSDT", "2022-06")]


def parquet_bytes(df: pd.DataFrame, **kwargs) -> int:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, **kwargs)
    return buf.tell()


def count_decimal_mismatch(df: pd.DataFrame) -> dict:
    """How many float64 values are not exactly representable in float32, per col."""
    out = {}
    for c in HOURLY_COLUMNS:
        if c == "trades":
            continue
        a = df[c].to_numpy(dtype="float64")
        b = a.astype("float32").astype("float64")
        out[c] = int((a != b).sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/quant/data/phase18_1m"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for sym, ym in CASES:
        url = archive_url(sym, ym)
        body, code = fetch_bytes(url)
        if body is None:
            raise SystemExit(f"download failed {sym} {ym} HTTP {code}")
        chk, chk_code = fetch_bytes(url + ".CHECKSUM")
        if chk is None or not verify_checksum(body, chk):
            raise SystemExit(f"checksum failed {sym} {ym} (HTTP {chk_code})")
        sha = hashlib.sha256(body).hexdigest()
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            member = zf.namelist()[0]
            csv_bytes = len(zf.read(member))
        df = parse_kline_zip(body)
        start, end = month_bounds_ms(ym)
        df = df[(df["open_time_ms"] >= start) & (df["open_time_ms"] < end)]
        assert int(df["open_time_ms"].max()) < 1735689600000
        # keep the zip + csv sizes as evidence; do not keep the zip on disk long-term
        zip_path = args.out / f"_compression_{sym}-{ym}.zip"
        zip_path.write_bytes(body)
        f32 = df.copy()
        for c in HOURLY_COLUMNS:
            if c != "trades":
                f32[c] = f32[c].astype("float32")
        lossless = parquet_bytes(df, compression="zstd", compression_level=3)
        lossy32 = parquet_bytes(f32, compression="zstd", compression_level=3)
        bss = parquet_bytes(df, compression="zstd", compression_level=3,
                            use_byte_stream_split=True)
        stored = args.out / sym / f"{sym}-1m-{ym}.parquet"
        stored_bytes = stored.stat().st_size if stored.exists() else None
        rec = {
            "symbol": sym, "month": ym, "url": url,
            "sha256_verified": sha,
            "zip_bytes": len(body), "csv_bytes_in_zip": csv_bytes,
            "n_rows": int(len(df)),
            "lossless_float64_zstd3_bytes": lossless,
            "lossy_all_float32_zstd3_bytes": lossy32,
            "lossless_byte_stream_split_bytes": bss,
            "stored_parquet_bytes": stored_bytes,
            "stored_equals_remeasured_lossless": bool(stored_bytes == lossless),
            "bytes_per_row_lossless": lossless / len(df),
            "float32_inexact_values_per_column": count_decimal_mismatch(df),
            "zip_path": str(zip_path),
        }
        results.append(rec)
        print(json.dumps(rec, indent=1), flush=True)
    out_path = args.out / "compression_summary.json"
    out_path.write_text(json.dumps({"cases": results}, indent=1), encoding="utf-8")
    print(f"[compression] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
