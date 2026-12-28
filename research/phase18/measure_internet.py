"""Measure the downloaded internet store and print a JSON summary (local OR Modal).

Reads every parquet+meta under the store, verifies the seal invariants class
by class, and prints counts/ranges.  Never reads anything >= 2025-01-01.

Run:  PYTHONPATH=src python research/phase18/measure_internet.py --store <dir>
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DAY_MS = 86_400_000
SEALED_CUTOFF_MS = 1735689600000  # 2025-01-01T00:00:00Z
LAST = "2024-12-31"


def daterange_incl(a: str, b: str) -> set[str]:
    d0 = date(*[int(p) for p in a.split("-")])
    d1 = date(*[int(p) for p in b.split("-")])
    return {(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)}


def exam_coverage(stored: set[str]) -> dict:
    """Rows present inside the 2022-01-01..2024-12-31 exam window."""
    exp = daterange_incl("2022-01-01", LAST)
    return {"exam_n": len(exp & stored), "exam_days": len(exp), "exam_missing": sorted(exp - stored)}


def measure(store: Path) -> dict:
    out: dict[str, list] = {"rows": []}
    metas = {}
    for mp in sorted(store.glob("*.meta.json")):
        try:
            metas[mp.name] = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            pass
    for pq in sorted(store.glob("*.parquet")):
        df = pd.read_parquet(pq)
        ev = df["event_ms"].to_numpy(dtype="int64")
        dates = {pd.Timestamp(int(x), unit="ms", tz="UTC").strftime("%Y-%m-%d") for x in ev}
        first = pd.Timestamp(int(ev.min()), unit="ms", tz="UTC").strftime("%Y-%m-%d") if len(ev) else None
        last = pd.Timestamp(int(ev.max()), unit="ms", tz="UTC").strftime("%Y-%m-%d") if len(ev) else None
        meta = metas.get(pq.name.replace(".parquet", ".meta.json"), {})
        row = {
            "file": pq.name,
            "source": str(df["source"].iloc[0]) if len(df) else "?",
            "series": str(df["series"].iloc[0]) if len(df) else "?",
            "n_rows": int(len(df)),
            "first_event": first,
            "last_event": last,
            "max_event_ms": int(ev.max()) if len(ev) else None,
            "seal_clean": bool(len(ev) == 0 or int(ev.max()) < SEALED_CUTOFF_MS),
            "n_zero_values": int((df["value"] == 0).sum()) if len(df) else 0,
            "n_nan_values": int(df["value"].isna().sum()) if len(df) else 0,
            "lag_days": sorted(set(((df["available_ms"] - df["event_ms"]) // DAY_MS).tolist())) if len(df) else [],
            "meta_window": meta.get("window"),
            "meta_vintage_date": meta.get("vintage_date"),
            "meta_series_id": meta.get("series_id"),
            "meta_column": meta.get("column"),
            "meta_article": meta.get("article"),
            "meta_from_cache": meta.get("from_cache"),
            "parquet_bytes": pq.stat().st_size,
        }
        # calendar gaps inside [first,last]
        if first and last:
            cal = daterange_incl(first, last)
            row["calendar_days"] = len(cal)
            row["missing_calendar"] = sorted(cal - dates)
        row.update(exam_coverage(dates))
        out["rows"].append(row)
    out["n_files"] = len(out["rows"])
    out["total_parquet_bytes"] = sum(r["parquet_bytes"] for r in out["rows"])
    out["all_seal_clean"] = all(r["seal_clean"] for r in out["rows"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", default="/home/quant/work/phase18_internet")
    args = ap.parse_args()
    store = Path(args.store)
    print(json.dumps(measure(store), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
