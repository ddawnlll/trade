"""Bootstrap S3 klines 1d monthly cache needed by build_monthly_universe().

The checked-out repo has no data/cache (gitignored); Phase 0 census populated it
locally. This script downloads ONLY futures-um monthly 1d zips for months
2019-09..2023-12 (reader drops sealed rows >=2023-12-18 before use, existing
design in _read_kline_zip_unsealed) for Phase30-census candidate symbols.
404s are skipped; existing files are kept (resumable).
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "s3" / "data" / "futures" / "um" / "monthly" / "klines"
BASE = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1d/{s}-1d-{ym}.zip"
MONTHS = [f"{y}-{m:02d}" for y in range(2019, 2024) for m in range(1, 13)]
MONTHS = [m for m in MONTHS if "2019-09" <= m <= "2023-12"]
PROBES = ["2021-06", "2022-06", "2023-06"]


def candidates() -> list[str]:
    d = json.loads((ROOT / "research/phase0/s3_manifest.json").read_text())
    out: set[str] = set()
    for bucket in ("PERP_TRADING", "PERP_SETTLING", "ABSENT_FROM_EXCHANGEINFO"):
        for s in d["symbol_buckets"].get(bucket, []):
            if s.endswith("USDT") and "_" not in s and "SETTLED" not in s:
                out.add(s)
    return sorted(out)


def fetch(sym: str, ym: str) -> tuple[str, str, str]:
    dest = CACHE / sym / "1d" / f"{sym}-1d-{ym}.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return sym, ym, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = BASE.format(s=sym, ym=ym)
    # NOTE: urllib fails through this environment's proxy (Tunnel 502); curl works.
    tmp = dest.with_suffix(".tmp")
    try:
        r = subprocess.run(["curl", "-fsSL", "--max-time", "30", "-o", str(tmp), url],
                           capture_output=True, timeout=40)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return sym, ym, "ok"
        tmp.unlink(missing_ok=True)
        return sym, ym, "miss"
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return sym, ym, f"err:{type(e).__name__}"


def main() -> None:
    syms = candidates()
    print(f"candidates={len(syms)} months={len(MONTHS)}")
    # probe pass: keep symbols with at least one existing monthly around 2021-2023
    alive: set[str] = set()
    with ThreadPoolExecutor(max_workers=32) as pool:
        futs = [pool.submit(fetch, s, ym) for s in syms for ym in PROBES]
        for f in as_completed(futs):
            s, ym, st = f.result()
            if st in ("ok", "cached"):
                alive.add(s)
    print(f"alive_after_probe={len(alive)}")
    jobs = [(s, ym) for s in sorted(alive) for ym in MONTHS]
    counts: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        futs = [pool.submit(fetch, s, ym) for s, ym in jobs]
        for f in as_completed(futs):
            _, _, st = f.result()
            key = st if st in ("ok", "cached") else "miss"
            counts[key] = counts.get(key, 0) + 1
            done += 1
            if done % 2000 == 0:
                print(f"...{done}/{len(jobs)} {counts}", flush=True)
    print(f"DONE jobs={len(jobs)} counts={counts} alive={len(alive)}")


if __name__ == "__main__":
    main()
