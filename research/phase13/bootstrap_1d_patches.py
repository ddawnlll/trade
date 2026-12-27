"""Curl-download daily 1d gap patches (2022-02-26..28, 2022-04-01..02) for cached symbols.

build_monthly_universe's RT-P2-01 assert needs complete Feb-2022 recency for core coins;
the monthly zips miss those days upstream and urllib patch downloads fail via proxy.
Dest: data/cache/1d_daily_patch/{SYM}/{SYM}-1d-{date}.zip (builder's CACHE_1D_DAILY_PATCH).
"""

from __future__ import annotations

import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S3 = ROOT / "data/cache/s3/data/futures/um/monthly/klines"
DEST_DIR = ROOT / "data/cache/1d_daily_patch"
DATES = ["2022-02-26", "2022-02-27", "2022-02-28", "2022-04-01", "2022-04-02"]
URL = "https://data.binance.vision/data/futures/um/daily/klines/{s}/1d/{s}-1d-{d}.zip"


def fetch(sym: str, d: str) -> str:
    dest = DEST_DIR / sym / f"{sym}-1d-{d}.zip"
    if dest.exists() and dest.stat().st_size > 0 and zipfile.is_zipfile(dest):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    r = subprocess.run(["curl", "-fsSL", "--max-time", "30", "-o", str(tmp), URL.format(s=sym, d=d)],
                       capture_output=True, timeout=40)
    if r.returncode == 0 and tmp.exists() and zipfile.is_zipfile(tmp):
        tmp.replace(dest)
        return "ok"
    tmp.unlink(missing_ok=True)
    return "miss"


def main() -> None:
    syms = sorted(p.name for p in S3.iterdir() if p.is_dir() and (p / "1d").exists())
    print(f"symbols={len(syms)} dates={DATES}", flush=True)
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(fetch, s, d) for s in syms for d in DATES]
        for f in as_completed(futs):
            st = f.result()
            counts[st] = counts.get(st, 0) + 1
    print(f"DONE counts={counts}", flush=True)


if __name__ == "__main__":
    main()
