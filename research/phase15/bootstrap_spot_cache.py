"""Curl-download spot 1h monthly klines for Phase 15 Step 6 (top30_pit member pairs).

Dest: data/cache/spot1h/{SYM}/{SYM}-1h-{YM}.zip
URL: https://data.binance.vision/data/spot/monthly/klines/{SYM}/1h/{SYM}-1h-{YM}.zip
Unsealed months only (member pairs end 2023-12; reader drops >=2023-12-18 rows).
Resumable: valid zip = skip. 404s logged as miss (coverage table in results).
"""

from __future__ import annotations

import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://data.binance.vision/data/spot/monthly/klines"


def fetch(dest: Path, url: str) -> str:
    if dest.exists() and dest.stat().st_size > 0 and zipfile.is_zipfile(dest):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    r = subprocess.run(["curl", "-fsSL", "--max-time", "120", "-o", str(tmp), url],
                       capture_output=True, timeout=140)
    if r.returncode == 0 and tmp.exists() and zipfile.is_zipfile(tmp):
        tmp.replace(dest)
        return "ok"
    tmp.unlink(missing_ok=True)
    return "miss"


def main() -> None:
    uni = pd.read_parquet(ROOT / "data/unsealed_panel/monthly_universe.parquet")
    pairs = sorted(set(zip(
        uni.loc[uni["in_top30_pit"], "symbol"].tolist(),
        uni.loc[uni["in_top30_pit"], "month"].tolist(),
    )))
    jobs = [(ROOT / f"data/cache/spot1h/{s}/{s}-1h-{ym}.zip", f"{BASE}/{s}/1h/{s}-1h-{ym}.zip")
            for s, ym in pairs]
    print(f"pairs={len(pairs)} jobs={len(jobs)}", flush=True)
    counts: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(fetch, d, u) for d, u in jobs]
        for f in as_completed(futs):
            st = f.result()
            counts[st] = counts.get(st, 0) + 1
            done += 1
            if done % 100 == 0:
                print(f"...{done}/{len(jobs)} {counts}", flush=True)
    print(f"DONE jobs={len(jobs)} counts={counts}", flush=True)


if __name__ == "__main__":
    main()
