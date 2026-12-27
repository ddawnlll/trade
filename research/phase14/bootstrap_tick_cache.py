"""Curl-download Phase 14 tick sample: aggTrades + bookTicker monthly archives.

Months (locked in phase14 prereg): 2021-05, 2021-11, 2023-03, 2023-10.
Symbols: top30_pit members of each month from the rebuilt monthly_universe.parquet.
Dest: data/cache/tick/{aggTrades,bookTicker}/{SYM}/{SYM}-{stream}-{YM}.zip
Seal: all sample months << 2023-12-18. Resumable (valid zip = skip).
"""

from __future__ import annotations

import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MONTHS = ["2021-05", "2021-11", "2023-03", "2023-10"]
BASE = "https://data.binance.vision/data/futures/um/monthly"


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
    jobs: list[tuple[Path, str]] = []
    for ym in MONTHS:
        syms = sorted(uni.loc[(uni["month"] == ym) & (uni["in_top30_pit"]), "symbol"].tolist())
        print(f"{ym}: top30 n={len(syms)}", flush=True)
        for s in syms:
            jobs.append((ROOT / f"data/cache/tick/aggTrades/{s}/{s}-aggTrades-{ym}.zip",
                         f"{BASE}/aggTrades/{s}/{s}-aggTrades-{ym}.zip"))
            jobs.append((ROOT / f"data/cache/tick/bookTicker/{s}/{s}-bookTicker-{ym}.zip",
                         f"{BASE}/bookTicker/{s}/{s}-bookTicker-{ym}.zip"))
    print(f"jobs={len(jobs)}", flush=True)
    counts: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(fetch, d, u) for d, u in jobs]
        for f in as_completed(futs):
            st = f.result()
            counts[st] = counts.get(st, 0) + 1
            done += 1
            if done % 50 == 0:
                print(f"...{done}/{len(jobs)} {counts}", flush=True)
    print(f"DONE jobs={len(jobs)} counts={counts}", flush=True)


if __name__ == "__main__":
    main()
