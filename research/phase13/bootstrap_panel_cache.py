"""Pre-populate panel-build caches via curl (urllib fails through this proxy).

Computes the exact member/warmup (symbol, month) pairs by calling
build_unsealed_dataset.build_monthly_universe() (uses the 1d cache bootstrapped
by bootstrap_1d_cache.py), then curl-downloads every monthly stream the panel
builder would otherwise fetch with urllib, into the exact dest paths the
builder checks first (_s3_existing_path / _stream_dest_path / daily patches).
Seal: months <= 2023-12 only; Dec-2023 files are handled by the builder's
existing drop-sealed-rows reader.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2 import build_unsealed_dataset as B  # noqa: E402

S3 = B.S3_CACHE_ROOT
C1H = B.CACHE_1H_UNSEALED
C5M = B.CACHE_5M_UNSEALED
C1M = B.CACHE_1M_SPOT
DAILY1H = B.DAILY_PATCH_CACHE_ROOT
DAILY5M = B.CACHE_5M_DAILY_PATCH
BASE = "https://data.binance.vision/data/futures/um/monthly"
DAILY = "https://data.binance.vision/data/futures/um/daily"


def dest_for(stream: str, sym: str, ym: str) -> Path:
    if stream == "klines_1h":
        return S3 / "klines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "fundingRate":
        return S3 / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip"
    if stream == "markPriceKlines_1h":
        return C1H / "markPriceKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "premiumIndexKlines_1h":
        return C1H / "premiumIndexKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "klines_5m":
        return C5M / sym / "5m" / f"{sym}-5m-{ym}.zip"
    if stream == "klines_1m":
        return C1M / sym / "1m" / f"{sym}-1m-{ym}.zip"
    raise ValueError(stream)


def url_for(stream: str, sym: str, ym: str) -> str:
    if stream == "fundingRate":
        return f"{BASE}/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
    folder = {"klines_1h": "klines", "markPriceKlines_1h": "markPriceKlines",
              "premiumIndexKlines_1h": "premiumIndexKlines", "klines_5m": "klines",
              "klines_1m": "klines"}[stream]
    step = {"klines_1h": "1h", "markPriceKlines_1h": "1h", "premiumIndexKlines_1h": "1h",
            "klines_5m": "5m", "klines_1m": "1m"}[stream]
    return f"{BASE}/{folder}/{sym}/{step}/{sym}-{step}-{ym}.zip"


def fetch(dest: Path, url: str) -> str:
    if dest.exists() and dest.stat().st_size > 0 and zipfile.is_zipfile(dest):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    r = subprocess.run(["curl", "-fsSL", "--max-time", "60", "-o", str(tmp), url],
                       capture_output=True, timeout=70)
    if r.returncode == 0 and tmp.exists() and zipfile.is_zipfile(tmp):
        tmp.replace(dest)
        return "ok"
    tmp.unlink(missing_ok=True)
    return "miss"


def main() -> None:
    uni_df, uni_meta = B.build_monthly_universe()
    print(f"[universe] top30_unique={uni_meta['n_unique_top30_symbols']} pairs={uni_meta['n_top30_pairs']}", flush=True)
    mem_df = uni_df.loc[uni_df["in_top30_pit"] | uni_df["in_alt5_pit"] | uni_df["in_alt5_pit_nosurv"]]
    member_pairs = set(zip(mem_df["symbol"], mem_df["month"]))
    warmup_pairs = set(member_pairs)
    for sym, ym in member_pairs:
        pym = B._prev_ym(ym)
        if pym >= B.FIRST_WARMUP_YM:
            warmup_pairs.add((sym, pym))
    for ym in [B.FIRST_WARMUP_YM] + B.PANEL_MONTHS:
        warmup_pairs.add(("BTCUSDT", ym))
    print(f"[pairs] member={len(member_pairs)} warmup={len(warmup_pairs)}", flush=True)

    jobs: list[tuple[Path, str]] = []
    for sym, ym in sorted(warmup_pairs):
        for stream in ("klines_1h", "fundingRate", "markPriceKlines_1h", "premiumIndexKlines_1h"):
            jobs.append((dest_for(stream, sym, ym), url_for(stream, sym, ym)))
    for sym, ym in sorted(member_pairs):
        jobs.append((dest_for("klines_5m", sym, ym), url_for("klines_5m", sym, ym)))
    for sym in B.SPOT_1M_SYMBOLS:
        for ym in B.SPOT_1M_MONTHS:
            jobs.append((dest_for("klines_1m", sym, ym), url_for("klines_1m", sym, ym)))
    gap_dates = [d for ds in B.PRETRAIN_GAP_WINDOWS.values() for d in ds]
    for sym, ym in sorted(warmup_pairs):
        if ym in B.PRETRAIN_GAP_WINDOWS:
            for d in B.PRETRAIN_GAP_WINDOWS[ym]:
                jobs.append((DAILY1H / sym / f"{sym}-1h-{d}.zip", f"{DAILY}/klines/{sym}/1h/{sym}-1h-{d}.zip"))
    for sym, ym in sorted(member_pairs):
        if ym in B.PRETRAIN_GAP_WINDOWS:
            for d in B.PRETRAIN_GAP_WINDOWS[ym]:
                jobs.append((DAILY5M / sym / f"{sym}-5m-{d}.zip", f"{DAILY}/klines/{sym}/5m/{sym}-5m-{d}.zip"))
    # de-dup by dest
    seen: dict[str, str] = {}
    for dest, url in jobs:
        seen[str(dest)] = url
    jobs = [(Path(k), v) for k, v in seen.items()]
    print(f"[jobs] unique_dests={len(jobs)}", flush=True)

    counts: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(fetch, d, u) for d, u in jobs]
        for f in as_completed(futs):
            st = f.result()
            counts[st] = counts.get(st, 0) + 1
            done += 1
            if done % 1000 == 0:
                print(f"...{done}/{len(jobs)} {counts}", flush=True)
    print(f"DONE jobs={len(jobs)} counts={counts}", flush=True)


if __name__ == "__main__":
    main()
