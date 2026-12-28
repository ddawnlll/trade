"""Full one-minute spot download on Modal (CPU only), because the files do not fit on the project server.

The files stay in the Modal volume `trade-phase18-data` under /spot_1m; only the small reports are copied back.
Finished files are kept and skipped, so an interrupted run continues with the same command.

    modal run --detach scripts/modal_spot_1m.py [--limit 200]
    modal volume get trade-phase18-data /spot_1m/coverage.csv .
"""

from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/repo")
OUT = Path("/vol/spot_1m")
THREADS, SHARD, MAX_CONTAINERS = 4, 100, 10  # at most 40 requests at a time to the public archive

app = modal.App("trade-spot-1m")
volume = modal.Volume.from_name("trade-phase18-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "pandas==3.1.2", "pyarrow==27.0.0")
    .env({"PYTHONPATH": "/repo/src"})
    .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "scripts/download_spot_1m.py", "/repo/scripts/download_spot_1m.py")
    .add_local_file(ROOT / "data/panel_v3/monthly_universe.parquet", "/repo/data/panel_v3/monthly_universe.parquet")
)


@app.function(image=image, volumes={"/vol": volume}, cpu=1.0, memory=2048, timeout=3600, retries=2, max_containers=MAX_CONTAINERS)
def fetch(shard: list[tuple[str, ...]]) -> dict[str, Any]:
    """Download one group of coin-months; checksum, sealing and gap rules are those of the shared downloader."""
    from trade.data.spot_minute_klines import SpotCoinMonthPlan, download_coin_month

    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        got = list(ex.map(lambda p: download_coin_month(SpotCoinMonthPlan(*p), OUT), shard))
    volume.commit()
    status: dict[str, int] = {}
    for r in got:
        status[r.status] = status.get(r.status, 0) + 1
    return {"status": status, "rows": sum(r.n_rows for r in got), "seconds": time.time() - t0}


@app.function(image=image, volumes={"/vol": volume}, cpu=1.0, memory=2048, timeout=600)
def plan() -> list[tuple[str, ...]]:
    """List the coin-months from archive names and sizes; no prices are read."""
    import dataclasses
    import importlib.util

    spec = importlib.util.spec_from_file_location("dl", "/repo/scripts/download_spot_1m.py")
    assert spec and spec.loader
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    futures = dl._load_futures_symbols(Path("/repo/data/panel_v3/monthly_universe.parquet"))
    names = sorted({c for s in futures for c in _candidates(s)})
    available: dict[str, list[str]] = {}
    with ThreadPoolExecutor(16) as ex:  # one listing request per coin takes over a second
        found = sorted(k for part in ex.map(lambda n: dl.list_spot_1m_sizes([n]), names) for k in part)
    for sym, ym in found:
        available.setdefault(sym, []).append(ym)
    plans = dl.plan_from_mapping(dl.build_mapping(futures, set(available)), available)
    return [dataclasses.astuple(p) for p in plans]


def _candidates(futures_symbol: str) -> list[str]:
    from trade.data.spot_minute_klines import classify_spot_symbol, spot_candidates

    return [c for c in spot_candidates(futures_symbol) if classify_spot_symbol(c) == "keep"]


@app.function(image=image, volumes={"/vol": volume}, cpu=4.0, memory=8192, timeout=4 * 3600)
def report(limit: int = 0) -> None:
    """Run the normal command over the finished files: it rereads every file and writes the reports."""
    volume.reload()
    cmd = [sys.executable, "-u", "/repo/scripts/download_spot_1m.py", "--out", str(OUT), "--universe", "/repo/data/panel_v3/monthly_universe.parquet"]
    subprocess.run([*cmd, *(["--limit", str(limit)] if limit else [])], check=True)
    volume.commit()


@app.function(image=image, timeout=6 * 3600)
def run(limit: int = 0) -> None:
    todo = plan.remote()
    todo = todo[:limit] if limit else todo
    shards = [todo[i::max(1, -(-len(todo) // SHARD))] for i in range(max(1, -(-len(todo) // SHARD)))]
    print(f"{len(todo)} coin-months in {len(shards)} groups", flush=True)
    for i, r in enumerate(fetch.map(shards, order_outputs=False), 1):
        print(f"{i}/{len(shards)} {r['status']} rows={r['rows']} {r['seconds']:.0f}s", flush=True)
    report.remote(limit)


@app.local_entrypoint()
def main(limit: int = 0) -> None:
    run.remote(limit)
