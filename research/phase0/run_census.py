#!/usr/bin/env python3
"""
Phase 0 Data Integrity Census for Binance USDT-M Perpetuals.

Strictly follows research/phase0/phase0_preregistration.md.
STRICT SEAL RULE:
  On Purge Gap 2 (2023-12-18 00:00 UTC) through Final (2026-11-30 23:00 UTC),
  this script inspects ONLY metadata & data integrity:
    - S3 object keys, dates, byte sizes, HTTP status codes
    - Listing / first-active (volume > 0) and delisting / last-active timestamps
    - Row counts, gap counts, duplicate/non-monotonic timestamps, header & ts-unit flags
    - Boolean frozen flags (volume == 0 OR (O==H==L==C AND trades==0)) — OHLC discarded immediately
    - Trailing 30d quote_volume strictly for point-in-time eligible-coin ranking
    - fundingRate calc_time / funding_interval_hours ONLY (last_funding_rate ignored/dropped)
    - daily/metrics (OI) S3 dates, byte sizes, row & duplicate timestamp counts ONLY (no OI values)

Outputs ONLY the assigned Phase 0 census artifacts in research/phase0/:
  - s3_manifest.json
  - monthly_census.parquet
  - delisted_frozen_audit.parquet
  - oi_coverage.parquet
  - funding_interval_audit.parquet

Caches downloaded zips and S3 listings under data/cache/.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
PHASE0_DIR = ROOT / "research" / "phase0"
CACHE_DIR = ROOT / "data" / "cache"
S3_CACHE_DIR = CACHE_DIR / "s3"
LISTING_CACHE_DIR = CACHE_DIR / "s3_listings"

S3_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DATA_BASE = "https://data.binance.vision"
FAPI_FUNDING_INFO = "https://fapi.binance.com/fapi/v1/fundingInfo"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

WINDOW_START = datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc)
WINDOW_END_EXCL = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
WINDOW_START_MS = int(WINDOW_START.timestamp() * 1000)
WINDOW_END_EXCL_MS = int(WINDOW_END_EXCL.timestamp() * 1000)

# Locked split boundaries (648 | 1 | 432 | 1 | 1078 days)
PRETRAIN_START = datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc)
GAP1_START = datetime(2022, 10, 11, 0, 0, tzinfo=timezone.utc)
SEL_START = datetime(2022, 10, 12, 0, 0, tzinfo=timezone.utc)
GAP2_START = datetime(2023, 12, 18, 0, 0, tzinfo=timezone.utc)
FINAL_START = datetime(2023, 12, 19, 0, 0, tzinfo=timezone.utc)

SEAL_START_MS = int(GAP2_START.timestamp() * 1000)

MONTHS_71 = [f"{y:04d}-{m:02d}" for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]
MONTHS_ALL_POSSIBLE = [f"{y:04d}-{m:02d}" for y in range(2019, 2027) for m in range(1, 13) if (y, m) >= (2019, 9) and (y, m) <= (2026, 12)]

DELIVERY_RE = re.compile(r"_[0-9]{6}$")
COMPOSITE_SPECIALS = {"BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "ALLUSDT"}

NAMED_DELISTED = [
    "SRMUSDT", "FTTUSDT", "OMGUSDT", "RAYUSDT", "LUNAUSDT",
    "ANCUSDT", "WAVESUSDT", "RNDRUSDT", "MATICUSDT", "ANTUSDT", "UNFIUSDT",
]
EARLY_2021_MAJORS = [
    "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "SOLUSDT",
    "LINKUSDT", "DOTUSDT", "LTCUSDT", "AVAXUSDT", "UNIUSDT",
]
ANCHORS = ["BTCUSDT", "ETHUSDT"]

MAX_WORKERS = 24
_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        retry = Retry(total=4, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers.update({"User-Agent": "phase0-census-research/1.0"})
        _thread_local.session = s
    return _thread_local.session


def ms_to_iso(ms: int | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ms_to_date(ms: int | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def month_start_dt(ym: str) -> datetime:
    y, m = int(ym[:4]), int(ym[5:7])
    return datetime(y, m, 1, 0, 0, tzinfo=timezone.utc)


def month_end_excl_dt(ym: str) -> datetime:
    y, m = int(ym[:4]), int(ym[5:7])
    if m == 12:
        return datetime(y + 1, 1, 1, 0, 0, tzinfo=timezone.utc)
    return datetime(y, m + 1, 1, 0, 0, tzinfo=timezone.utc)


def month_slice_label(ym: str) -> str:
    s = month_start_dt(ym)
    e = month_end_excl_dt(ym) - timedelta(hours=1)
    if e < GAP1_START:
        return "Pre-training"
    if s <= GAP1_START <= e:
        return "Pre-training/Gap1/Selection"
    if s >= SEL_START and e < GAP2_START:
        return "Selection"
    if s <= GAP2_START <= e:
        return "Selection/Gap2/Final"
    return "Final(SEALED)"


def ts_slice_label(ms: int) -> str:
    dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    if dt < GAP1_START:
        return "Pre-training"
    if dt < SEL_START:
        return "Gap1"
    if dt < GAP2_START:
        return "Selection"
    if dt < FINAL_START:
        return "Gap2"
    return "Final"


def ym_diff(ym_a: str, ym_b: str) -> int:
    """Return integer months ym_b - ym_a."""
    ya, ma = int(ym_a[:4]), int(ym_a[5:7])
    yb, mb = int(ym_b[:4]), int(ym_b[5:7])
    return (yb - ya) * 12 + (mb - ma)


def extract_ym_from_key(key: str) -> str | None:
    m = re.search(r"-(\d{4}-\d{2})\.zip$", key)
    return m.group(1) if m else None


def extract_date_from_key(key: str) -> str | None:
    m = re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", key)
    return m.group(1) if m else None


def safe_cache_path(s3_key: str) -> Path:
    # Replace non-ASCII or problematic chars safely while preserving uniqueness
    parts = [urllib.parse.quote(p, safe="._-") for p in s3_key.split("/")]
    return S3_CACHE_DIR.joinpath(*parts)


# ---------------------------------------------------------------------------
# S3 Listing & Cached Download Helpers
# ---------------------------------------------------------------------------
def s3_list_common_prefixes(prefix: str, cache_name: str | None = None) -> list[str]:
    if cache_name:
        cp = LISTING_CACHE_DIR / f"{cache_name}.json"
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))
    s = get_session()
    out: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
        if token:
            params["continuation-token"] = token
        r = s.get(S3_BASE, params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for cp_el in root.findall("s3:CommonPrefixes", S3_NS):
            p = cp_el.find("s3:Prefix", S3_NS)
            if p is not None and p.text:
                out.append(p.text[len(prefix):].rstrip("/"))
        trunc = root.find("s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", S3_NS)
            token = nt.text if nt is not None else None
        else:
            break
    if cache_name:
        LISTING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (LISTING_CACHE_DIR / f"{cache_name}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return out


def s3_list_objects(prefix: str) -> list[tuple[str, int]]:
    """Return list of (key, size_bytes) for all objects under prefix (paginated)."""
    s = get_session()
    out: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = s.get(S3_BASE, params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", S3_NS):
            k = c.find("s3:Key", S3_NS)
            sz = c.find("s3:Size", S3_NS)
            if k is not None and k.text and k.text.endswith(".zip"):
                out.append((k.text, int(sz.text) if sz is not None and sz.text else 0))
        trunc = root.find("s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", S3_NS)
            token = nt.text if nt is not None else None
        else:
            break
    return out


def download_s3_key(key: str) -> Path | None:
    p = safe_cache_path(key)
    if p.exists() and p.stat().st_size > 0:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    # URL-encode each path segment for non-ASCII symbols
    encoded_key = "/".join(urllib.parse.quote(seg, safe="._-") for seg in key.split("/"))
    url = f"{DATA_BASE}/{encoded_key}"
    s = get_session()
    r = s.get(url, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    tmp = p.with_suffix(".zip.part")
    tmp.write_bytes(r.content)
    tmp.replace(p)
    return p


def batch_list_objects(prefix_map: dict[str, str], cache_file: Path, max_workers: int = MAX_WORKERS) -> dict[str, list[list[Any]]]:
    """Batch S3 list objects for {id: prefix}, incrementally cached to JSON."""
    results: dict[str, list[list[Any]]] = {}
    if cache_file.exists():
        results = json.loads(cache_file.read_text(encoding="utf-8"))
    missing = {k: pfx for k, pfx in prefix_map.items() if k not in results}
    if not missing:
        return {k: results[k] for k in prefix_map if k in results}
    print(f"  listing {len(missing)} uncached/{len(prefix_map)} prefixes for {cache_file.name}...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(s3_list_objects, pfx): k for k, pfx in missing.items()}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            try:
                objs = fut.result()
                results[k] = [[key, sz] for key, sz in objs]
            except Exception as exc:
                print(f"[WARN] list failed for {k}: {exc}", file=sys.stderr)
                results[k] = []
            if i % 200 == 0 or i == len(futs):
                print(f"  listed {i}/{len(futs)} ({time.time() - t0:.1f}s)")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    return {k: results[k] for k in prefix_map if k in results}


def batch_download(keys: list[str], desc: str, max_workers: int = MAX_WORKERS) -> dict[str, Path | None]:
    keys = sorted(set(keys))
    out: dict[str, Path | None] = {}
    missing = [k for k in keys if not (safe_cache_path(k).exists() and safe_cache_path(k).stat().st_size > 0)]
    for k in keys:
        p = safe_cache_path(k)
        if p.exists() and p.stat().st_size > 0:
            out[k] = p
    if not missing:
        print(f"  {desc}: all {len(keys)} cached")
        return out
    print(f"  {desc}: downloading {len(missing)}/{len(keys)} files...")
    t0 = time.time()
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_s3_key, k): k for k in missing}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            try:
                out[k] = fut.result()
            except Exception as exc:
                failed += 1
                out[k] = None
                if failed <= 10:
                    print(f"[WARN] download failed {k}: {exc}", file=sys.stderr)
            if i % 500 == 0 or i == len(missing):
                print(f"    {desc}: {i}/{len(missing)} ({time.time() - t0:.1f}s, failed={failed})")
    return out


# ---------------------------------------------------------------------------
# Metadata-Only Zip Parsers (ZERO OHLC/rate/OI values retained!)
# ---------------------------------------------------------------------------
def parse_kline_zip_metadata(zip_path: Path) -> dict[str, Any]:
    """
    Parse kline CSV inside zip strictly for metadata & integrity.
    Immediately evaluates is_ohlc_flat = (O==H==L==C) and DISCARDS OHLC prices.
    Returns compact dict of column arrays / counters.
    """
    has_header = False
    ts_units: set[str] = set()
    col_counts: set[int] = set()
    malformed = 0
    neg_values = 0
    ts_list: list[int] = []
    vol_gt0: list[bool] = []
    qv_list: list[float] = []
    trades_list: list[int] = []
    is_frozen: list[bool] = []

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return {"error": "no_csv_in_zip"}
            with zf.open(csv_names[0], "r") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                reader = csv.reader(text)
                for row_idx, row in enumerate(reader):
                    if not row:
                        continue
                    first = row[0].strip()
                    if row_idx == 0 and not first.isdigit():
                        has_header = True
                        continue
                    col_counts.add(len(row))
                    if len(row) < 9:
                        malformed += 1
                        continue
                    try:
                        ts_raw = int(first)
                        if ts_raw >= 10**14:
                            ts_units.add("us")
                            ts_ms = ts_raw // 1000
                        else:
                            ts_units.add("ms")
                            ts_ms = ts_raw
                        # Evaluate OHLC equality locally, discard prices immediately!
                        _o = float(row[1])
                        _h = float(row[2])
                        _l = float(row[3])
                        _c = float(row[4])
                        _vol = float(row[5])
                        _qv = float(row[7])
                        _tr = int(float(row[8]))
                        if not (np.isfinite(_o) and np.isfinite(_h) and np.isfinite(_l) and np.isfinite(_c)
                                and np.isfinite(_vol) and np.isfinite(_qv)):
                            malformed += 1
                            continue
                        if _vol < 0 or _qv < 0 or _tr < 0:
                            neg_values += 1
                        ohlc_flat = (_o == _h == _l == _c)
                        del _o, _h, _l, _c  # strictly discard OHLC
                        frz = (_vol == 0.0) or (ohlc_flat and _tr == 0)
                        ts_list.append(ts_ms)
                        vol_gt0.append(_vol > 0.0)
                        qv_list.append(_qv)
                        trades_list.append(_tr)
                        is_frozen.append(frz)
                    except (ValueError, IndexError):
                        malformed += 1
    except Exception as exc:
        return {"error": f"zip_read_error:{type(exc).__name__}"}

    # Check monotonicity before sorting
    non_monotonic = 0
    for i in range(1, len(ts_list)):
        if ts_list[i] < ts_list[i - 1]:
            non_monotonic += 1

    return {
        "error": "",
        "has_header": has_header,
        "ts_units": sorted(ts_units),
        "col_counts": sorted(col_counts),
        "malformed": malformed,
        "neg_values": neg_values,
        "non_monotonic": non_monotonic,
        "ts": ts_list,
        "vol_gt0": vol_gt0,
        "qv": qv_list,
        "trades": trades_list,
        "frozen": is_frozen,
    }


def parse_funding_zip_metadata(zip_path: Path) -> dict[str, Any]:
    """
    Parse fundingRate CSV strictly for timestamp & funding_interval_hours metadata.
    NEVER reads or stores last_funding_rate column!
    """
    has_header = False
    ts_units: set[str] = set()
    col_counts: set[int] = set()
    malformed = 0
    ts_list: list[int] = []
    csv_intervals: list[int | None] = []
    header_cols: list[str] = []

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return {"error": "no_csv_in_zip"}
            with zf.open(csv_names[0], "r") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                reader = csv.reader(text)
                for row_idx, row in enumerate(reader):
                    if not row:
                        continue
                    first = row[0].strip()
                    if row_idx == 0 and not first.isdigit():
                        has_header = True
                        header_cols = [c.strip() for c in row]
                        continue
                    col_counts.add(len(row))
                    if len(row) < 2:
                        malformed += 1
                        continue
                    try:
                        ts_raw = int(first)
                        if ts_raw >= 10**14:
                            ts_units.add("us")
                            ts_ms = ts_raw // 1000
                        else:
                            ts_units.add("ms")
                            ts_ms = ts_raw
                        # Column 1 is funding_interval_hours, column 2 is last_funding_rate (IGNORED!)
                        interval_val: int | None = None
                        if len(row) >= 3:
                            s_int = row[1].strip()
                            if s_int != "":
                                interval_val = int(float(s_int))
                        ts_list.append(ts_ms)
                        csv_intervals.append(interval_val)
                    except (ValueError, IndexError):
                        malformed += 1
    except Exception as exc:
        return {"error": f"zip_read_error:{type(exc).__name__}"}

    non_monotonic = 0
    for i in range(1, len(ts_list)):
        if ts_list[i] < ts_list[i - 1]:
            non_monotonic += 1

    return {
        "error": "",
        "has_header": has_header,
        "header_cols": header_cols,
        "ts_units": sorted(ts_units),
        "col_counts": sorted(col_counts),
        "malformed": malformed,
        "non_monotonic": non_monotonic,
        "ts": ts_list,
        "csv_intervals": csv_intervals,
    }


def parse_metrics_zip_metadata(zip_path: Path) -> dict[str, Any]:
    """
    Parse daily/metrics (OI) CSV strictly for timestamp/header/duplicate integrity.
    NEVER reads or stores OI values!
    """
    has_header = False
    header_cols: list[str] = []
    ts_list: list[str] = []
    malformed = 0
    col_counts: set[int] = set()
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return {"error": "no_csv_in_zip"}
            with zf.open(csv_names[0], "r") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                reader = csv.reader(text)
                for row_idx, row in enumerate(reader):
                    if not row:
                        continue
                    if row_idx == 0 and ("create_time" in row[0].lower() or not any(ch.isdigit() for ch in row[0])):
                        has_header = True
                        header_cols = [c.strip() for c in row]
                        continue
                    col_counts.add(len(row))
                    if len(row) < 2:
                        malformed += 1
                        continue
                    # Column 0 is create_time; ALL numeric OI columns ignored!
                    ts_list.append(row[0].strip())
    except Exception as exc:
        return {"error": f"zip_read_error:{type(exc).__name__}"}

    uniq = len(set(ts_list))
    return {
        "error": "",
        "has_header": has_header,
        "header_cols": header_cols,
        "col_counts": sorted(col_counts),
        "rows": len(ts_list),
        "unique_ts": uniq,
        "duplicate_ts": len(ts_list) - uniq,
        "malformed": malformed,
    }


def analyze_1h_continuity(ts_sorted_unique: list[int], start_ms: int, end_ms_incl: int) -> tuple[int, int, int]:
    """Return (expected, missing, max_contiguous_gap_hours) inside [start_ms, end_ms_incl]."""
    step = 3_600_000
    s = ((start_ms + step - 1) // step) * step if start_ms % step != 0 else start_ms
    e = (end_ms_incl // step) * step
    if e < s:
        return (0, 0, 0)
    expected = (e - s) // step + 1
    in_range = [t for t in ts_sorted_unique if s <= t <= e and t % step == 0]
    present = len(in_range)
    missing = expected - present
    max_gap = 0
    if missing > 0:
        if not in_range:
            max_gap = expected
        else:
            if in_range[0] > s:
                max_gap = max(max_gap, (in_range[0] - s) // step)
            for i in range(1, len(in_range)):
                diff_h = (in_range[i] - in_range[i - 1]) // step - 1
                if diff_h > max_gap:
                    max_gap = diff_h
            if e > in_range[-1]:
                max_gap = max(max_gap, (e - in_range[-1]) // step)
    return (expected, missing, max_gap)


# ---------------------------------------------------------------------------
# Main Census Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    print("=== Phase 0 Data Integrity Census ===")
    print(f"Window: {WINDOW_START.isoformat()} -> {WINDOW_END_EXCL.isoformat()} (excl), {len(MONTHS_71)} complete months")
    LISTING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    S3_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Enumerate ALL S3 klines prefixes & classify vs exchangeInfo
    # -----------------------------------------------------------------------
    print("\n[1/7] Enumerating S3 klines prefixes & classifying symbols...")
    s3_prefixes = s3_list_common_prefixes("data/futures/um/monthly/klines/", cache_name="all_klines_prefixes")
    exchange_info = json.loads((PHASE0_DIR / "exchange_info.json").read_text(encoding="utf-8"))
    ei_map = {s["symbol"]: s for s in exchange_info["symbols"]}

    # Also fetch/cache live fundingInfo (public metadata)
    fi_cache = LISTING_CACHE_DIR / "live_funding_info.json"
    if fi_cache.exists():
        funding_info = json.loads(fi_cache.read_text(encoding="utf-8"))
    else:
        r = get_session().get(FAPI_FUNDING_INFO, timeout=20)
        r.raise_for_status()
        funding_info = r.json()
        fi_cache.write_text(json.dumps(funding_info, indent=2), encoding="utf-8")
    fi_map = {x["symbol"]: x for x in funding_info}

    buckets: dict[str, list[str]] = defaultdict(list)
    for sym in sorted(set(s3_prefixes)):
        if DELIVERY_RE.search(sym):
            buckets["EXCLUDED_DELIVERY"].append(sym)
            continue
        if not sym.endswith("USDT"):
            buckets["EXCLUDED_NON_USDT"].append(sym)
            continue
        if sym in ei_map:
            info = ei_map[sym]
            ct = info.get("contractType", "")
            qa = info.get("quoteAsset", "")
            ma = info.get("marginAsset", "")
            st = info.get("status", "UNKNOWN")
            if ct == "PERPETUAL" and qa == "USDT" and ma == "USDT":
                buckets[f"PERP_{st}"].append(sym)
            elif ct == "TRADIFI_PERPETUAL":
                buckets["EXCLUDED_TRADIFI_PERPETUAL"].append(sym)
            else:
                buckets[f"EXCLUDED_OTHER_CT_{ct}"].append(sym)
        else:
            buckets["ABSENT_FROM_EXCHANGEINFO"].append(sym)

    # Check live TRADIFI_PERPETUAL prefixes for historical pre-onboard crypto perp collisions (RT-P0-01)
    tradifi_syms_raw = list(buckets["EXCLUDED_TRADIFI_PERPETUAL"])
    tradifi_1d_listing = batch_list_objects(
        {sym: f"data/futures/um/monthly/klines/{sym}/1d/" for sym in tradifi_syms_raw},
        LISTING_CACHE_DIR / "tradifi_1d_objects.json",
    )
    tradifi_collision_cutoff_ym: dict[str, str] = {}
    tradifi_collision_onboard_ms: dict[str, int] = {}
    tradifi_collision_info: dict[str, dict[str, Any]] = {}
    pure_tradifi: list[str] = []
    collision_crypto: list[str] = []
    for sym in tradifi_syms_raw:
        ob_ms = int(ei_map[sym].get("onboardDate", 0))
        ob_ym = datetime.fromtimestamp(ob_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m") if ob_ms > 0 else ""
        objs = tradifi_1d_listing.get(sym, [])
        pre_months = sorted(
            ym for key, _sz in objs
            if (ym := extract_ym_from_key(key)) is not None and ob_ym and ym < ob_ym
        )
        if pre_months:
            collision_crypto.append(sym)
            tradifi_collision_cutoff_ym[sym] = ob_ym
            tradifi_collision_onboard_ms[sym] = ob_ms
            tradifi_collision_info[sym] = {
                "symbol": sym,
                "ei_contract_type": ei_map[sym].get("contractType", ""),
                "ei_status": ei_map[sym].get("status", ""),
                "ei_onboard_date_utc": ms_to_iso(ob_ms),
                "ei_onboard_ym": ob_ym,
                "pre_onboard_1d_month_count": len(pre_months),
                "pre_onboard_1d_first_month": pre_months[0],
                "pre_onboard_1d_last_month": pre_months[-1],
            }
        else:
            pure_tradifi.append(sym)
    buckets["EXCLUDED_TRADIFI_PERPETUAL"] = sorted(pure_tradifi)
    buckets["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"] = sorted(collision_crypto)
    print(f"  TRADIFI ticker collisions recovered as historical crypto perps: {collision_crypto}")

    # Also check exchangeInfo USDT PERPETUAL symbols absent from S3
    ei_usdt_perps = [
        s["symbol"] for s in exchange_info["symbols"]
        if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("marginAsset") == "USDT"
    ]
    ei_only_no_s3 = sorted(set(ei_usdt_perps) - set(s3_prefixes))
    buckets["EXCHANGEINFO_ONLY_NO_S3_KLINES"] = ei_only_no_s3

    candidate_perps = sorted(
        buckets["PERP_TRADING"]
        + buckets["PERP_SETTLING"]
        + buckets["PERP_PENDING_TRADING"]
        + buckets["ABSENT_FROM_EXCHANGEINFO"]
        + buckets["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"]
    )
    print(f"  Total S3 klines prefixes: {len(s3_prefixes)}")
    for k in sorted(buckets):
        print(f"    {k}: {len(buckets[k])}")
    print(f"  Total candidate USDT-M perpetuals (incl. ABSENT & pre-TradFi collisions): {len(candidate_perps)}")

    def sym_status_label(sym: str) -> str:
        if sym in tradifi_collision_cutoff_ym:
            return "HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"
        if sym in ei_map:
            return f"PERP_{ei_map[sym]['status']}"
        return "ABSENT_FROM_EXCHANGEINFO"

    # Check live fundingInfo distribution across exchangeInfo categories
    fi_dist_by_bucket: dict[str, dict[str, int]] = {}
    for bname in ["PERP_TRADING", "PERP_SETTLING", "EXCLUDED_TRADIFI_PERPETUAL"]:
        c = Counter()
        for sym in buckets[bname]:
            if sym in fi_map:
                c[str(fi_map[sym].get("fundingIntervalHours", "NA"))] += 1
            else:
                c["NOT_IN_FUNDINGINFO"] += 1
        fi_dist_by_bucket[bname] = dict(sorted(c.items()))
    print(f"  Live fundingInfo intervals (PERP_TRADING): {fi_dist_by_bucket['PERP_TRADING']}")
    print(f"  Live fundingInfo intervals (PERP_SETTLING): {fi_dist_by_bucket['PERP_SETTLING']}")
    print(f"  Live fundingInfo intervals (TRADIFI): {fi_dist_by_bucket['EXCLUDED_TRADIFI_PERPETUAL']}")

    # -----------------------------------------------------------------------
    # 2. List S3 klines/1d for all candidate perpetuals
    # -----------------------------------------------------------------------
    print("\n[2/7] Listing S3 monthly klines/1d objects for candidate perpetuals...")
    d1_prefix_map = {sym: f"data/futures/um/monthly/klines/{sym}/1d/" for sym in candidate_perps}
    d1_listing = batch_list_objects(d1_prefix_map, LISTING_CACHE_DIR / "klines_1d_objects.json")

    all_d1_months = set()
    d1_keys_to_dl: list[str] = []
    d1_sym_months: dict[str, list[str]] = {}
    d1_sym_2026_12: list[str] = []
    for sym in candidate_perps:
        objs = d1_listing.get(sym, [])
        cutoff_ym = tradifi_collision_cutoff_ym.get(sym)
        ms = []
        for key, _sz in objs:
            ym = extract_ym_from_key(key)
            if not ym:
                continue
            if cutoff_ym and ym >= cutoff_ym:
                continue
            all_d1_months.add(ym)
            if ym == "2026-12":
                d1_sym_2026_12.append(sym)
                continue
            if ym <= "2026-11":
                ms.append(ym)
                d1_keys_to_dl.append(key)
        d1_sym_months[sym] = sorted(ms)

    latest_complete_month = max((m for m in all_d1_months if m <= "2026-11"), default="")
    has_2026_12 = "2026-12" in all_d1_months
    print(f"  S3 klines/1d month range: {min(all_d1_months)} .. {max(all_d1_months)}")
    print(f"  Latest complete month <= 2026-11: {latest_complete_month}, partial 2026-12 present: {has_2026_12} ({len(d1_sym_2026_12)} syms)")
    print(f"  Total 1d monthly zips through 2026-11: {len(d1_keys_to_dl)}")

    # Check symbols with zero 1d monthly zips (could be Dec 2026 new listings or empty prefixes)
    zero_d1_syms = [s for s in candidate_perps if not d1_sym_months[s]]
    print(f"  Candidate symbols with 0 monthly 1d zips <= 2026-11: {len(zero_d1_syms)}")
    if zero_d1_syms:
        print(f"    Sample: {zero_d1_syms[:15]}")

    # -----------------------------------------------------------------------
    # 3. Download & parse ALL 1d monthly zips (metadata only)
    # -----------------------------------------------------------------------
    print("\n[3/7] Downloading & parsing 1d monthly zips (metadata only; OHLC discarded)...")
    d1_paths = batch_download(d1_keys_to_dl, "klines/1d")

    # Accumulate per-symbol daily metadata (strictly: ts, vol_gt0, qv, trades, frozen)
    sym_daily: dict[str, dict[int, tuple[bool, float, int, bool]]] = {}
    d1_schema_stats = {
        "files_parsed": 0, "files_error": 0, "header_true": 0, "header_false": 0,
        "ts_us_files": 0, "ts_ms_files": 0, "malformed_rows": 0, "neg_values": 0,
        "duplicate_rows": 0, "non_monotonic_rows": 0, "col_counts": Counter(),
        "us_first_month": None, "header_first_month": None,
    }
    sym_d1_last_file_month: dict[str, str] = {}
    sym_d1_first_file_month: dict[str, str] = {}
    for sym in candidate_perps:
        if d1_sym_months[sym]:
            sym_d1_first_file_month[sym] = d1_sym_months[sym][0]
            sym_d1_last_file_month[sym] = d1_sym_months[sym][-1]

    t0 = time.time()
    for sym in candidate_perps:
        objs = d1_listing.get(sym, [])
        cutoff_ym = tradifi_collision_cutoff_ym.get(sym)
        dmap: dict[int, tuple[bool, float, int, bool]] = {}
        for key, _sz in objs:
            ym = extract_ym_from_key(key)
            if not ym or ym > "2026-11":
                continue
            if cutoff_ym and ym >= cutoff_ym:
                continue
            p = d1_paths.get(key)
            if p is None:
                continue
            res = parse_kline_zip_metadata(p)
            if res["error"]:
                d1_schema_stats["files_error"] += 1
                continue
            d1_schema_stats["files_parsed"] += 1
            if res["has_header"]:
                d1_schema_stats["header_true"] += 1
                if d1_schema_stats["header_first_month"] is None or ym < d1_schema_stats["header_first_month"]:
                    d1_schema_stats["header_first_month"] = ym
            else:
                d1_schema_stats["header_false"] += 1
            if "us" in res["ts_units"]:
                d1_schema_stats["ts_us_files"] += 1
                if d1_schema_stats["us_first_month"] is None or ym < d1_schema_stats["us_first_month"]:
                    d1_schema_stats["us_first_month"] = ym
            if "ms" in res["ts_units"]:
                d1_schema_stats["ts_ms_files"] += 1
            d1_schema_stats["malformed_rows"] += res["malformed"]
            d1_schema_stats["neg_values"] += res["neg_values"]
            d1_schema_stats["non_monotonic_rows"] += res["non_monotonic"]
            for cc in res["col_counts"]:
                d1_schema_stats["col_counts"][str(cc)] += 1
            for ts, vgt, qv, tr, frz in zip(res["ts"], res["vol_gt0"], res["qv"], res["trades"], res["frozen"]):
                if ts in dmap:
                    d1_schema_stats["duplicate_rows"] += 1
                else:
                    dmap[ts] = (vgt, qv, tr, frz)
        if dmap:
            sym_daily[sym] = dmap

    d1_schema_stats["col_counts"] = dict(d1_schema_stats["col_counts"])
    print(f"  Parsed {d1_schema_stats['files_parsed']} 1d zips in {time.time()-t0:.1f}s "
          f"(errors={d1_schema_stats['files_error']}, header={d1_schema_stats['header_true']}/"
          f"noheader={d1_schema_stats['header_false']}, us={d1_schema_stats['ts_us_files']}, "
          f"dups={d1_schema_stats['duplicate_rows']}, nonmono={d1_schema_stats['non_monotonic_rows']})")

    # Compute first_active_1d and last_active_1d for every symbol
    sym_first_active_ms: dict[str, int] = {}
    sym_last_active_ms: dict[str, int] = {}
    sym_peak_30d_qv: dict[str, float] = {}
    sym_total_qv: dict[str, float] = {}
    for sym, dmap in sym_daily.items():
        active_ts = sorted(ts for ts, (vgt, _, _, _) in dmap.items() if vgt)
        if active_ts:
            sym_first_active_ms[sym] = active_ts[0]
            sym_last_active_ms[sym] = active_ts[-1]
        sym_total_qv[sym] = sum(qv for _, qv, _, _ in dmap.values())

    # -----------------------------------------------------------------------
    # 4. Build point-in-time eligible universe & Top-30 for 71 months
    # -----------------------------------------------------------------------
    print("\n[4/7] Computing point-in-time monthly census (2021-01 .. 2026-11)...")
    monthly_top30: dict[str, list[str]] = {}
    monthly_rows: list[dict[str, Any]] = []
    # Keep track of peak trailing qv for deterministic delisted selection
    sym_max_trailing_qv: dict[str, float] = defaultdict(float)

    for ym in MONTHS_71:
        m_start = month_start_dt(ym)
        m_end_excl = month_end_excl_dt(ym)
        m_start_ms = int(m_start.timestamp() * 1000)
        m_end_excl_ms = int(m_end_excl.timestamp() * 1000)
        min_hist_cutoff_ms = int((m_start - timedelta(days=60)).timestamp() * 1000)
        trail_start_ms = int((m_start - timedelta(days=30)).timestamp() * 1000)

        total_seen = 0
        eligible: list[tuple[float, str, int]] = []
        new_listings = 0
        delistings = 0
        frozen_tail_syms = 0

        for sym, dmap in sym_daily.items():
            fa = sym_first_active_ms.get(sym)
            la = sym_last_active_ms.get(sym)
            if fa is None or la is None:
                continue
            if fa < m_end_excl_ms:
                total_seen += 1
            if m_start_ms <= fa < m_end_excl_ms:
                new_listings += 1
            # Count delisting only if last_active is in month M AND strictly before window end day (2026-11-29)
            if m_start_ms <= la < m_end_excl_ms and (ym < "2026-11" or la < int(datetime(2026, 11, 29, tzinfo=timezone.utc).timestamp() * 1000)):
                delistings += 1
            # Frozen tail active: symbol has rows inside month M strictly AFTER its last_active_1d
            if la < m_start_ms:
                if any(m_start_ms <= ts < m_end_excl_ms for ts in dmap):
                    frozen_tail_syms += 1

            # Eligible (strictly causal, RT-P0-02): first_active <= M_start - 60d
            # AND at least 1 active (volume > 0) day in trailing [M_start - 30d, M_start)
            if fa <= min_hist_cutoff_ms:
                t_qv = 0.0
                n_days = 0
                n_active_trail = 0
                for d_off in range(30):
                    dt_ms = trail_start_ms + d_off * 86_400_000
                    rec = dmap.get(dt_ms)
                    if rec is not None:
                        t_qv += rec[1]
                        n_days += 1
                        if rec[0]:
                            n_active_trail += 1
                if n_active_trail > 0:
                    eligible.append((t_qv, sym, n_days))
                    if t_qv > sym_max_trailing_qv[sym]:
                        sym_max_trailing_qv[sym] = t_qv

        # Sort descending by trailing 30d quote_volume, tie-break ascending by symbol
        eligible.sort(key=lambda x: (-x[0], x[1]))
        elig_count = len(eligible)
        top_n = min(30, elig_count) if elig_count >= 10 else 0
        top_syms = [s for _, s, _ in eligible[:top_n]]
        incomplete_trail_in_top30 = sum(1 for _, _, nd in eligible[:top_n] if nd < 30)
        monthly_top30[ym] = top_syms

        monthly_rows.append({
            "month": ym,
            "slice": month_slice_label(ym),
            "total_perps_seen": total_seen,
            "eligible_ge_60d_active": elig_count,
            "top_n_used": top_n,
            "top_n_incomplete_30d_days": incomplete_trail_in_top30,
            "new_listings_in_month": new_listings,
            "delistings_in_month": delistings,
            "frozen_tail_symbols_active": frozen_tail_syms,
            "gap_count_1h": 0,          # populated in Step 5
            "missing_hours_1h": 0,      # populated in Step 5
            "mid_life_frozen_1h": 0,    # populated in Step 5
            "post_delist_frozen_1h": 0, # populated in Step 5
            "top30_funding_present": 0, # populated in Step 6
            "top30_mark1h_present": 0,  # populated in Step 6
            "top30_prem1h_present": 0,  # populated in Step 6
        })

    jan21 = monthly_rows[0]
    print(f"  2021-01: total_seen={jan21['total_perps_seen']}, eligible_ge_60d={jan21['eligible_ge_60d_active']}, top_n={jan21['top_n_used']}")
    print(f"  2026-11: total_seen={monthly_rows[-1]['total_perps_seen']}, eligible_ge_60d={monthly_rows[-1]['eligible_ge_60d_active']}, top_n={monthly_rows[-1]['top_n_used']}")
    min_elig = min(monthly_rows, key=lambda r: r["eligible_ge_60d_active"])
    print(f"  Min eligible month: {min_elig['month']} ({min_elig['eligible_ge_60d_active']} eligible)")

    # -----------------------------------------------------------------------
    # 5. Full 1h kline audit on Top-30 monthly universe + Delisted cohort
    # -----------------------------------------------------------------------
    print("\n[5/7] Auditing 1h klines (full Top-30 universe + delisted cohort)...")
    # Build deterministic delisted audit cohort (named + top historical quote_volume SETTLING/ABSENT/collision)
    delisted_pool = sorted(
        set(
            buckets["PERP_SETTLING"]
            + buckets["ABSENT_FROM_EXCHANGEINFO"]
            + buckets["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"]
        )
    )
    delisted_cohort: list[str] = [s for s in NAMED_DELISTED if s in delisted_pool or s in sym_daily]
    # Add additional highest historical volume delisted symbols
    extra_delisted = sorted(
        [s for s in delisted_pool if s not in delisted_cohort and s in sym_daily],
        key=lambda s: (-sym_total_qv.get(s, 0.0), s),
    )
    for s in extra_delisted:
        if len(delisted_cohort) >= 20:
            break
        delisted_cohort.append(s)
    print(f"  Delisted audit cohort ({len(delisted_cohort)}): {delisted_cohort}")

    top30_pairs: set[tuple[str, str]] = set()
    top30_syms_union: set[str] = set()
    for ym, syms in monthly_top30.items():
        for s in syms:
            top30_pairs.add((s, ym))
            top30_syms_union.add(s)
    # Ensure BTCUSDT, ETHUSDT always included
    for s in ANCHORS:
        top30_syms_union.add(s)
        for ym in MONTHS_71:
            top30_pairs.add((s, ym))

    audit_syms_union = sorted(top30_syms_union | set(delisted_cohort))
    print(f"  Top-30 union symbols: {len(top30_syms_union)}, total (sym, month) pairs: {len(top30_pairs)}")
    print(f"  Listing klines/1h, fundingRate, markPriceKlines/1h, premiumIndexKlines/1h for {len(audit_syms_union)} syms...")

    h1_listing = batch_list_objects(
        {s: f"data/futures/um/monthly/klines/{s}/1h/" for s in audit_syms_union},
        LISTING_CACHE_DIR / "klines_1h_audit_objects.json",
    )
    fr_listing = batch_list_objects(
        {s: f"data/futures/um/monthly/fundingRate/{s}/" for s in audit_syms_union},
        LISTING_CACHE_DIR / "funding_rate_audit_objects.json",
    )
    mk_listing = batch_list_objects(
        {s: f"data/futures/um/monthly/markPriceKlines/{s}/1h/" for s in audit_syms_union},
        LISTING_CACHE_DIR / "mark_1h_audit_objects.json",
    )
    pm_listing = batch_list_objects(
        {s: f"data/futures/um/monthly/premiumIndexKlines/{s}/1h/" for s in audit_syms_union},
        LISTING_CACHE_DIR / "premium_1h_audit_objects.json",
    )

    # Also check 1m kline listing for SRMUSDT, BTCUSDT, ETHUSDT, and 10 other top-30/delisted sample
    m1_sample_syms = sorted(set(["SRMUSDT", "BTCUSDT", "ETHUSDT", "FTTUSDT", "OMGUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "WAVESUSDT"]))
    m1_sample_syms = [s for s in m1_sample_syms if s in sym_daily]
    m1_listing = batch_list_objects(
        {s: f"data/futures/um/monthly/klines/{s}/1m/" for s in m1_sample_syms},
        LISTING_CACHE_DIR / "klines_1m_sample_objects.json",
    )

    # Build maps: sym -> {ym: key} (strictly excluding post-collision TradFi months)
    def listing_to_ym_map(listing: dict[str, list[list[Any]]]) -> dict[str, dict[str, tuple[str, int]]]:
        out: dict[str, dict[str, tuple[str, int]]] = {}
        for s, objs in listing.items():
            cutoff_ym = tradifi_collision_cutoff_ym.get(s)
            m: dict[str, tuple[str, int]] = {}
            for key, sz in objs:
                ym = extract_ym_from_key(key)
                if ym and ym <= "2026-11" and (not cutoff_ym or ym < cutoff_ym):
                    m[ym] = (key, sz)
            out[s] = m
        return out

    h1_ym_map = listing_to_ym_map(h1_listing)
    fr_ym_map = listing_to_ym_map(fr_listing)
    mk_ym_map = listing_to_ym_map(mk_listing)
    pm_ym_map = listing_to_ym_map(pm_listing)
    m1_ym_map = listing_to_ym_map(m1_listing)

    # Collect 1h keys to download:
    # (a) ALL (sym, ym) in top30_pairs
    # (b) ALL months <= 2026-11 for every symbol in delisted_cohort
    h1_keys_to_dl: list[str] = []
    for s, ym in top30_pairs:
        if ym in h1_ym_map.get(s, {}):
            h1_keys_to_dl.append(h1_ym_map[s][ym][0])
    for s in delisted_cohort:
        for ym, (key, _sz) in h1_ym_map.get(s, {}).items():
            h1_keys_to_dl.append(key)

    h1_paths = batch_download(h1_keys_to_dl, "klines/1h (top30 + delisted)")

    # Parse 1h metadata for top-30 pairs & aggregate monthly stats
    h1_schema_stats = {
        "files_parsed": 0, "files_error": 0, "header_true": 0, "header_false": 0,
        "ts_us_files": 0, "ts_ms_files": 0, "malformed_rows": 0, "neg_values": 0,
        "duplicate_rows": 0, "non_monotonic_rows": 0, "col_counts": Counter(),
        "us_first_month": None, "header_first_month": None,
        "slice_counts": {sl: {"present": 0, "missing": 0, "frozen": 0, "vol_zero": 0, "expected": 0}
                         for sl in ["Pre-training", "Gap1", "Selection", "Gap2", "Final"]},
        "total_top30_pairs": len(top30_pairs),
        "top30_h1_files_present": 0,
        "top30_h1_files_missing": 0,
        "max_contiguous_gap_hours_top30": 0,
        "worst_gap_example": "",
    }
    parsed_1h_cache: dict[str, dict[str, Any]] = {}

    def get_parsed_1h(key: str) -> dict[str, Any] | None:
        if key in parsed_1h_cache:
            return parsed_1h_cache[key]
        p = h1_paths.get(key)
        if p is None:
            return None
        res = parse_kline_zip_metadata(p)
        parsed_1h_cache[key] = res
        return res

    month_row_idx = {r["month"]: r for r in monthly_rows}
    for s, ym in sorted(top30_pairs):
        entry = h1_ym_map.get(s, {}).get(ym)
        # Check funding / mark / premium presence
        if ym in fr_ym_map.get(s, {}):
            month_row_idx[ym]["top30_funding_present"] += 1
        if ym in mk_ym_map.get(s, {}):
            month_row_idx[ym]["top30_mark1h_present"] += 1
        if ym in pm_ym_map.get(s, {}):
            month_row_idx[ym]["top30_prem1h_present"] += 1

        if entry is None:
            h1_schema_stats["top30_h1_files_missing"] += 1
            continue
        key, _sz = entry
        res = get_parsed_1h(key)
        if res is None or res["error"]:
            h1_schema_stats["files_error"] += 1
            continue
        h1_schema_stats["top30_h1_files_present"] += 1
        h1_schema_stats["files_parsed"] += 1
        if res["has_header"]:
            h1_schema_stats["header_true"] += 1
            if h1_schema_stats["header_first_month"] is None or ym < h1_schema_stats["header_first_month"]:
                h1_schema_stats["header_first_month"] = ym
        else:
            h1_schema_stats["header_false"] += 1
        if "us" in res["ts_units"]:
            h1_schema_stats["ts_us_files"] += 1
            if h1_schema_stats["us_first_month"] is None or ym < h1_schema_stats["us_first_month"]:
                h1_schema_stats["us_first_month"] = ym
        if "ms" in res["ts_units"]:
            h1_schema_stats["ts_ms_files"] += 1
        h1_schema_stats["malformed_rows"] += res["malformed"]
        h1_schema_stats["neg_values"] += res["neg_values"]
        h1_schema_stats["non_monotonic_rows"] += res["non_monotonic"]
        for cc in res["col_counts"]:
            h1_schema_stats["col_counts"][str(cc)] += 1

        # Deduplicate inside month
        row_map: dict[int, tuple[bool, bool]] = {}
        dups = 0
        for ts, vgt, frz in zip(res["ts"], res["vol_gt0"], res["frozen"]):
            if ts in row_map:
                dups += 1
            else:
                row_map[ts] = (vgt, frz)
        h1_schema_stats["duplicate_rows"] += dups

        m_s = int(month_start_dt(ym).timestamp() * 1000)
        m_e = int((month_end_excl_dt(ym) - timedelta(hours=1)).timestamp() * 1000)
        # Bound by symbol's active span using daily bounds (last_active_1d day covers +23h)
        fa_d = sym_first_active_ms.get(s, m_s)
        la_d_end = sym_last_active_ms.get(s, m_e) + 23 * 3_600_000
        active_s = max(m_s, fa_d)
        active_e = min(m_e, la_d_end)
        ts_sorted = sorted(row_map.keys())
        # Refine exact active bounds inside this month if symbol starts/ends here
        if fa_d >= m_s:
            active_in_m = [t for t in ts_sorted if row_map[t][0]]
            if active_in_m:
                active_s = active_in_m[0]
        if sym_last_active_ms.get(s, m_e) <= m_e:
            active_in_m = [t for t in ts_sorted if row_map[t][0]]
            if active_in_m:
                active_e = active_in_m[-1]

        exp, miss, mgap = analyze_1h_continuity(ts_sorted, active_s, active_e)
        if miss > 0:
            month_row_idx[ym]["gap_count_1h"] += 1
            month_row_idx[ym]["missing_hours_1h"] += miss
        if mgap > h1_schema_stats["max_contiguous_gap_hours_top30"]:
            h1_schema_stats["max_contiguous_gap_hours_top30"] = mgap
            h1_schema_stats["worst_gap_example"] = f"{s} {ym} ({mgap}h)"

        # Count slice-level & frozen positions
        present_set = set(ts_sorted)
        step = 3_600_000
        t_cur = ((active_s + step - 1) // step) * step if active_s % step != 0 else active_s
        while t_cur <= active_e:
            sl = ts_slice_label(t_cur)
            h1_schema_stats["slice_counts"][sl]["expected"] += 1
            if t_cur in present_set:
                h1_schema_stats["slice_counts"][sl]["present"] += 1
                vgt, frz = row_map[t_cur]
                if not vgt:
                    h1_schema_stats["slice_counts"][sl]["vol_zero"] += 1
                if frz:
                    h1_schema_stats["slice_counts"][sl]["frozen"] += 1
                    month_row_idx[ym]["mid_life_frozen_1h"] += 1
            else:
                h1_schema_stats["slice_counts"][sl]["missing"] += 1
            t_cur += step

        # Post-delist frozen candles in this month
        for t in ts_sorted:
            if t > active_e and row_map[t][1]:
                month_row_idx[ym]["post_delist_frozen_1h"] += 1

    h1_schema_stats["col_counts"] = dict(h1_schema_stats["col_counts"])

    # Audit full 1h histories for delisted cohort
    print("  Building delisted_frozen_audit.parquet...")
    delisted_audit_rows: list[dict[str, Any]] = []
    for s in delisted_cohort:
        ym_dict = h1_ym_map.get(s, {})
        all_rows: dict[int, tuple[bool, bool]] = {}
        dups = 0
        malformed = 0
        non_mono = 0
        first_file_m = min(ym_dict.keys()) if ym_dict else ""
        last_file_m = max(ym_dict.keys()) if ym_dict else ""
        for ym in sorted(ym_dict.keys()):
            key, _sz = ym_dict[ym]
            res = get_parsed_1h(key)
            if res is None or res["error"]:
                continue
            malformed += res["malformed"]
            non_mono += res["non_monotonic"]
            for ts, vgt, frz in zip(res["ts"], res["vol_gt0"], res["frozen"]):
                if ts in all_rows:
                    dups += 1
                else:
                    all_rows[ts] = (vgt, frz)

        ts_sorted = sorted(all_rows.keys())
        active_ts = [t for t in ts_sorted if all_rows[t][0]]
        first_act = active_ts[0] if active_ts else None
        last_act = active_ts[-1] if active_ts else None

        pre_frz = 0
        mid_v0 = 0
        mid_frz = 0
        post_frz = 0
        mid_miss = 0
        max_mid_gap = 0
        post_miss = 0
        if first_act is not None and last_act is not None:
            for t in ts_sorted:
                vgt, frz = all_rows[t]
                if t < first_act:
                    if frz:
                        pre_frz += 1
                elif t <= last_act:
                    if not vgt:
                        mid_v0 += 1
                    if frz:
                        mid_frz += 1
                else:
                    if frz:
                        post_frz += 1
            _, mid_miss, max_mid_gap = analyze_1h_continuity(ts_sorted, first_act, last_act)
            if ts_sorted and ts_sorted[-1] > last_act:
                _, post_miss, _ = analyze_1h_continuity(ts_sorted, last_act + 3_600_000, ts_sorted[-1])

        fr_ms = sorted(fr_ym_map.get(s, {}).keys())
        mk_ms = sorted(mk_ym_map.get(s, {}).keys())
        pm_ms = sorted(pm_ym_map.get(s, {}).keys())
        m1_ms = sorted(m1_ym_map.get(s, {}).keys())
        last_act_ym = datetime.fromtimestamp(last_act / 1000.0, tz=timezone.utc).strftime("%Y-%m") if last_act else ""
        fr_last = fr_ms[-1] if fr_ms else ""
        mk_last = mk_ms[-1] if mk_ms else ""
        pm_last = pm_ms[-1] if pm_ms else ""
        m1_last = m1_ms[-1] if m1_ms else ""

        status = sym_status_label(s)
        delisted_audit_rows.append({
            "symbol": s,
            "status": status,
            "first_file_month": first_file_m,
            "last_file_month": last_file_m,
            "n_1h_files": len(ym_dict),
            "first_active_1h": ms_to_iso(first_act),
            "last_nonzero_vol_1h": ms_to_iso(last_act),
            "last_active_month": last_act_ym,
            "last_1h_file_desync_months": ym_diff(last_act_ym, last_file_m) if (last_act_ym and last_file_m) else "",
            "pre_launch_frozen_hours": pre_frz,
            "mid_life_zero_vol_hours": mid_v0,
            "mid_life_frozen_hours": mid_frz,
            "mid_life_missing_hours": mid_miss,
            "mid_life_max_gap_hours": max_mid_gap,
            "post_delist_frozen_hours": post_frz,
            "post_delist_missing_hours": post_miss,
            "duplicate_1h_rows": dups,
            "non_monotonic_1h_rows": non_mono,
            "malformed_1h_rows": malformed,
            "funding_first_month": fr_ms[0] if fr_ms else "",
            "funding_last_month": fr_last,
            "funding_desync_months": ym_diff(last_act_ym, fr_last) if (last_act_ym and fr_last) else "",
            "mark_1h_first_month": mk_ms[0] if mk_ms else "",
            "mark_1h_last_month": mk_last,
            "mark_1h_desync_months": ym_diff(last_act_ym, mk_last) if (last_act_ym and mk_last) else "",
            "premium_1h_first_month": pm_ms[0] if pm_ms else "",
            "premium_1h_last_month": pm_last,
            "klines_1m_last_month": (
                "NOT_QUERIED" if s not in m1_listing
                else (m1_last if m1_ms else "ABSENT")
            ),
        })

    # Write delisted_frozen_audit.parquet
    del_pq = PHASE0_DIR / "delisted_frozen_audit.parquet"
    pd.DataFrame(delisted_audit_rows).to_parquet(del_pq, index=False)

    # -----------------------------------------------------------------------
    # 6. Funding Rate & Interval Audit (TIMESTAMPS & INTERVAL COLUMN ONLY)
    # -----------------------------------------------------------------------
    print("\n[6/7] Auditing fundingRate timestamps & intervals (ignoring last_funding_rate)...")
    fr_keys_to_dl: list[str] = []
    # Download ALL fundingRate files for top-30 pairs + all months for anchors + delisted cohort
    for s, ym in top30_pairs:
        if ym in fr_ym_map.get(s, {}):
            fr_keys_to_dl.append(fr_ym_map[s][ym][0])
    for s in set(ANCHORS) | set(delisted_cohort):
        for ym, (key, _sz) in fr_ym_map.get(s, {}).items():
            fr_keys_to_dl.append(key)

    fr_paths = batch_download(fr_keys_to_dl, "fundingRate (top30 + anchors + delisted)")

    # Parse per-symbol funding metadata
    fr_sym_ts: dict[str, list[tuple[int, int | None]]] = defaultdict(list)
    fr_sym_meta: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "files_parsed": 0, "files_error": 0, "header_true": 0, "header_false": 0,
        "ts_us_files": 0, "ts_ms_files": 0, "malformed": 0, "non_mono": 0, "col_counts": set(),
    })
    fr_global = {
        "files_parsed": 0, "files_error": 0, "header_true": 0, "header_false": 0,
        "ts_us_files": 0, "ts_ms_files": 0, "malformed_rows": 0, "non_monotonic_rows": 0,
        "total_unique_timestamps": 0, "duplicate_timestamps": 0,
        "off_boundary_count": 0, "jitter_le_1000ms_count": 0, "jitter_gt_1000ms_count": 0,
        "max_jitter_ms": 0, "interval_counts": Counter(), "csv_col_mismatch_count": 0,
        "sample_header_cols": [],
    }

    parsed_fr_cache: dict[str, dict[str, Any]] = {}
    fr_dl_set = set(fr_keys_to_dl)
    for s in audit_syms_union:
        for ym, (key, _sz) in sorted(fr_ym_map.get(s, {}).items()):
            if key not in fr_dl_set:
                continue
            p = fr_paths.get(key)
            if p is None:
                continue
            if key not in parsed_fr_cache:
                parsed_fr_cache[key] = parse_funding_zip_metadata(p)
            res = parsed_fr_cache[key]
            sm = fr_sym_meta[s]
            if res["error"]:
                sm["files_error"] += 1
                fr_global["files_error"] += 1
                continue
            sm["files_parsed"] += 1
            fr_global["files_parsed"] += 1
            if res["has_header"]:
                sm["header_true"] += 1
                fr_global["header_true"] += 1
                if not fr_global["sample_header_cols"] and res["header_cols"]:
                    fr_global["sample_header_cols"] = res["header_cols"]
            else:
                sm["header_false"] += 1
                fr_global["header_false"] += 1
            if "us" in res["ts_units"]:
                sm["ts_us_files"] += 1
                fr_global["ts_us_files"] += 1
            if "ms" in res["ts_units"]:
                sm["ts_ms_files"] += 1
                fr_global["ts_ms_files"] += 1
            sm["malformed"] += res["malformed"]
            sm["non_mono"] += res["non_monotonic"]
            fr_global["malformed_rows"] += res["malformed"]
            fr_global["non_monotonic_rows"] += res["non_monotonic"]
            for cc in res["col_counts"]:
                sm["col_counts"].add(cc)
            for ts, iv in zip(res["ts"], res["csv_intervals"]):
                fr_sym_ts[s].append((ts, iv))

    # Build funding_interval_audit.parquet
    fr_rows: list[dict[str, Any]] = []
    for s in sorted(fr_sym_ts.keys()):
        raw = fr_sym_ts[s]
        by_ts: dict[int, int | None] = {}
        dups = 0
        for ts, iv in raw:
            if ts in by_ts:
                dups += 1
            else:
                by_ts[ts] = iv
        ts_sorted = sorted(by_ts.keys())
        fr_global["total_unique_timestamps"] += len(ts_sorted)
        fr_global["duplicate_timestamps"] += dups

        off_b = 0
        jit_le = 0
        jit_gt = 0
        max_jit = 0
        for ts in ts_sorted:
            rem = ts % 3_600_000
            jit = min(rem, 3_600_000 - rem)
            if jit > 0:
                off_b += 1
                if jit <= 1000:
                    jit_le += 1
                else:
                    jit_gt += 1
                if jit > max_jit:
                    max_jit = jit
        fr_global["off_boundary_count"] += off_b
        fr_global["jitter_le_1000ms_count"] += jit_le
        fr_global["jitter_gt_1000ms_count"] += jit_gt
        if max_jit > fr_global["max_jitter_ms"]:
            fr_global["max_jitter_ms"] = max_jit

        iv_counts: Counter[str] = Counter()
        mismatch = 0
        prev_iv: int | None = None
        iv_changes = 0
        for i in range(1, len(ts_sorted)):
            dt_h_raw = (ts_sorted[i] - ts_sorted[i - 1]) / 3_600_000.0
            dt_h = round(dt_h_raw)
            if dt_h in (1, 2, 4, 8):
                lbl = f"{dt_h}h"
            elif dt_h > 24:
                lbl = "gap_gt_24h"
            else:
                lbl = "other"
            iv_counts[lbl] += 1
            fr_global["interval_counts"][lbl] += 1
            if dt_h in (1, 2, 4, 8):
                if prev_iv is not None and dt_h != prev_iv:
                    iv_changes += 1
                prev_iv = dt_h
            csv_iv = by_ts[ts_sorted[i]]
            if csv_iv is not None and dt_h <= 24 and csv_iv != dt_h:
                mismatch += 1
                fr_global["csv_col_mismatch_count"] += 1

        fr_ms = sorted(fr_ym_map.get(s, {}).keys())
        mk_ms = sorted(mk_ym_map.get(s, {}).keys())
        pm_ms = sorted(pm_ym_map.get(s, {}).keys())
        la_ms = sym_last_active_ms.get(s)
        la_ym = datetime.fromtimestamp(la_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m") if la_ms else ""
        sm = fr_sym_meta[s]
        live_iv = (
            "COLLISION_LIVE_TRADIFI"
            if s in tradifi_collision_cutoff_ym
            else (fi_map[s].get("fundingIntervalHours", "") if s in fi_map else "NOT_IN_LIVE")
        )
        fr_rows.append({
            "symbol": s,
            "in_top30_union": s in top30_syms_union,
            "in_delisted_cohort": s in delisted_cohort,
            "status": sym_status_label(s),
            "live_funding_interval_hours": live_iv,
            "files_parsed": sm["files_parsed"],
            "unique_calc_times": len(ts_sorted),
            "duplicate_calc_times": dups,
            "off_boundary_count": off_b,
            "max_jitter_ms": max_jit,
            "n_1h": iv_counts["1h"],
            "n_2h": iv_counts["2h"],
            "n_4h": iv_counts["4h"],
            "n_8h": iv_counts["8h"],
            "n_other": iv_counts["other"],
            "n_gap_gt_24h": iv_counts["gap_gt_24h"],
            "interval_changes": iv_changes,
            "csv_col_mismatch": mismatch,
            "has_header_files": sm["header_true"],
            "no_header_files": sm["header_false"],
            "ts_us_files": sm["ts_us_files"],
            "funding_first_month": fr_ms[0] if fr_ms else "",
            "funding_last_month": fr_ms[-1] if fr_ms else "",
            "mark_1h_last_month": mk_ms[-1] if mk_ms else "",
            "premium_1h_last_month": pm_ms[-1] if pm_ms else "",
            "last_active_month": la_ym,
            "funding_desync_months": ym_diff(la_ym, fr_ms[-1]) if (la_ym and fr_ms) else "",
            "mark_desync_months": ym_diff(la_ym, mk_ms[-1]) if (la_ym and mk_ms) else "",
        })

    fr_global["interval_counts"] = dict(fr_global["interval_counts"])
    fr_pq = PHASE0_DIR / "funding_interval_audit.parquet"
    pd.DataFrame(fr_rows).to_parquet(fr_pq, index=False)

    # Write monthly_census.parquet
    mc_pq = PHASE0_DIR / "monthly_census.parquet"
    pd.DataFrame(monthly_rows).to_parquet(mc_pq, index=False)

    # -----------------------------------------------------------------------
    # 7. Open Interest (daily/metrics/) Coverage Audit for >= 30 symbol cohort
    # -----------------------------------------------------------------------
    print("\n[7/7] Auditing Open Interest (daily/metrics/) coverage for pre-registered cohort...")
    # Group 4: top 5 newly-listed TRADING perpetuals in 2026-11 top-30 (not in anchors/early majors)
    nov26_top30 = monthly_top30["2026-11"]
    excluded_g4 = set(ANCHORS) | set(EARLY_2021_MAJORS)
    g4_candidates = [
        s for s in nov26_top30
        if s not in excluded_g4 and s in buckets["PERP_TRADING"]
    ]
    # Sort descending by first_active_ms (most recently listed among 2026-11 top-30)
    g4_recent = sorted(g4_candidates, key=lambda s: (-sym_first_active_ms.get(s, 0), s))[:5]

    oi_cohort_meta: list[tuple[str, str]] = []
    seen_oi: set[str] = set()
    for grp, syms in [
        ("anchor", ANCHORS),
        ("early_2021_major", EARLY_2021_MAJORS),
        ("delisted_settled", delisted_cohort[:13]),
        ("recent_2026_11_top30", g4_recent),
    ]:
        for s in syms:
            if s not in seen_oi:
                seen_oi.add(s)
                oi_cohort_meta.append((grp, s))
    print(f"  OI cohort size: {len(oi_cohort_meta)} (recent top-30: {g4_recent})")

    oi_listing = batch_list_objects(
        {s: f"data/futures/um/daily/metrics/{s}/" for _, s in oi_cohort_meta},
        LISTING_CACHE_DIR / "daily_metrics_cohort_objects.json",
    )

    # Audit OI dates strictly pre-TradFi onboardDate for any collision ticker
    def oi_date_allowed(sym: str, dt_str: str | None) -> bool:
        if not dt_str or dt_str > "2026-11-30":
            return False
        ob_ms = tradifi_collision_onboard_ms.get(sym)
        if ob_ms is not None:
            ob_date = datetime.fromtimestamp(ob_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            if dt_str >= ob_date:
                return False
        return True

    # Spot-check 2 zips per symbol (earliest + latest allowed <= 2026-11-30) for duplicates/schema
    oi_sample_keys: dict[str, tuple[str | None, str | None]] = {}
    oi_dl_keys: list[str] = []
    for _, s in oi_cohort_meta:
        objs = sorted(
            [(k, sz) for k, sz in oi_listing.get(s, []) if oi_date_allowed(s, extract_date_from_key(k))],
            key=lambda x: x[0],
        )
        if not objs:
            oi_sample_keys[s] = (None, None)
            continue
        k_early = objs[0][0]
        k_late = objs[-1][0]
        oi_sample_keys[s] = (k_early, k_late if k_late != k_early else None)
        oi_dl_keys.append(k_early)
        if k_late != k_early:
            oi_dl_keys.append(k_late)

    oi_paths = batch_download(oi_dl_keys, "daily/metrics sample zips")

    oi_rows: list[dict[str, Any]] = []
    for grp, s in oi_cohort_meta:
        objs = sorted(
            [(extract_date_from_key(k), k, sz) for k, sz in oi_listing.get(s, [])
             if oi_date_allowed(s, extract_date_from_key(k))],
            key=lambda x: x[0],
        )
        earliest = objs[0][0] if objs else ""
        latest = objs[-1][0] if objs else ""
        n_files = len(objs)
        expected_days = 0
        missing_days = 0
        gap_from_2021 = ""
        pct_pretrain_missing = ""
        sz_min = sz_med = sz_max = ""
        if earliest and latest:
            d0 = datetime.strptime(earliest, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            d1 = datetime.strptime(latest, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            expected_days = (d1 - d0).days + 1
            missing_days = expected_days - n_files
            gap_d = max(0, (d0 - PRETRAIN_START).days)
            gap_from_2021 = gap_d
            # Pre-training is 648 days (2021-01-01 .. 2022-10-10)
            pretrain_end = datetime(2022, 10, 10, tzinfo=timezone.utc)
            missing_pt = max(0, min((d0 - PRETRAIN_START).days, 648))
            pct_pretrain_missing = round(100.0 * missing_pt / 648.0, 2)
            sizes = [x[2] for x in objs]
            sz_min = int(min(sizes))
            sz_med = int(np.median(sizes))
            sz_max = int(max(sizes))

        k_early, k_late = oi_sample_keys[s]
        e_meta = parse_metrics_zip_metadata(oi_paths[k_early]) if (k_early and oi_paths.get(k_early)) else {}
        l_meta = parse_metrics_zip_metadata(oi_paths[k_late]) if (k_late and oi_paths.get(k_late)) else {}
        oi_rows.append({
            "cohort_group": grp,
            "symbol": s,
            "status": sym_status_label(s),
            "earliest_metrics_date": earliest,
            "latest_metrics_date_le_2026_11": latest,
            "n_daily_zips": n_files,
            "expected_days_in_span": expected_days,
            "missing_days_in_span": missing_days,
            "gap_days_from_2021_01_01": gap_from_2021,
            "pct_pretrain_missing": pct_pretrain_missing,
            "size_bytes_min": sz_min,
            "size_bytes_median": sz_med,
            "size_bytes_max": sz_max,
            "early_sample_rows": e_meta.get("rows", ""),
            "early_sample_unique_ts": e_meta.get("unique_ts", ""),
            "early_sample_dup_ts": e_meta.get("duplicate_ts", ""),
            "early_sample_has_header": e_meta.get("has_header", ""),
            "late_sample_rows": l_meta.get("rows", ""),
            "late_sample_unique_ts": l_meta.get("unique_ts", ""),
            "late_sample_dup_ts": l_meta.get("duplicate_ts", ""),
            "late_sample_has_header": l_meta.get("has_header", ""),
        })

    oi_pq = PHASE0_DIR / "oi_coverage.parquet"
    pd.DataFrame(oi_rows).to_parquet(oi_pq, index=False)

    # -----------------------------------------------------------------------
    # Write s3_manifest.json
    # -----------------------------------------------------------------------
    top30_fr_cov = sum(r["top30_funding_present"] for r in monthly_rows)
    top30_mk_cov = sum(r["top30_mark1h_present"] for r in monthly_rows)
    top30_pm_cov = sum(r["top30_prem1h_present"] for r in monthly_rows)
    tot_top30_slots = sum(r["top_n_used"] for r in monthly_rows)

    m1_summary = {
        s: {
            "n_files": len(m1_ym_map.get(s, {})),
            "first_month": min(m1_ym_map[s].keys()) if m1_ym_map.get(s) else "",
            "last_month": max(m1_ym_map[s].keys()) if m1_ym_map.get(s) else "",
        }
        for s in m1_sample_syms
    }

    # Enrich collision metadata with active bounds & Top-30 appearances (metadata only)
    for sym, info in tradifi_collision_info.items():
        info["first_active_1d_utc"] = ms_to_iso(sym_first_active_ms.get(sym))
        info["last_active_1d_pre_tradifi_utc"] = ms_to_iso(sym_last_active_ms.get(sym))
        info["top30_months"] = [ym for ym in MONTHS_71 if sym in monthly_top30[ym]]

    settled_renames = sorted(s for s in buckets["EXCLUDED_NON_USDT"] if "SETTLED" in s.upper())

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "research/phase0/run_census.py",
        "seal_attestation": {
            "seal_boundary_utc": GAP2_START.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zero_sealed_prices_or_returns_computed": True,
            "zero_last_funding_rate_values_read": True,
            "zero_oi_values_read": True,
            "metadata_only_fields_parsed": [
                "klines: open_time, bool(O==H==L==C), volume>0, quote_volume (for trailing 30d top-30 ranking only), trades",
                "fundingRate: calc_time, funding_interval_hours (last_funding_rate skipped)",
                "daily/metrics: S3 object dates, byte sizes, create_time row/dup counts (OI values skipped)",
            ],
        },
        "window": {
            "start_utc": WINDOW_START.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_excl_utc": WINDOW_END_EXCL.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "complete_months": len(MONTHS_71),
            "latest_complete_month_confirmed": latest_complete_month,
            "partial_2026_12_present_in_s3": has_2026_12,
            "partial_2026_12_symbol_count": len(d1_sym_2026_12),
            "earliest_1d_month_seen": min(all_d1_months) if all_d1_months else "",
            "latest_1d_month_seen": max(all_d1_months) if all_d1_months else "",
        },
        "splits_locked_utc": {
            "pretrain": ["2021-01-01 00:00", "2022-10-10 23:00", 648, 15552],
            "gap1": ["2022-10-11 00:00", "2022-10-11 23:00", 1, 24],
            "selection": ["2022-10-12 00:00", "2023-12-17 23:00", 432, 10368],
            "gap2": ["2023-12-18 00:00", "2023-12-18 23:00", 1, 24],
            "final_sealed": ["2023-12-19 00:00", "2026-11-30 23:00", 1078, 25872],
        },
        "s3_prefix_counts": {
            "total_klines_prefixes": len(s3_prefixes),
            "by_bucket": {k: len(v) for k, v in sorted(buckets.items())},
            "candidate_usdt_perps_total": len(candidate_perps),
            "candidate_with_1d_data_le_2026_11": len(sym_daily),
            "candidate_zero_1d_data_le_2026_11": zero_d1_syms,
        },
        "symbol_buckets": {k: v for k, v in sorted(buckets.items())},
        "tradifi_ticker_collisions": [tradifi_collision_info[s] for s in sorted(tradifi_collision_info)],
        "excluded_non_usdt_settled_renames": {
            "count": len(settled_renames),
            "symbols": settled_renames,
        },
        "live_funding_info_summary": {
            "total_entries": len(funding_info),
            "interval_distribution_by_bucket": fi_dist_by_bucket,
        },
        "d1_schema_stats": d1_schema_stats,
        "h1_top30_schema_stats": h1_schema_stats,
        "top30_cross_dataset_coverage": {
            "total_top30_sym_months": tot_top30_slots,
            "total_top30_plus_anchor_pairs": len(top30_pairs),
            "fundingRate_present": top30_fr_cov,
            "fundingRate_pct": round(100.0 * top30_fr_cov / len(top30_pairs), 3) if top30_pairs else 0.0,
            "markPriceKlines_1h_present": top30_mk_cov,
            "markPriceKlines_1h_pct": round(100.0 * top30_mk_cov / len(top30_pairs), 3) if top30_pairs else 0.0,
            "premiumIndexKlines_1h_present": top30_pm_cov,
            "premiumIndexKlines_1h_pct": round(100.0 * top30_pm_cov / len(top30_pairs), 3) if top30_pairs else 0.0,
        },
        "funding_rate_audit_global": fr_global,
        "klines_1m_sample_availability": m1_summary,
        "delisted_cohort": delisted_cohort,
        "oi_cohort_size": len(oi_cohort_meta),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    (PHASE0_DIR / "s3_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print(f"Elapsed: {time.time() - t_start:.1f}s")
    print(f"Wrote: s3_manifest.json, monthly_census.parquet, delisted_frozen_audit.parquet, funding_interval_audit.parquet, oi_coverage.parquet")
    print(f"Top-30 1h files: {h1_schema_stats['top30_h1_files_present']}/{h1_schema_stats['total_top30_pairs']} present")
    print(f"Top-30 cross-dataset: funding={top30_fr_cov}/{len(top30_pairs)}, mark1h={top30_mk_cov}/{len(top30_pairs)}, prem1h={top30_pm_cov}/{len(top30_pairs)}")
    print(f"Funding jitter: off_boundary={fr_global['off_boundary_count']}, <=1000ms={fr_global['jitter_le_1000ms_count']}, max={fr_global['max_jitter_ms']}ms")
    print(f"Funding intervals: {fr_global['interval_counts']}")


if __name__ == "__main__":
    main()
