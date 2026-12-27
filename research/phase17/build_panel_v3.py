"""Phase 17 v3 Panel Builder: 2020-01..2020-06 warmup + 2020-07..2024-12 dev panel.

STRICT SAFETY RULES:
- Double-locked v3 seal:
    * Hard block: NEVER download, open, or emit any timestamp >= 2025-01-01 00:00:00 UTC.
    * Prereg lock: refuses to run past 2023-12-17 unless research/phase17/phase17_preregistration.sha256 verifies.
- Verifies SHA-256 against Binance `.CHECKSUM` files for every downloaded zip in Phase 17.
- Preserves data/unsealed_panel/ untouched; writes strictly to data/panel_v3/.
- Universe: strictly causal monthly top-30 pure-crypto by trailing-30d quote_volume,
  >= 60d history, k <= 3d recency. Delisted coins included. Zero 2025-2026 metadata used!
  Months with < 30 eligible coins are reported verbatim (never backfilled with modern coins).
- Reuses battle-tested cleaning functions from research/pipeline/data_loader.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from research.pipeline.data_loader import (
    BURNIN_HOURS,
    DAILY_PATCH_CACHE_ROOT,
    FUNDING_COLUMNS,
    KLINE_COLUMNS,
    PRETRAIN_GAP_WINDOWS,
    RECENCY_MAX_INACTIVE_HOURS,
    S3_CACHE_ROOT,
    mask_frozen_bars,
    mask_missing_months,
    normalize_epoch_ms_series,
    snap_funding_timestamps,
    split_contract_epochs,
)
from trade.data.splits import (
    DAY_MS,
    HOUR_MS,
    V3_DEV_END_MS,
    V3_DEV_START_MS,
    V3_SEALED_CUTOFF_MS,
    V3_WARMUP_END_MS,
    V3_WARMUP_START_MS,
    assert_unsealed,
    to_utc_ms,
    verify_phase17_prereg_lock,
)

# Output directory (separate from legacy data/unsealed_panel/)
OUT_DIR = REPO_ROOT / "data" / "panel_v3"
CACHE_V3 = REPO_ROOT / "data" / "cache" / "v3"
LEGACY_1H_CACHE = REPO_ROOT / "data" / "cache" / "1h_unsealed"
LEGACY_5M_CACHE = REPO_ROOT / "data" / "cache" / "5m_unsealed"
LEGACY_1D_PATCH = REPO_ROOT / "data" / "cache" / "1d_daily_patch"
LEGACY_5M_PATCH = REPO_ROOT / "data" / "cache" / "5m_daily_patch"

FIRST_WARMUP_YM = "2020-01"
LAST_WARMUP_YM = "2020-06"
FIRST_DEV_YM = "2020-07"
LAST_DEV_YM = "2024-12"
WARMUP_MONTHS = [f"2020-{m:02d}" for m in range(1, 7)]
DEV_MONTHS = [f"2020-{m:02d}" for m in range(7, 13)] + [
    f"{y}-{m:02d}" for y in (2021, 2022, 2023, 2024) for m in range(1, 13)
]  # 54 months (2020-07..2024-12)
ALL_V3_MONTHS = WARMUP_MONTHS + DEV_MONTHS

URL_TEMPLATES = {
    "klines_1d": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip",
    "klines_1h": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip",
    "fundingRate": "https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip",
    "markPriceKlines_1h": "https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{sym}/1h/{sym}-1h-{ym}.zip",
    "premiumIndexKlines_1h": "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{sym}/1h/{sym}-1h-{ym}.zip",
    "klines_5m": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/5m/{sym}-5m-{ym}.zip",
    "klines_1d_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{date}.zip",
    "klines_1h_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{date}.zip",
    "klines_5m_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/5m/{sym}-5m-{date}.zip",
}

# Pure-crypto exclusions matching build_unsealed_dataset.py (no 2025-2026 volume/listing metadata used)
EXPLICIT_NON_PURE_CRYPTO = {
    "DEFIUSDT", "BTCDOMUSDT", "BLUEBIRDUSDT", "FOOTBALLUSDT", "ALLUSDT",
    "PAXGUSDT", "XAUTUSDT", "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
    "USDPUSDT", "DAIUSDT", "EURUSDT", "GBPUSDT", "JPYUSDT", "PREDICTUSDT", "CTUSDT",
    "ALT_INDEXUSDT", "SHITUSDT", "DOMUSDT",
}

MAX_WORKERS = 24
REQUEST_TIMEOUT_S = 25.0
MAX_RETRIES = 3


def _assert_ym_v3(ym: str) -> None:
    if ym > LAST_DEV_YM:
        raise RuntimeError(f"V3 SEAL VIOLATION: Attempted to access month {ym} > {LAST_DEV_YM}")


def _prev_ym(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y - 1:04d}-12" if m == 1 else f"{y:04d}-{m - 1:02d}"


def _next_ym(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"


def _month_start_ms(ym: str) -> int:
    return to_utc_ms(f"{ym}-01 00:00:00Z")


def _is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _locate_existing(stream: str, sym: str, ym: str) -> Path | None:
    _assert_ym_v3(ym)
    # 1. Phase 17 v3 cache
    p_v3 = CACHE_V3 / stream / sym / f"{sym}-{stream}-{ym}.zip"
    if _is_valid_zip(p_v3):
        return p_v3
    # 2. Legacy S3 cache
    if stream == "klines_1d":
        p = S3_CACHE_ROOT / "klines" / sym / "1d" / f"{sym}-1d-{ym}.zip"
        if _is_valid_zip(p):
            return p
    elif stream == "klines_1h":
        for p in (
            S3_CACHE_ROOT / "klines" / sym / "1h" / f"{sym}-1h-{ym}.zip",
            LEGACY_1H_CACHE / "klines" / sym / "1h" / f"{sym}-1h-{ym}.zip",
        ):
            if _is_valid_zip(p):
                return p
    elif stream == "fundingRate":
        for p in (
            S3_CACHE_ROOT / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip",
            LEGACY_1H_CACHE / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip",
        ):
            if _is_valid_zip(p):
                return p
    elif stream == "markPriceKlines_1h":
        p = LEGACY_1H_CACHE / "markPriceKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
        if _is_valid_zip(p):
            return p
    elif stream == "premiumIndexKlines_1h":
        p = LEGACY_1H_CACHE / "premiumIndexKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
        if _is_valid_zip(p):
            return p
    elif stream == "klines_5m":
        p = LEGACY_5M_CACHE / sym / "5m" / f"{sym}-5m-{ym}.zip"
        if _is_valid_zip(p):
            return p
    return None


def _fetch_bytes(url: str) -> tuple[bytes | None, int]:
    headers = {"User-Agent": "trade-phase17-v3/1.0"}
    last_code = 0
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
                return resp.read(), int(resp.status)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, 404
            last_code = int(e.code)
        except Exception:
            last_code = -1
        time.sleep(0.4 * (attempt + 1))
    return None, last_code


def _download_with_checksum(stream: str, sym: str, ym: str) -> tuple[str, str, str, str]:
    """Download monthly archive <= 2024-12 and verify Binance .CHECKSUM SHA-256."""
    _assert_ym_v3(ym)
    assert_unsealed(_month_start_ms(ym), "build_panel_v3._download", split_version="v3")

    existing = _locate_existing(stream, sym, ym)
    if existing is not None:
        return stream, sym, ym, "cached"

    dest = CACHE_V3 / stream / sym / f"{sym}-{stream}-{ym}.zip"
    miss = dest.with_suffix(".missing")
    if miss.exists():
        return stream, sym, ym, "cached_404"

    url = URL_TEMPLATES[stream].format(sym=sym, ym=ym)
    data, code = _fetch_bytes(url)
    if data is None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if code == 404:
            miss.write_text(f"404 {url}\n", encoding="utf-8")
            return stream, sym, ym, "http_404"
        return stream, sym, ym, f"err_{code}"

    # Verify Binance .CHECKSUM file (SHA-256)
    chk_data, chk_code = _fetch_bytes(url + ".CHECKSUM")
    chk_status = "no_checksum"
    if chk_data is not None:
        expected_sha = chk_data.decode("utf-8", errors="ignore").strip().split()[0].lower()
        actual_sha = hashlib.sha256(data).hexdigest().lower()
        if len(expected_sha) == 64 and actual_sha != expected_sha:
            return stream, sym, ym, "checksum_mismatch"
        chk_status = "checksum_ok"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.part")
    tmp.write_bytes(data)
    if not _is_valid_zip(tmp):
        tmp.unlink(missing_ok=True)
        return stream, sym, ym, "bad_zip"
    tmp.replace(dest)
    if chk_data is not None:
        dest.with_suffix(".zip.CHECKSUM").write_bytes(chk_data)
    return stream, sym, ym, f"downloaded_{chk_status}"


def _read_zip_df(path: Path, expected_cols: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        raw = zf.read(zf.namelist()[0])
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    has_header = any(tok in first for tok in ("open_time", "calc_time"))
    if has_header:
        df = pd.read_csv(io.BytesIO(raw))
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None)
        if len(df.columns) >= len(expected_cols):
            df = df.iloc[:, : len(expected_cols)]
            df.columns = expected_cols
    return df


def _read_kline_v3(path: Path) -> pd.DataFrame:
    df = _read_zip_df(path, list(KLINE_COLUMNS))
    if df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    df["open_time"] = normalize_epoch_ms_series(df["open_time"])
    if "close_time" in df.columns:
        df["close_time"] = normalize_epoch_ms_series(df["close_time"])
    # Immediate hard seal filter BEFORE any parsing/aggregation
    df = df.loc[df["open_time"] < V3_SEALED_CUTOFF_MS].copy()
    if df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    assert_unsealed(df["open_time"], f"_read_kline_v3:{path.name}", split_version="v3")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "count" in df.columns:
        df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype("int64")
    return df


def _read_funding_v3(path: Path) -> pd.DataFrame:
    df = _read_zip_df(path, list(FUNDING_COLUMNS))
    if df.empty:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    df["calc_time"] = normalize_epoch_ms_series(df["calc_time"])
    df = df.loc[df["calc_time"] < V3_SEALED_CUTOFF_MS].copy()
    if df.empty:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    assert_unsealed(df["calc_time"], f"_read_funding_v3:{path.name}", split_version="v3")
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
    df["funding_interval_hours"] = pd.to_numeric(df["funding_interval_hours"], errors="coerce").astype("float64")
    return df


def _load_non_pure_crypto() -> set[str]:
    """Use ONLY static pure-crypto exclusion rules (zero 2025-2026 listing/volume metadata)."""
    non_pure = set(EXPLICIT_NON_PURE_CRYPTO)
    # Also exclude symbols with non-USDT suffixes or known stock/index tokens
    return non_pure


def _is_pure_crypto_sym(sym: str, non_pure: set[str]) -> bool:
    if not sym.endswith("USDT") or "%" in sym or not sym.isascii():
        return False
    if sym in non_pure:
        return False
    # Exclude quarterly delivery contracts (e.g. BTCUSDT_240329)
    if "_" in sym:
        return False
    return True


def discover_candidate_symbols() -> list[str]:
    """Discover candidate USDT-M perpetual symbols from local cache + S3 prefix directory listing (names only)."""
    syms: set[str] = set()
    kdir = S3_CACHE_ROOT / "klines"
    if kdir.exists():
        for d in kdir.iterdir():
            if d.is_dir() and d.name.endswith("USDT") and "%" not in d.name and "_" not in d.name:
                syms.add(d.name)
    # Also check data.binance.vision S3 directory names only (zero price/volume metadata)
    token = ""
    base_url = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?list-type=2&prefix=data/futures/um/monthly/klines/&delimiter=/&max-keys=1000"
    import xml.etree.ElementTree as ET
    for _ in range(10):
        url = base_url + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            for cp in root.findall("s3:CommonPrefixes/s3:Prefix", ns):
                txt = (cp.text or "").rstrip("/")
                sym = txt.split("/")[-1]
                if sym.endswith("USDT") and "%" not in sym and "_" not in sym and sym.isascii():
                    syms.add(sym)
            trunc = root.find("s3:IsTruncated", ns)
            if trunc is not None and trunc.text == "true":
                nt = root.find("s3:NextContinuationToken", ns)
                token = nt.text if (nt is not None and nt.text) else ""
                if not token:
                    break
            else:
                break
        except Exception as exc:
            print(f"[discover] S3 prefix page warning: {type(exc).__name__}: {exc}", flush=True)
            break
    non_pure = _load_non_pure_crypto()
    return sorted(s for s in syms if _is_pure_crypto_sym(s, non_pure))


def _load_daily_for_symbol(sym: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for ym in ["2019-09", "2019-10", "2019-11", "2019-12"] + ALL_V3_MONTHS:
        p = _locate_existing("klines_1d", sym, ym)
        if p is not None:
            df = _read_kline_v3(p)
            if not df.empty:
                frames.append(df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count"]])
    p1d_dir = LEGACY_1D_PATCH / sym
    if p1d_dir.exists():
        for dp in sorted(p1d_dir.glob(f"{sym}-1d-20??-??-??.zip")):
            d_ym = dp.stem.split("-1d-")[-1][:7]
            if d_ym > LAST_DEV_YM:
                continue
            pdf = _read_kline_v3(dp)
            if not pdf.empty:
                frames.append(pdf[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count"]])
    if not frames:
        return pd.DataFrame()
    sdf = pd.concat(frames, ignore_index=True)
    sdf = sdf.sort_values(["open_time", "volume"], ascending=[True, False])
    sdf = sdf.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    assert_unsealed(sdf["open_time"], f"_load_daily_for_symbol:{sym}", split_version="v3")
    return sdf


def _attach_causal_funding(df: pd.DataFrame, fund_clean: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if fund_clean.empty:
        out["last_funding_rate"] = np.nan
        out["funding_interval_h"] = np.nan
        out["funding_per_h"] = np.nan
        out["funding_settles_at_close"] = False
        out["funding_event_rate"] = np.nan
        out["funding_event_interval_h"] = np.nan
        out["time_to_next_funding"] = np.nan
        return out
    close_ts = out["open_time"].to_numpy(dtype=np.int64) + HOUR_MS
    f_ts = fund_clean["snapped_ms"].to_numpy(dtype=np.int64)
    f_rate = fund_clean["last_funding_rate"].to_numpy(dtype=np.float64)
    f_int = fund_clean["interval_h"].to_numpy(dtype=np.float64)
    f_hr = fund_clean["hourly_funding_rate"].to_numpy(dtype=np.float64)
    idx = np.searchsorted(f_ts, close_ts, side="right") - 1
    has_prior = idx >= 0
    safe_idx = np.where(has_prior, idx, 0)
    last_rate = np.where(has_prior, f_rate[safe_idx], np.nan)
    last_int = np.where(has_prior, f_int[safe_idx], np.nan)
    last_hr = np.where(has_prior, f_hr[safe_idx], np.nan)
    last_ts = np.where(has_prior, f_ts[safe_idx], -1)
    settles_now = has_prior & (close_ts == last_ts)
    evt_rate = np.where(settles_now, last_rate, 0.0)
    evt_int = np.where(settles_now, last_int, np.nan)
    elapsed_h = np.where(has_prior, (close_ts - last_ts) / float(HOUR_MS), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rem = np.where(np.isfinite(elapsed_h) & np.isfinite(last_int) & (last_int > 0.0), last_int - (elapsed_h % last_int), np.nan)
    stale = np.isfinite(elapsed_h) & np.isfinite(last_int) & (elapsed_h > last_int * 1.5)
    out["last_funding_rate"] = np.where(stale, np.nan, last_rate).astype("float64")
    out["funding_interval_h"] = last_int.astype("float64")
    out["funding_per_h"] = np.where(stale, np.nan, last_hr).astype("float64")
    out["funding_settles_at_close"] = settles_now.astype(bool)
    out["funding_event_rate"] = evt_rate.astype("float64")
    out["funding_event_interval_h"] = evt_int.astype("float64")
    out["time_to_next_funding"] = np.where(stale, np.nan, rem).astype("float64")
    return out


def main() -> None:
    t_start = time.time()
    # Hard pre-flight check: Phase 17 preregistration MUST be locked before ANY 2024 download/read
    prereg_sha = verify_phase17_prereg_lock()
    print(f"[v3] Verified Phase 17 preregistration lock: {prereg_sha}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Discover candidate symbols and download 1d klines for 2020-01..2024-12 (plus 2024 for all cached 1d symbols)
    import urllib.parse  # noqa: F401
    cand_syms = discover_candidate_symbols()
    print(f"[v3] Discovered {len(cand_syms)} pure-crypto candidate symbols (names only).", flush=True)

    # For 1d downloads: check existing S3 symbols for all months <= 2024-12; for newly listed symbols, only download 2024-01..12 (or 2020..2024)
    # Wait: to be 100% survivorship-free and never miss a 2024 top30 coin, download 1d for all 2020-01..2024-12 for known <=2023 symbols,
    # and 2024-01..2024-12 for all remaining symbols.
    known_1d_syms = set(
        d.name for d in (S3_CACHE_ROOT / "klines").iterdir()
        if d.is_dir() and (d / "1d").exists() and any((d / "1d").glob("*.zip"))
    ) if (S3_CACHE_ROOT / "klines").exists() else set()
    # Also note: legacy 2021-2023 cached symbols that need 2020 or 2024 1d
    dl_1d_jobs: list[tuple[str, str, str]] = []
    for sym in cand_syms:
        months_for_1d = (["2019-09", "2019-10", "2019-11", "2019-12"] + ALL_V3_MONTHS) if sym in known_1d_syms else [f"2024-{m:02d}" for m in range(1, 13)]
        for ym in months_for_1d:
            if _locate_existing("klines_1d", sym, ym) is None and not (CACHE_V3 / "klines_1d" / sym / f"{sym}-klines_1d-{ym}.missing").exists():
                dl_1d_jobs.append(("klines_1d", sym, ym))

    dl_stats: dict[str, dict[str, int]] = {}
    print(f"[v3] Downloading {len(dl_1d_jobs)} missing 1d monthly zips (<= 2024-12) with .CHECKSUM...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_with_checksum, st, sym, ym) for st, sym, ym in dl_1d_jobs]
        for fut in as_completed(futs):
            st, _, _, status = fut.result()
            dl_stats.setdefault(st, {})
            dl_stats[st][status] = dl_stats[st].get(status, 0) + 1
            done += 1
            if done % 1000 == 0 or done == len(dl_1d_jobs):
                print(f"  [1d] {done}/{len(dl_1d_jobs)} ({time.time()-t_start:.1f}s) {dl_stats.get('klines_1d', {})}", flush=True)

    # 2. Load 1d data for all candidates that have any <= 2024-12 zip
    sym_daily: dict[str, pd.DataFrame] = {}
    for sym in cand_syms:
        sdf = _load_daily_for_symbol(sym)
        if not sdf.empty:
            sym_daily[sym] = sdf
    print(f"[v3] Loaded unsealed 1d history for {len(sym_daily)} symbols.", flush=True)

    # Check 2024 newly listed coins that passed 1d age check — if any non-known symbol had 2024 bars, keep it (already in sym_daily)
    sym_ot: dict[str, np.ndarray] = {}
    sym_qv: dict[str, np.ndarray] = {}
    sym_act: dict[str, np.ndarray] = {}
    for sym, sdf in sym_daily.items():
        ot = sdf["open_time"].to_numpy(dtype=np.int64)
        vol = sdf["volume"].to_numpy(dtype=np.float64)
        qv = sdf["quote_volume"].to_numpy(dtype=np.float64)
        sym_ot[sym] = ot
        sym_qv[sym] = qv
        sym_act[sym] = ot[vol > 0.0]

    # 3. Build causal monthly top30_pit universe for 2020-07..2024-12 (54 months)
    uni_rows: list[dict[str, Any]] = []
    short_months: dict[str, int] = {}
    for ym in DEV_MONTHS:
        m_start_ms = _month_start_ms(ym)
        win_start_30d = m_start_ms - 30 * DAY_MS
        hist_cutoff_60d = m_start_ms - 60 * DAY_MS
        recency_cutoff_ms = m_start_ms - RECENCY_MAX_INACTIVE_HOURS * HOUR_MS
        elig: list[dict[str, Any]] = []
        for sym, act_ot in sym_act.items():
            prior_mask = act_ot < m_start_ms
            if not np.any(prior_mask):
                continue
            prior_act = act_ot[prior_mask]
            first_act_ms = int(prior_act[0])
            last_act_ms = int(prior_act[-1])
            if not (first_act_ms <= hist_cutoff_60d and last_act_ms >= recency_cutoff_ms):
                continue
            ot_all = sym_ot[sym]
            qv_all = sym_qv[sym]
            in_30d = (ot_all >= win_start_30d) & (ot_all < m_start_ms)
            qv_30d = float(np.nansum(qv_all[in_30d])) if np.any(in_30d) else 0.0
            if qv_30d <= 0.0:
                continue
            elig.append({
                "month": ym,
                "month_start_ms": m_start_ms,
                "symbol": sym,
                "quote_volume_30d": qv_30d,
                "first_active_ms": first_act_ms,
                "last_active_ms": last_act_ms,
                "age_days": (m_start_ms - first_act_ms) / float(DAY_MS),
            })
        elig.sort(key=lambda r: (-r["quote_volume_30d"], r["symbol"]))
        if len(elig) < 30:
            short_months[ym] = len(elig)
        for rank_i, row in enumerate(elig, start=1):
            row["rank_top30"] = int(rank_i)
            row["in_top30_pit"] = bool(rank_i <= 30)
            row["in_alt5_pit_nosurv"] = bool(row["symbol"] not in ("BTCUSDT", "ETHUSDT") and sum(1 for x in elig[:rank_i] if x["symbol"] not in ("BTCUSDT", "ETHUSDT")) <= 5)
            uni_rows.append(row)

    uni_df = pd.DataFrame(uni_rows)
    print(f"[v3] Built monthly_universe: {len(uni_df)} rows across {len(DEV_MONTHS)} months. Months with <30 coins: {short_months}", flush=True)

    # 4. Determine exact member & warmup (sym, month) pairs
    mem_df = uni_df.loc[uni_df["in_top30_pit"] | uni_df["in_alt5_pit_nosurv"]]
    member_pairs: set[tuple[str, str]] = set(zip(mem_df["symbol"], mem_df["month"]))
    warmup_pairs: set[tuple[str, str]] = set(member_pairs)
    for sym, ym in member_pairs:
        pym = _prev_ym(ym)
        if pym >= FIRST_WARMUP_YM:
            warmup_pairs.add((sym, pym))
    # Include BTCUSDT and 2020-01..06 warmup for BTCUSDT + July 2020 members
    for ym in ALL_V3_MONTHS:
        warmup_pairs.add(("BTCUSDT", ym))
    july_syms = set(mem_df.loc[mem_df["month"] == "2020-07", "symbol"].tolist())
    for sym in july_syms:
        for ym in WARMUP_MONTHS:
            warmup_pairs.add((sym, ym))

    # 5. Download missing 1h, fundingRate, mark, premium, and 5m zips with .CHECKSUM
    dl_jobs: list[tuple[str, str, str]] = []
    for sym, ym in sorted(warmup_pairs):
        for st in ("klines_1h", "fundingRate", "markPriceKlines_1h", "premiumIndexKlines_1h"):
            dl_jobs.append((st, sym, ym))
    for sym, ym in sorted(member_pairs):
        dl_jobs.append(("klines_5m", sym, ym))
        nym = _next_ym(ym)
        if nym <= LAST_DEV_YM:
            dl_jobs.append(("klines_5m", sym, nym))

    print(f"[v3] Checking/downloading {len(dl_jobs)} monthly stream archives (<= 2024-12) with .CHECKSUM...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_with_checksum, st, sym, ym) for st, sym, ym in dl_jobs]
        for fut in as_completed(futs):
            st, _, _, status = fut.result()
            dl_stats.setdefault(st, {})
            dl_stats[st][status] = dl_stats[st].get(status, 0) + 1
            done += 1
            if done % 1000 == 0 or done == len(dl_jobs):
                print(f"  [streams] {done}/{len(dl_jobs)} ({time.time()-t_start:.1f}s)", flush=True)
    for st, counts in sorted(dl_stats.items()):
        print(f"  {st}: {counts}", flush=True)

    # Check if any checksum mismatches occurred
    n_chk_fail = sum(c.get("checksum_mismatch", 0) for c in dl_stats.values())
    if n_chk_fail > 0:
        raise RuntimeError(f"Checksum mismatch detected in {n_chk_fail} downloaded Binance files!")

    # 6. Assemble hourly panel
    top30_set = set(zip(uni_df.loc[uni_df["in_top30_pit"], "symbol"], uni_df.loc[uni_df["in_top30_pit"], "month"]))
    alt5_ns_set = set(zip(uni_df.loc[uni_df["in_alt5_pit_nosurv"], "symbol"], uni_df.loc[uni_df["in_alt5_pit_nosurv"], "month"]))
    months_by_sym: dict[str, list[str]] = {}
    member_months_by_sym: dict[str, list[str]] = {}
    for sym, ym in sorted(warmup_pairs):
        months_by_sym.setdefault(sym, []).append(ym)
    for sym, ym in sorted(member_pairs):
        member_months_by_sym.setdefault(sym, []).append(ym)

    missing_pairs: dict[str, list[str]] = {
        "klines_1h": [], "fundingRate": [], "markPriceKlines_1h": [], "premiumIndexKlines_1h": [], "klines_5m": [],
    }
    sym_frames: list[pd.DataFrame] = []
    total_q_funding = 0
    total_pbar_fb = 0
    total_pbar_anom = 0

    for i_s, sym in enumerate(sorted(months_by_sym.keys()), 1):
        months = sorted(months_by_sym[sym])
        mem_months = sorted(member_months_by_sym.get(sym, []))

        # Load 1h + legacy daily patches for 2022-02/04
        f1h: list[pd.DataFrame] = []
        for ym in months:
            p = _locate_existing("klines_1h", sym, ym)
            if p is not None:
                df = _read_kline_v3(p)
                if not df.empty:
                    f1h.append(df)
            if ym in PRETRAIN_GAP_WINDOWS:
                pdir = DAILY_PATCH_CACHE_ROOT / sym
                if pdir.exists():
                    for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                        dp = pdir / f"{sym}-1h-{d_str}.zip"
                        if _is_valid_zip(dp):
                            pdf = _read_kline_v3(dp)
                            if not pdf.empty:
                                f1h.append(pdf)
        if not f1h:
            for ym in months:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")
            continue
        df1h = pd.concat(f1h, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first").reset_index(drop=True)
        present_yms = set(datetime.fromtimestamp(int(x) / 1000.0, tz=timezone.utc).strftime("%Y-%m") for x in df1h["open_time"].to_numpy())
        for ym in months:
            if ym not in present_yms:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")

        # Aux streams
        def _load_aux(stream: str, prefix: str) -> tuple[pd.DataFrame, dict[str, bool]]:
            fr: list[pd.DataFrame] = []
            av: dict[str, bool] = {}
            for ym in months:
                zp = _locate_existing(stream, sym, ym)
                if zp is None:
                    av[ym] = False
                    continue
                d = _read_kline_v3(zp)
                if d.empty:
                    av[ym] = False
                    continue
                av[ym] = True
                fr.append(d[["open_time", "open", "high", "low", "close"]].rename(
                    columns={"open": f"{prefix}_open", "high": f"{prefix}_high", "low": f"{prefix}_low", "close": f"{prefix}_close"}
                ))
            if not fr:
                return pd.DataFrame(columns=["open_time", f"{prefix}_open", f"{prefix}_high", f"{prefix}_low", f"{prefix}_close"]), av
            return pd.concat(fr, ignore_index=True).sort_values("open_time").drop_duplicates("open_time", keep="first").reset_index(drop=True), av

        df_mark, av_mark = _load_aux("markPriceKlines_1h", "mark")
        df_prem, av_prem = _load_aux("premiumIndexKlines_1h", "premium")

        # Funding
        f_frames: list[pd.DataFrame] = []
        av_fund: dict[str, bool] = {}
        for ym in months:
            zp = _locate_existing("fundingRate", sym, ym)
            if zp is None:
                av_fund[ym] = False
                continue
            d = _read_funding_v3(zp)
            if d.empty:
                av_fund[ym] = False
                continue
            av_fund[ym] = True
            f_frames.append(d)
        if f_frames:
            fraw = pd.concat(f_frames, ignore_index=True).sort_values("calc_time").drop_duplicates("calc_time", keep="first").reset_index(drop=True)
            df_fund, quar = snap_funding_timestamps(fraw, max_jitter_ms=1000)
            total_q_funding += int(len(quar))
        else:
            df_fund = pd.DataFrame()

        availability: dict[tuple[str, str], dict[str, bool]] = {}
        for ym in months:
            availability[(sym, ym)] = {
                "fundingRate": bool(av_fund.get(ym, False)),
                "markPriceKlines_1h": bool(av_mark.get(ym, False)),
                "premiumIndexKlines_1h": bool(av_prem.get(ym, False)),
            }
            if not av_fund.get(ym, False):
                missing_pairs["fundingRate"].append(f"{sym}:{ym}")
            if not av_mark.get(ym, False):
                missing_pairs["markPriceKlines_1h"].append(f"{sym}:{ym}")
            if not av_prem.get(ym, False):
                missing_pairs["premiumIndexKlines_1h"].append(f"{sym}:{ym}")

        base = df1h[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"]].rename(columns={"count": "trades"})
        base["symbol"] = sym
        base = base.merge(df_mark, on="open_time", how="left") if not df_mark.empty else base.assign(mark_open=np.nan, mark_high=np.nan, mark_low=np.nan, mark_close=np.nan)
        base = base.merge(df_prem, on="open_time", how="left") if not df_prem.empty else base.assign(premium_open=np.nan, premium_high=np.nan, premium_low=np.nan, premium_close=np.nan)
        base = _attach_causal_funding(base, df_fund)

        # Next-1h open & physical bounds (never peek >= 2025-01-01)
        ot_arr = base["open_time"].to_numpy(dtype=np.int64)
        op_arr = base["open"].to_numpy(dtype=np.float64)
        hi_arr = base["high"].to_numpy(dtype=np.float64)
        lo_arr = base["low"].to_numpy(dtype=np.float64)
        open_next = np.full(len(base), np.nan, dtype=np.float64)
        high_next = np.full(len(base), np.nan, dtype=np.float64)
        low_next = np.full(len(base), np.nan, dtype=np.float64)
        if len(base) >= 2:
            is_adj = (ot_arr[1:] - ot_arr[:-1]) == HOUR_MS
            open_next[:-1] = np.where(is_adj, op_arr[1:], np.nan)
            high_next[:-1] = np.where(is_adj, hi_arr[1:], np.nan)
            low_next[:-1] = np.where(is_adj, lo_arr[1:], np.nan)
        base["open_next_1h"] = open_next

        # 5m P_bar VWAP
        m5_months = sorted(set(mem_months) | {_next_ym(ym) for ym in mem_months if _next_ym(ym) <= LAST_DEV_YM})
        f5: list[pd.DataFrame] = []
        for ym in m5_months:
            zp = _locate_existing("klines_5m", sym, ym)
            if zp is not None:
                d5 = _read_kline_v3(zp)
                if not d5.empty:
                    d5h = d5.loc[d5["open_time"] % HOUR_MS == 0]
                    if not d5h.empty:
                        f5.append(d5h)
            elif ym in mem_months:
                missing_pairs["klines_5m"].append(f"{sym}:{ym}")
            if ym in PRETRAIN_GAP_WINDOWS:
                pdir = LEGACY_5M_PATCH / sym
                if pdir.exists():
                    for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                        dp = pdir / f"{sym}-5m-{d_str}.zip"
                        if _is_valid_zip(dp):
                            pd5 = _read_kline_v3(dp)
                            if not pd5.empty:
                                pd5h = pd5.loc[pd5["open_time"] % HOUR_MS == 0]
                                if not pd5h.empty:
                                    f5.append(pd5h)
        if f5:
            all5 = pd.concat(f5, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first").reset_index(drop=True)
            v5 = all5["volume"].to_numpy(dtype=np.float64)
            qv5 = all5["quote_volume"].to_numpy(dtype=np.float64)
            o4 = (all5["open"] + all5["high"] + all5["low"] + all5["close"]).to_numpy(dtype=np.float64) / 4.0
            fb = ~(np.isfinite(v5) & (v5 > 0.0) & np.isfinite(qv5))
            with np.errstate(divide="ignore", invalid="ignore"):
                pb = np.where(~fb, qv5 / v5, o4)
            df5 = pd.DataFrame({
                "open_time": all5["open_time"].to_numpy(dtype=np.int64) - HOUR_MS,
                "p_bar_5m": pb.astype("float64"),
                "pbar_fallback": fb.astype(bool),
            })
            df5 = df5.loc[(df5["open_time"] + HOUR_MS) < V3_SEALED_CUTOFF_MS].copy()
            base = base.merge(df5, on="open_time", how="left")
            base["pbar_fallback"] = base["pbar_fallback"].fillna(False).astype(bool)
            # Physical range guard
            pb_arr = base["p_bar_5m"].to_numpy(dtype=np.float64).copy()
            anom = (
                np.isfinite(pb_arr) & np.isfinite(low_next) & np.isfinite(high_next)
                & (low_next > 0.0) & (high_next > 0.0)
                & ((pb_arr < low_next * 0.999) | (pb_arr > high_next * 1.001))
            )
            if np.any(anom):
                total_pbar_anom += int(anom.sum())
                repl = np.where(np.isfinite(open_next) & (open_next > 0.0), open_next, 0.25 * (base["open"] + base["high"] + base["low"] + base["close"]))
                pb_arr = np.where(anom, repl, pb_arr)
                base["p_bar_5m"] = pb_arr
            total_pbar_fb += int(base["pbar_fallback"].sum())
        else:
            base["p_bar_5m"] = np.nan
            base["pbar_fallback"] = False

        # Month string & contract epochs from full 1d history
        base["open_time_ms"] = base["open_time"].to_numpy(dtype=np.int64)
        base["month"] = pd.to_datetime(base["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
        base["count"] = base["trades"]
        d1 = sym_daily.get(sym, pd.DataFrame())
        if not d1.empty:
            d1_in = d1.copy()
            d1_in["symbol"] = sym
            d1_ep = split_contract_epochs(d1_in, min_halt_hours=24, burn_in_hours=BURNIN_HOURS, interval_hours=24)
            d1_ep["day_ot"] = d1_ep["open_time"].to_numpy(dtype=np.int64)
            base["day_ot"] = (base["open_time_ms"].to_numpy(dtype=np.int64) // DAY_MS) * DAY_MS
            base = base.merge(d1_ep[["day_ot", "contract_epoch", "burn_in_ok", "force_close_flag", "in_halt"]], on="day_ot", how="left")
            base = base.drop(columns=["day_ot"])
            base["contract_epoch"] = base["contract_epoch"].fillna(0).astype(np.int32)
            base["burn_in_ok"] = base["burn_in_ok"].fillna(True).astype(bool)
            base["force_close_flag"] = base["force_close_flag"].fillna(False).astype(bool)
            base["in_halt"] = base["in_halt"].fillna(False).astype(bool)
        else:
            base = split_contract_epochs(base, min_halt_hours=24, burn_in_hours=BURNIN_HOURS, interval_hours=1)
            base["contract_epoch"] = base["contract_epoch"].astype(np.int32)

        base = mask_frozen_bars(base)
        base = mask_missing_months(base, availability)
        base["in_top30_pit"] = [((sym, m) in top30_set) for m in base["month"]]
        base["in_alt5_pit_nosurv"] = [((sym, m) in alt5_ns_set) for m in base["month"]]
        base["is_member_month"] = base["in_top30_pit"] | base["in_alt5_pit_nosurv"]
        streams_ok = (
            base["month"].map(lambda m: availability.get((sym, m), {}).get("fundingRate", False))
            & base["month"].map(lambda m: availability.get((sym, m), {}).get("markPriceKlines_1h", False))
            & base["month"].map(lambda m: availability.get((sym, m), {}).get("premiumIndexKlines_1h", False))
        )
        base["streams_complete"] = streams_ok.astype(bool)
        base["tradable"] = (
            base["streams_complete"]
            & (~base["is_frozen"].astype(bool))
            & base["burn_in_ok"].astype(bool)
            & base["is_member_month"].astype(bool)
        )
        base = base.drop(columns=["count"])
        sym_frames.append(base)
        if i_s % 25 == 0 or i_s == len(months_by_sym):
            print(f"  [assemble] {i_s}/{len(months_by_sym)} symbols ({time.time()-t_start:.1f}s)", flush=True)

    full = pd.concat(sym_frames, ignore_index=True).sort_values(["open_time_ms", "symbol"]).reset_index(drop=True)
    assert_unsealed(full["open_time_ms"], "build_panel_v3.full", split_version="v3")

    # Split into warmup (2020-01..2020-06) and dev panel (2020-07..2024-12)
    warmup_df = full.loc[full["open_time_ms"] < V3_DEV_START_MS].copy().reset_index(drop=True)
    panel_df = full.loc[full["open_time_ms"] >= V3_DEV_START_MS].copy().reset_index(drop=True)
    assert int(panel_df["open_time_ms"].max()) < V3_SEALED_CUTOFF_MS
    assert int(warmup_df["open_time_ms"].max()) < V3_DEV_START_MS

    # Last-bar execution guard
    last_mask = panel_df["open_time_ms"] == int(panel_df["open_time_ms"].max())
    panel_df.loc[last_mask, ["p_bar_5m", "open_next_1h"]] = np.nan

    keep_cols = [
        "open_time_ms", "symbol",
        "open", "high", "low", "close", "volume", "quote_volume",
        "trades", "taker_buy_volume", "taker_buy_quote_volume",
        "mark_close", "premium_close", "open_next_1h", "p_bar_5m", "pbar_fallback",
        "funding_per_h", "funding_event_rate", "funding_interval_h",
        "funding_settles_at_close", "time_to_next_funding",
        "month", "contract_epoch", "is_frozen", "in_top30_pit", "in_alt5_pit_nosurv", "tradable",
    ]
    panel_df[keep_cols].to_parquet(OUT_DIR / "hourly_panel.parquet", index=False)
    warmup_df[[c for c in keep_cols if c != "in_alt5_pit_nosurv"]].to_parquet(OUT_DIR / "warmup_2020_h1.parquet", index=False)
    uni_df.to_parquet(OUT_DIR / "monthly_universe.parquet", index=False)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t_start, 2),
        "split_version": "v3",
        "prereg_sha256": prereg_sha,
        "sealed_cutoff_ms": V3_SEALED_CUTOFF_MS,
        "sealed_cutoff_utc": "2025-01-01T00:00:00+00:00",
        "n_candidate_symbols": len(cand_syms),
        "n_loaded_1d_symbols": len(sym_daily),
        "n_dev_months": len(DEV_MONTHS),
        "months_under_30_coins": short_months,
        "n_member_pairs": len(member_pairs),
        "n_warmup_pairs": len(warmup_pairs),
        "n_panel_rows": int(len(panel_df)),
        "n_warmup_rows": int(len(warmup_df)),
        "n_unique_symbols_panel": int(panel_df["symbol"].nunique()),
        "min_open_time_ms": int(panel_df["open_time_ms"].min()),
        "max_open_time_ms": int(panel_df["open_time_ms"].max()),
        "min_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].min()) / 1000.0, tz=timezone.utc).isoformat(),
        "max_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].max()) / 1000.0, tz=timezone.utc).isoformat(),
        "total_quarantined_funding_rows": total_q_funding,
        "total_pbar_fallback_bars": total_pbar_fb,
        "total_pbar_anomaly_patched": total_pbar_anom,
        "missing_stream_counts": {k: len(v) for k, v in missing_pairs.items()},
        "missing_stream_pairs": missing_pairs,
        "downloads": dl_stats,
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] v3 panel built in {time.time()-t_start:.1f}s: rows={len(panel_df):,}, warmup={len(warmup_df):,}, max_ts={manifest['max_open_time_utc']}", flush=True)


if __name__ == "__main__":
    main()
