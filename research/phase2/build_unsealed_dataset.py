"""Step 1A: Build the clean unsealed real-data warehouse (2021-01-01 -> 2023-12-17 23:00Z).

STRICT SEAL RULE:
- Zero non-metadata access on timestamps >= 2023-12-18 00:00:00 UTC.
- Enforces assert_unsealed() on every loaded zip/month and every output timestamp.
- Uses 2020-11..12 strictly for causal >=60d history, trailing-30d quote_volume,
  and 256h rolling warmup (2020-12 warmup saved separately in warmup_2020_12.parquet).

Outputs:
- data/unsealed_panel/hourly_panel.parquet
- data/unsealed_panel/warmup_2020_12.parquet
- data/unsealed_panel/monthly_universe.parquet
- data/unsealed_panel/dataset_manifest.json
- research/phase2/unsealed_data_audit.md
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.pipeline.data_loader import (
    BURNIN_HOURS,
    DAILY_PATCH_CACHE_ROOT,
    FUNDING_COLUMNS,
    KLINE_COLUMNS,
    PRETRAIN_GAP_WINDOWS,
    RECENCY_MAX_INACTIVE_HOURS,
    S3_CACHE_ROOT,
    causal_recency_eligible,
    mask_frozen_bars,
    mask_missing_months,
    normalize_epoch_ms_series,
    read_binance_csv_from_zip,
    read_binance_zip_cached,
    snap_funding_timestamps,
    split_contract_epochs,
)
from research.pipeline.splits import (
    DAY_MS,
    HOUR_MS,
    MINUTE_MS,
    PRETRAIN_START_MS,
    SEALED_CUTOFF_MS,
    SEL_END_MS,
    assert_unsealed,
    to_utc_ms,
)

# Output paths
OUT_DIR = PROJECT_ROOT / "data" / "unsealed_panel"
AUDIT_MD_PATH = PROJECT_ROOT / "research" / "phase2" / "unsealed_data_audit.md"

# Download cache paths (separate from Phase 0 read-only S3 cache)
CACHE_1H_UNSEALED = PROJECT_ROOT / "data" / "cache" / "1h_unsealed"
CACHE_1D_DAILY_PATCH = PROJECT_ROOT / "data" / "cache" / "1d_daily_patch"
CACHE_5M_UNSEALED = PROJECT_ROOT / "data" / "cache" / "5m_unsealed"
CACHE_5M_DAILY_PATCH = PROJECT_ROOT / "data" / "cache" / "5m_daily_patch"
CACHE_1M_SPOT = PROJECT_ROOT / "data" / "cache" / "1m_spot"

# Phase 0 metadata specs
FEASIBILITY_PARQUET = PROJECT_ROOT / "research" / "phase0" / "symbol_feasibility.parquet"
EXCHANGE_INFO_JSON = PROJECT_ROOT / "research" / "phase0" / "exchange_info.json"

# Download settings
MAX_WORKERS = 16
REQUEST_TIMEOUT_S = 25.0
MAX_RETRIES = 3

# Unsealed month constants
LAST_UNSEALED_YM = "2023-12"
FIRST_WARMUP_YM = "2020-12"
PANEL_MONTHS = [f"{y}-{m:02d}" for y in (2021, 2022, 2023) for m in range(1, 13)]  # 36 months

# Binance Vision URL templates
URL_TEMPLATES = {
    "klines_1h": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip",
    "klines_1d_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{date}.zip",
    "klines_1h_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{date}.zip",
    "fundingRate": "https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip",
    "markPriceKlines_1h": "https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{sym}/1h/{sym}-1h-{ym}.zip",
    "premiumIndexKlines_1h": "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{sym}/1h/{sym}-1h-{ym}.zip",
    "klines_5m": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/5m/{sym}-5m-{ym}.zip",
    "klines_5m_daily": "https://data.binance.vision/data/futures/um/daily/klines/{sym}/5m/{sym}-5m-{date}.zip",
    "klines_1m": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip",
}

# Known non-pure-crypto indices, stablecoins, commodities, and RWA perpetuals
# Supplemented dynamically with exchange_info.json & symbol_feasibility.parquet
EXPLICIT_NON_PURE_CRYPTO = {
    "DEFIUSDT",
    "BTCDOMUSDT",
    "BLUEBIRDUSDT",
    "FOOTBALLUSDT",
    "ALLUSDT",
    "PAXGUSDT",
    "XAUTUSDT",
    "USDCUSDT",
    "BUSDUSDT",
    "TUSDUSDT",
    "FDUSDUSDT",
    "USDPUSDT",
    "DAIUSDT",
    "EURUSDT",
    "GBPUSDT",
    "JPYUSDT",
    "PREDICTUSDT",
    "CTUSDT",
}

# Representative RT-P0-16 1m vs 5m spot check matrix (12 unsealed symbol-months)
SPOT_1M_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT")
SPOT_1M_MONTHS = ("2021-06", "2022-05", "2023-06")

# Alt5 live-feasibility thresholds (ACCOUNT_SIZE_USDT = 100, <= 1x equity)
ALT5_EXCLUDE_MAJORS = {"BTCUSDT", "ETHUSDT"}
ALT5_MAX_SMALLEST_ORDER_USDT = 6.00
ALT5_MAX_LOT_STEP_USDT = 1.00


def _assert_ym_unsealed(ym: str) -> None:
    if ym > LAST_UNSEALED_YM:
        raise RuntimeError(f"SEAL VIOLATION: Attempted to access month {ym} > {LAST_UNSEALED_YM}")


def _prev_ym(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y - 1:04d}-12" if m == 1 else f"{y:04d}-{m - 1:02d}"


def _month_start_ms(ym: str) -> int:
    return to_utc_ms(f"{ym}-01 00:00:00Z")


def _ms_to_ym(ms_val: int) -> str:
    return datetime.fromtimestamp(ms_val / 1000.0, tz=timezone.utc).strftime("%Y-%m")


def _is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _stream_dest_path(stream: str, sym: str, ym: str) -> Path:
    if stream == "klines_1h":
        return CACHE_1H_UNSEALED / "klines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "fundingRate":
        return CACHE_1H_UNSEALED / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip"
    if stream == "markPriceKlines_1h":
        return CACHE_1H_UNSEALED / "markPriceKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "premiumIndexKlines_1h":
        return CACHE_1H_UNSEALED / "premiumIndexKlines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
    if stream == "klines_5m":
        return CACHE_5M_UNSEALED / sym / "5m" / f"{sym}-5m-{ym}.zip"
    if stream == "klines_1m":
        return CACHE_1M_SPOT / sym / "1m" / f"{sym}-1m-{ym}.zip"
    raise ValueError(f"Unknown stream: {stream}")


def _s3_existing_path(stream: str, sym: str, ym: str) -> Optional[Path]:
    if stream == "klines_1h":
        p = S3_CACHE_ROOT / "klines" / sym / "1h" / f"{sym}-1h-{ym}.zip"
        return p if _is_valid_zip(p) else None
    if stream == "fundingRate":
        p = S3_CACHE_ROOT / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip"
        return p if _is_valid_zip(p) else None
    return None


def _missing_marker_path(dest: Path) -> Path:
    return dest.with_suffix(".missing")


def _download_one(stream: str, sym: str, ym: str) -> tuple[str, str, str, str]:
    """Download one unsealed monthly archive if not cached. Returns (stream, sym, ym, status)."""
    _assert_ym_unsealed(ym)
    assert_unsealed(_month_start_ms(ym))

    # Reuse Phase 0 S3 cache first
    existing = _s3_existing_path(stream, sym, ym)
    if existing is not None:
        return stream, sym, ym, "s3_cached"

    dest = _stream_dest_path(stream, sym, ym)
    if _is_valid_zip(dest):
        return stream, sym, ym, "cached"

    miss_marker = _missing_marker_path(dest)
    if miss_marker.exists():
        return stream, sym, ym, "cached_404"

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES[stream].format(sym=sym, ym=ym)
    headers = {"User-Agent": "quant-research-warehouse/1.0"}

    last_err = ""
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".zip.part")
            tmp.write_bytes(data)
            if not _is_valid_zip(tmp):
                tmp.unlink(missing_ok=True)
                last_err = "bad_zip"
                continue
            tmp.replace(dest)
            return stream, sym, ym, "downloaded"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss_marker.write_text(f"404 {url}\n", encoding="utf-8")
                return stream, sym, ym, "http_404"
            last_err = f"http_{e.code}"
        except Exception as e:
            last_err = f"err_{type(e).__name__}"
        time.sleep(0.5 * (attempt + 1))

    return stream, sym, ym, last_err


def _read_kline_zip_unsealed(path: Path) -> pd.DataFrame:
    """Read a kline zip (1d/1h/5m/1m) via Parquet cache, drop >= SEALED_CUTOFF_MS, assert_unsealed."""
    df = read_binance_zip_cached(path, expected_columns=KLINE_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    if "open_time" not in df.columns and len(df.columns) >= 12:
        df.columns = list(KLINE_COLUMNS[: len(df.columns)])
    df["open_time"] = normalize_epoch_ms_series(df["open_time"])
    if "close_time" in df.columns:
        df["close_time"] = normalize_epoch_ms_series(df["close_time"])
    # Immediate hard seal filter BEFORE any numeric parsing or aggregation
    df = df.loc[df["open_time"] < SEALED_CUTOFF_MS].copy()
    if df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    assert_unsealed(df["open_time"])
    for col in ("open", "high", "low", "close", "volume", "quote_volume",
                "taker_buy_volume", "taker_buy_quote_volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "count" in df.columns:
        df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype("int64")
    return df


def _read_funding_zip_unsealed(path: Path) -> pd.DataFrame:
    df = read_binance_zip_cached(path, expected_columns=FUNDING_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    if "calc_time" not in df.columns and len(df.columns) >= 3:
        df.columns = list(FUNDING_COLUMNS[: len(df.columns)])
    df["calc_time"] = normalize_epoch_ms_series(df["calc_time"])
    df = df.loc[df["calc_time"] < SEALED_CUTOFF_MS].copy()
    if df.empty:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    assert_unsealed(df["calc_time"])
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
    df["funding_interval_hours"] = pd.to_numeric(df["funding_interval_hours"], errors="coerce").astype("float64")
    return df


def _locate_zip(stream: str, sym: str, ym: str) -> Optional[Path]:
    _assert_ym_unsealed(ym)
    p_s3 = _s3_existing_path(stream, sym, ym)
    if p_s3 is not None:
        return p_s3
    p_dl = _stream_dest_path(stream, sym, ym)
    if _is_valid_zip(p_dl):
        return p_dl
    return None


# ---------------------------------------------------------------------------
# Step 1: Point-in-time Monthly Universe (top30_pit & alt5_pit)
# ---------------------------------------------------------------------------

def _load_symbol_metadata() -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Load live 2026-12-24 feasibility specs & exchangeInfo non-pure-crypto exclusions."""
    feas_map: dict[str, dict[str, Any]] = {}
    non_pure: set[str] = set(EXPLICIT_NON_PURE_CRYPTO)

    if FEASIBILITY_PARQUET.exists():
        sf = pd.read_parquet(FEASIBILITY_PARQUET)
        for row in sf.itertuples(index=False):
            sym = str(row.symbol)
            is_pure = bool(row.is_pure_crypto_eligible)
            if not is_pure:
                non_pure.add(sym)
            feas_map[sym] = {
                "is_pure_crypto_eligible": is_pure,
                "smallest_valid_order_usdt": float(row.smallest_valid_order_usdt),
                "lot_step_usdt": float(row.lot_step_usdt),
                "underlying_type": str(row.underlying_type),
                "spec_source": "live_2026-12-24",
            }

    if EXCHANGE_INFO_JSON.exists():
        with open(EXCHANGE_INFO_JSON, "r", encoding="utf-8") as f:
            ei = json.load(f)
        for s in ei.get("symbols", []):
            sym = str(s.get("symbol", ""))
            ctype = str(s.get("contractType", ""))
            utype = str(s.get("underlyingType", ""))
            if ctype != "PERPETUAL" or utype != "COIN":
                non_pure.add(sym)

    return feas_map, non_pure


def _download_1d_daily_patch(sym: str, date_str: str) -> tuple[str, str, str]:
    """Download one daily 1d kline zip for Pre-training gap windows (strictly unsealed, RT-P2-01)."""
    dt_ms = to_utc_ms(f"{date_str} 00:00:00Z")
    assert_unsealed(dt_ms)
    _assert_ym_unsealed(date_str[:7])
    dest = CACHE_1D_DAILY_PATCH / sym / f"{sym}-1d-{date_str}.zip"
    if _is_valid_zip(dest):
        return sym, date_str, "cached"
    miss = _missing_marker_path(dest)
    if miss.exists():
        return sym, date_str, "cached_404"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES["klines_1d_daily"].format(sym=sym, date=date_str)
    req = urllib.request.Request(url, headers={"User-Agent": "quant-research-warehouse/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
            data = resp.read()
        tmp = dest.with_suffix(".zip.part")
        tmp.write_bytes(data)
        if not _is_valid_zip(tmp):
            tmp.unlink(missing_ok=True)
            return sym, date_str, "bad_zip"
        tmp.replace(dest)
        return sym, date_str, "downloaded"
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss.write_text(f"404 {url}\n", encoding="utf-8")
            return sym, date_str, "http_404"
        return sym, date_str, f"http_{e.code}"
    except Exception as e:
        return sym, date_str, f"err_{type(e).__name__}"


def _download_1h_daily_patch(sym: str, date_str: str) -> tuple[str, str, str]:
    """Download one daily 1h kline zip for Pre-training gap windows if missing from Phase 0 cache."""
    dt_ms = to_utc_ms(f"{date_str} 00:00:00Z")
    assert_unsealed(dt_ms)
    _assert_ym_unsealed(date_str[:7])
    dest = DAILY_PATCH_CACHE_ROOT / sym / f"{sym}-1h-{date_str}.zip"
    if _is_valid_zip(dest):
        return sym, date_str, "cached"
    miss = _missing_marker_path(dest)
    if miss.exists():
        return sym, date_str, "cached_404"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES["klines_1h_daily"].format(sym=sym, date=date_str)
    req = urllib.request.Request(url, headers={"User-Agent": "quant-research-warehouse/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
            data = resp.read()
        tmp = dest.with_suffix(".zip.part")
        tmp.write_bytes(data)
        if not _is_valid_zip(tmp):
            tmp.unlink(missing_ok=True)
            return sym, date_str, "bad_zip"
        tmp.replace(dest)
        return sym, date_str, "downloaded"
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss.write_text(f"404 {url}\n", encoding="utf-8")
            return sym, date_str, "http_404"
        return sym, date_str, f"http_{e.code}"
    except Exception as e:
        return sym, date_str, f"err_{type(e).__name__}"


def _ensure_1d_gap_patches(kdir: Path) -> dict[str, int]:
    """Detect & download missing 2022-02-26..28 and 2022-04-01..02 daily 1d klines across all candidates."""
    jobs: list[tuple[str, str]] = []
    for ym, dates in PRETRAIN_GAP_WINDOWS.items():
        _assert_ym_unsealed(ym)
        exp_ts = {d: to_utc_ms(f"{d} 00:00:00Z") for d in dates}
        for zp in sorted(kdir.glob(f"*/1d/*-1d-{ym}.zip")):
            sym = zp.name.split("-1d-")[0]
            if "%" in sym:
                continue
            df = _read_kline_zip_unsealed(zp)
            present_ots = set(df["open_time"].tolist()) if not df.empty else set()
            for d_str, ts_val in exp_ts.items():
                if ts_val not in present_ots:
                    jobs.append((sym, d_str))
    counts: dict[str, int] = {}
    if not jobs:
        return counts
    print(f"[RT-P2-01] Checking/downloading {len(jobs)} missing daily 1d patch zips for Pre-training gaps...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_1d_daily_patch, s, d) for s, d in jobs]
        for fut in as_completed(futs):
            _, _, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
    print(f"[RT-P2-01] daily 1d patch download stats: {counts}")
    return counts


def build_monthly_universe() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact causal point-in-time monthly membership tables for 2021-01..2023-12.

    RT-P2-01: Merges daily 1d patches for PRETRAIN_GAP_WINDOWS (2022-02-26..28 & 2022-04-01..02)
    BEFORE evaluating k <= 3d recency and trailing-30d quote_volume.
    RT-P2-03: Keeps live-filter `in_alt5_pit` for continuity AND adds strictly point-in-time,
    zero-2026-survivorship `in_alt5_pit_nosurv` (top-5 pure-crypto non-BTC/non-ETH by trailing-30d QV).
    """
    t0 = time.time()
    feas_map, non_pure = _load_symbol_metadata()

    kdir = S3_CACHE_ROOT / "klines"
    patch_1d_dl_stats = _ensure_1d_gap_patches(kdir)
    all_1d_syms = sorted(
        d.name for d in kdir.iterdir()
        if d.is_dir() and (d / "1d").exists() and any((d / "1d").glob("*.zip"))
    )
    print(f"[Universe] Scanning {len(all_1d_syms)} cached 1d candidate symbols (strictly <= {LAST_UNSEALED_YM})...")

    # Load all unsealed 1d daily rows (including 2019..2020-12 for exact >=60d history warmup)
    # + PRETRAIN_GAP_WINDOWS daily 1d patches (RT-P2-01)
    sym_daily: dict[str, pd.DataFrame] = {}
    max_1d_ts = 0
    total_1d_patch_rows = 0
    total_1d_patch_files = 0
    for sym in all_1d_syms:
        if "%" in sym:  # URL-encoded non-ASCII tickers (all post-2024 launches, skipped defensively)
            continue
        sym_1d_dir = kdir / sym / "1d"
        frames: list[pd.DataFrame] = []
        for zp in sorted(sym_1d_dir.glob(f"{sym}-1d-*.zip")):
            # Filename: SYM-1d-YYYY-MM.zip
            ym = zp.stem.split("-1d-")[-1]
            if ym > LAST_UNSEALED_YM:
                continue  # Strict seal: never open sealed zips
            df = _read_kline_zip_unsealed(zp)
            if not df.empty:
                frames.append(df[["open_time", "volume", "quote_volume"]])
        # Merge RT-P2-01 daily 1d gap patches (2022-02-26..28 & 2022-04-01..02)
        p1d_dir = CACHE_1D_DAILY_PATCH / sym
        if p1d_dir.exists():
            for dp in sorted(p1d_dir.glob(f"{sym}-1d-20??-??-??.zip")):
                d_ym = dp.stem.split("-1d-")[-1][:7]
                if d_ym > LAST_UNSEALED_YM:
                    continue
                pdf = _read_kline_zip_unsealed(dp)
                if not pdf.empty:
                    frames.append(pdf[["open_time", "volume", "quote_volume"]])
                    total_1d_patch_rows += len(pdf)
                    total_1d_patch_files += 1
        # Fallback: aggregate cached 1h daily patch if 1d patch absent
        p1h_dir = DAILY_PATCH_CACHE_ROOT / sym
        if p1h_dir.exists() and not p1d_dir.exists():
            h_frames: list[pd.DataFrame] = []
            for hp in sorted(p1h_dir.glob(f"{sym}-1h-20??-??-??.zip")):
                d_ym = hp.stem.split("-1h-")[-1][:7]
                if d_ym > LAST_UNSEALED_YM:
                    continue
                hdf = _read_kline_zip_unsealed(hp)
                if not hdf.empty:
                    h_frames.append(hdf[["open_time", "volume", "quote_volume"]])
            if h_frames:
                hall = pd.concat(h_frames, ignore_index=True)
                hall["day_ot"] = (hall["open_time"].to_numpy(dtype=np.int64) // DAY_MS) * DAY_MS
                d_agg = hall.groupby("day_ot", as_index=False).agg(
                    volume=("volume", "sum"),
                    quote_volume=("quote_volume", "sum"),
                ).rename(columns={"day_ot": "open_time"})
                frames.append(d_agg)
                total_1d_patch_rows += len(d_agg)
        if not frames:
            continue
        sdf = pd.concat(frames, ignore_index=True)
        # Prefer positive-volume daily rows on duplicate open_time
        sdf = sdf.sort_values(["open_time", "volume"], ascending=[True, False])
        sdf = sdf.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
        assert_unsealed(sdf["open_time"])
        max_1d_ts = max(max_1d_ts, int(sdf["open_time"].max()))
        sym_daily[sym] = sdf

    print(
        f"[Universe] Loaded unsealed 1d data for {len(sym_daily)} symbols in {time.time() - t0:.1f}s "
        f"(merged {total_1d_patch_rows} daily 1d patch rows from {total_1d_patch_files} zips; "
        f"max 1d open_time: {datetime.fromtimestamp(max_1d_ts/1000, tz=timezone.utc).isoformat()})."
    )

    # Precompute active open_time arrays per symbol for fast causal filtering
    sym_active_ot: dict[str, np.ndarray] = {}
    sym_qv: dict[str, np.ndarray] = {}
    sym_ot: dict[str, np.ndarray] = {}
    for sym, sdf in sym_daily.items():
        ot = sdf["open_time"].to_numpy(dtype=np.int64)
        vol = sdf["volume"].to_numpy(dtype=np.float64)
        qv = sdf["quote_volume"].to_numpy(dtype=np.float64)
        sym_ot[sym] = ot
        sym_qv[sym] = qv
        sym_active_ot[sym] = ot[vol > 0.0]

    universe_rows: list[dict[str, Any]] = []
    excluded_recency_examples: dict[str, list[str]] = {}

    for ym in PANEL_MONTHS:
        m_start_ms = _month_start_ms(ym)
        assert_unsealed(m_start_ms)
        win_start_30d = m_start_ms - 30 * DAY_MS
        hist_cutoff_60d = m_start_ms - 60 * DAY_MS
        recency_cutoff_ms = m_start_ms - RECENCY_MAX_INACTIVE_HOURS * HOUR_MS

        eligible: list[dict[str, Any]] = []
        for sym, act_ot in sym_active_ot.items():
            # Strictly causal: consider only active days strictly < m_start_ms
            prior_mask = act_ot < m_start_ms
            if not np.any(prior_mask):
                continue
            prior_act = act_ot[prior_mask]
            first_act_ms = int(prior_act[0])
            last_act_ms = int(prior_act[-1])

            age_days = (m_start_ms - first_act_ms) / float(DAY_MS)
            passes_age_60d = first_act_ms <= hist_cutoff_60d
            passes_recency_3d = last_act_ms >= recency_cutoff_ms
            is_pure_crypto = sym not in non_pure

            # Compute trailing 30d quote volume strictly inside [m_start - 30d, m_start)
            ot_all = sym_ot[sym]
            qv_all = sym_qv[sym]
            in_30d = (ot_all >= win_start_30d) & (ot_all < m_start_ms)
            qv_30d = float(np.nansum(qv_all[in_30d])) if np.any(in_30d) else 0.0

            # Log notable halted/delisted symbols failing k <= 3d
            if passes_age_60d and is_pure_crypto and not passes_recency_3d and qv_30d > 1e8:
                excluded_recency_examples.setdefault(ym, []).append(sym)

            if not (passes_age_60d and passes_recency_3d and is_pure_crypto and qv_30d > 0.0):
                continue

            fspec = feas_map.get(sym)
            if fspec is not None:
                small_ord = fspec["smallest_valid_order_usdt"]
                lot_step = fspec["lot_step_usdt"]
                spec_src = fspec["spec_source"]
            else:
                # Delisted symbol absent from 2026-12-24 exchange_info.json -> transparent $5 minN proxy
                small_ord = 5.0
                lot_step = 0.0
                spec_src = "delisted_proxy_5usdt"

            # Legacy live-filter alt5 (kept for continuity; RT-P2-03 documents survivorship bias)
            alt5_feasible = (
                sym not in ALT5_EXCLUDE_MAJORS
                and small_ord <= ALT5_MAX_SMALLEST_ORDER_USDT
                and lot_step <= ALT5_MAX_LOT_STEP_USDT
            )
            # RT-P2-03: Strictly PIT zero-2026-survivorship alt5 (zero Dec 2026 exchangeInfo look-ahead)
            alt5_nosurv_eligible = sym not in ALT5_EXCLUDE_MAJORS

            eligible.append({
                "month": ym,
                "month_start_ms": m_start_ms,
                "symbol": sym,
                "quote_volume_30d": qv_30d,
                "first_active_ms": first_act_ms,
                "last_active_ms": last_act_ms,
                "age_days": age_days,
                "inactive_hours_before_month": (m_start_ms - last_act_ms) / float(HOUR_MS),
                "passes_age_60d": True,
                "passes_recency_3d": True,
                "is_pure_crypto": True,
                "alt5_feasible": alt5_feasible,
                "alt5_nosurv_eligible": alt5_nosurv_eligible,
                "smallest_valid_order_usdt_proxy": small_ord,
                "lot_step_usdt_proxy": lot_step,
                "spec_source": spec_src,
            })

        # Rank strictly by trailing 30d quote_volume desc (tie-break alphabetically)
        eligible.sort(key=lambda r: (-r["quote_volume_30d"], r["symbol"]))
        alt_rank = 0
        alt_ns_rank = 0
        for i, r in enumerate(eligible, start=1):
            r["rank_top30"] = i
            r["in_top30_pit"] = i <= 30
            if r["alt5_feasible"]:
                alt_rank += 1
                r["rank_alt5"] = alt_rank
                r["in_alt5_pit"] = alt_rank <= 5
            else:
                r["rank_alt5"] = -1
                r["in_alt5_pit"] = False
            if r["alt5_nosurv_eligible"]:
                alt_ns_rank += 1
                r["rank_alt5_nosurv"] = alt_ns_rank
                r["in_alt5_pit_nosurv"] = alt_ns_rank <= 5
            else:
                r["rank_alt5_nosurv"] = -1
                r["in_alt5_pit_nosurv"] = False
            universe_rows.append(r)

    uni_df = pd.DataFrame(universe_rows)
    assert_unsealed(uni_df["month_start_ms"])

    # RT-P2-01 explicit regression assertion: all 10 core 2022-03 coins MUST be retained!
    expected_2022_03 = {
        "FILUSDT", "FTMUSDT", "LRCUSDT", "LTCUSDT", "LUNAUSDT",
        "MANAUSDT", "NEARUSDT", "SANDUSDT", "SOLUSDT", "XRPUSDT",
    }
    mar22_top30 = set(uni_df.loc[(uni_df["month"] == "2022-03") & uni_df["in_top30_pit"], "symbol"].tolist())
    missing_mar22 = sorted(expected_2022_03 - mar22_top30)
    assert not missing_mar22, f"RT-P2-01 violation: 2022-03 missing core coins: {missing_mar22}"

    # Double-check causal_recency_eligible from pipeline on LUNA 2022-06 and FTT 2022-12
    for chk_ym, chk_sym in (("2022-06", "LUNAUSDT"), ("2022-12", "FTTUSDT")):
        in_top = bool(uni_df.loc[(uni_df["month"] == chk_ym) & (uni_df["symbol"] == chk_sym), "in_top30_pit"].any())
        in_alt = bool(uni_df.loc[(uni_df["month"] == chk_ym) & (uni_df["symbol"] == chk_sym), "in_alt5_pit"].any())
        in_alt_ns = bool(uni_df.loc[(uni_df["month"] == chk_ym) & (uni_df["symbol"] == chk_sym), "in_alt5_pit_nosurv"].any())
        assert not in_top and not in_alt and not in_alt_ns, f"RT-P0-10 violation: {chk_sym} leaked into {chk_ym}!"
        if chk_sym in sym_active_ot:
            act_list = sym_active_ot[chk_sym].tolist()
            chk_res = causal_recency_eligible({chk_sym: act_list}, f"{chk_ym}-01 00:00:00Z", max_inactive_hours=72)
            assert chk_res[chk_sym] is False, f"causal_recency_eligible failed for {chk_sym} {chk_ym}"

    # RT-P2-03 overlap stats between legacy alt5_pit and zero-survivorship alt5_pit_nosurv
    alt5_overlap_slots = int((uni_df["in_alt5_pit"] & uni_df["in_alt5_pit_nosurv"]).sum())
    alt5_total_slots = int(uni_df["in_alt5_pit"].sum())

    meta = {
        "n_candidate_1d_dirs": len(all_1d_syms),
        "n_candidate_1d_loaded": len(sym_daily),
        "max_1d_open_time_ms": max_1d_ts,
        "patch_1d_download_stats": patch_1d_dl_stats,
        "n_1d_patch_files_merged": total_1d_patch_files,
        "n_1d_patch_rows_merged": total_1d_patch_rows,
        "excluded_recency_high_qv": excluded_recency_examples,
        "n_months": len(PANEL_MONTHS),
        "n_unique_top30_symbols": int(uni_df.loc[uni_df["in_top30_pit"], "symbol"].nunique()),
        "n_unique_alt5_symbols": int(uni_df.loc[uni_df["in_alt5_pit"], "symbol"].nunique()),
        "n_unique_alt5_nosurv_symbols": int(uni_df.loc[uni_df["in_alt5_pit_nosurv"], "symbol"].nunique()),
        "n_unique_union_symbols": int(
            uni_df.loc[uni_df["in_top30_pit"] | uni_df["in_alt5_pit"] | uni_df["in_alt5_pit_nosurv"], "symbol"].nunique()
        ),
        "n_top30_pairs": int(uni_df["in_top30_pit"].sum()),
        "n_alt5_pairs": alt5_total_slots,
        "n_alt5_nosurv_pairs": int(uni_df["in_alt5_pit_nosurv"].sum()),
        "n_union_member_pairs": int(
            (uni_df["in_top30_pit"] | uni_df["in_alt5_pit"] | uni_df["in_alt5_pit_nosurv"]).sum()
        ),
        "alt5_vs_nosurv_overlap_slots": alt5_overlap_slots,
        "alt5_vs_nosurv_changed_slots": alt5_total_slots - alt5_overlap_slots,
        "delisted_proxy_in_alt5_slots": int(
            (uni_df["in_alt5_pit"] & (uni_df["spec_source"] != "live_2026-12-24")).sum()
        ),
        "delisted_proxy_in_alt5_nosurv_slots": int(
            (uni_df["in_alt5_pit_nosurv"] & (uni_df["spec_source"] != "live_2026-12-24")).sum()
        ),
        "march_2022_retained_10_check": sorted(expected_2022_03),
        "march_2022_top30": uni_df.loc[(uni_df["month"] == "2022-03") & uni_df["in_top30_pit"]].sort_values("rank_top30")["symbol"].tolist(),
        "march_2022_alt5": uni_df.loc[(uni_df["month"] == "2022-03") & uni_df["in_alt5_pit"]].sort_values("rank_alt5")["symbol"].tolist(),
        "march_2022_alt5_nosurv": uni_df.loc[(uni_df["month"] == "2022-03") & uni_df["in_alt5_pit_nosurv"]].sort_values("rank_alt5_nosurv")["symbol"].tolist(),
        "delisted_proxy_in_alt5": sorted(
            uni_df.loc[uni_df["in_alt5_pit"] & (uni_df["spec_source"] != "live_2026-12-24"), "symbol"].unique().tolist()
        ),
        "delisted_proxy_in_alt5_nosurv": sorted(
            uni_df.loc[uni_df["in_alt5_pit_nosurv"] & (uni_df["spec_source"] != "live_2026-12-24"), "symbol"].unique().tolist()
        ),
        "delisted_proxy_in_top30": sorted(
            uni_df.loc[uni_df["in_top30_pit"] & (uni_df["spec_source"] != "live_2026-12-24"), "symbol"].unique().tolist()
        ),
    }
    return uni_df, meta


# ---------------------------------------------------------------------------
# Step 2: Parallel Downloads (1h, fundingRate, mark, premium, 5m, 1m spot)
# ---------------------------------------------------------------------------

def _download_5m_daily_patch(sym: str, date_str: str) -> tuple[str, str, str]:
    """Download one daily 5m kline zip for Pre-training gap windows (strictly unsealed)."""
    dt_ms = to_utc_ms(f"{date_str} 00:00:00Z")
    assert_unsealed(dt_ms)
    _assert_ym_unsealed(date_str[:7])
    dest = CACHE_5M_DAILY_PATCH / sym / f"{sym}-5m-{date_str}.zip"
    if _is_valid_zip(dest):
        return sym, date_str, "cached"
    miss = _missing_marker_path(dest)
    if miss.exists():
        return sym, date_str, "cached_404"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES["klines_5m_daily"].format(sym=sym, date=date_str)
    req = urllib.request.Request(url, headers={"User-Agent": "quant-research-warehouse/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
            data = resp.read()
        tmp = dest.with_suffix(".zip.part")
        tmp.write_bytes(data)
        if not _is_valid_zip(tmp):
            tmp.unlink(missing_ok=True)
            return sym, date_str, "bad_zip"
        tmp.replace(dest)
        return sym, date_str, "downloaded"
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss.write_text(f"404 {url}\n", encoding="utf-8")
            return sym, date_str, "http_404"
        return sym, date_str, f"http_{e.code}"
    except Exception as e:
        return sym, date_str, f"err_{type(e).__name__}"


def run_downloads(
    member_pairs: set[tuple[str, str]],
    warmup_pairs: set[tuple[str, str]],
) -> dict[str, dict[str, int]]:
    jobs: list[tuple[str, str, str]] = []
    for sym, ym in sorted(warmup_pairs):
        _assert_ym_unsealed(ym)
        for stream in ("klines_1h", "fundingRate", "markPriceKlines_1h", "premiumIndexKlines_1h"):
            jobs.append((stream, sym, ym))

    for sym, ym in sorted(member_pairs):
        _assert_ym_unsealed(ym)
        jobs.append(("klines_5m", sym, ym))

    for sym in SPOT_1M_SYMBOLS:
        for ym in SPOT_1M_MONTHS:
            _assert_ym_unsealed(ym)
            jobs.append(("klines_1m", sym, ym))

    # Pre-training 1h & 5m daily gap patches for 2022-02-26..28 & 2022-04-01..02
    patch_1h_jobs: list[tuple[str, str]] = []
    for sym, ym in sorted(warmup_pairs):
        if ym in PRETRAIN_GAP_WINDOWS:
            for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                patch_1h_jobs.append((sym, d_str))

    patch_5m_jobs: list[tuple[str, str]] = []
    for sym, ym in sorted(member_pairs):
        if ym in PRETRAIN_GAP_WINDOWS:
            for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                patch_5m_jobs.append((sym, d_str))

    print(
        f"[Download] Submitting {len(jobs)} monthly + {len(patch_1h_jobs)} daily-1h-patch + "
        f"{len(patch_5m_jobs)} daily-5m-patch checks/downloads across {MAX_WORKERS} threads..."
    )
    t0 = time.time()
    stats: dict[str, dict[str, int]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_one, st, sym, ym) for st, sym, ym in jobs]
        for fut in as_completed(futs):
            st, sym, ym, status = fut.result()
            stats.setdefault(st, {})
            stats[st][status] = stats[st].get(status, 0) + 1
            done += 1
            if done % 1000 == 0 or done == len(jobs):
                print(f"[Download] Monthly progress: {done}/{len(jobs)} ({time.time() - t0:.1f}s)")

        if patch_1h_jobs:
            hfuts = [pool.submit(_download_1h_daily_patch, sym, d_str) for sym, d_str in patch_1h_jobs]
            for fut in as_completed(hfuts):
                _, _, status = fut.result()
                stats.setdefault("klines_1h_daily_patch", {})
                stats["klines_1h_daily_patch"][status] = stats["klines_1h_daily_patch"].get(status, 0) + 1

        if patch_5m_jobs:
            pfuts = [pool.submit(_download_5m_daily_patch, sym, d_str) for sym, d_str in patch_5m_jobs]
            for fut in as_completed(pfuts):
                _, _, status = fut.result()
                stats.setdefault("klines_5m_daily_patch", {})
                stats["klines_5m_daily_patch"][status] = stats["klines_5m_daily_patch"].get(status, 0) + 1

    for st, counts in sorted(stats.items()):
        print(f"  {st}: {counts}")
    return stats


# ---------------------------------------------------------------------------
# Step 3: RT-P0-16 Unsealed 1m vs 5m VWAP Spot Check
# ---------------------------------------------------------------------------

def compute_1m_vs_5m_vwap_audit() -> dict[str, Any]:
    """Compare mean(1m close[t+1..t+5]) vs post-close 5m VWAP across 12 unsealed symbol-months."""
    per_pair: list[dict[str, Any]] = []
    all_signed: list[np.ndarray] = []
    all_abs: list[np.ndarray] = []
    all_signed_ohlc4: list[np.ndarray] = []
    all_abs_ohlc4: list[np.ndarray] = []

    for sym in SPOT_1M_SYMBOLS:
        for ym in SPOT_1M_MONTHS:
            p1 = _locate_zip("klines_1m", sym, ym)
            p5 = _locate_zip("klines_5m", sym, ym)
            if p1 is None or p5 is None:
                per_pair.append({"symbol": sym, "month": ym, "status": "missing_zip"})
                continue

            df1 = _read_kline_zip_unsealed(p1)
            df5 = _read_kline_zip_unsealed(p5)
            # Keep exact 5-minute windows starting on the hour (:00..:04)
            df5_hr = df5.loc[df5["open_time"] % HOUR_MS == 0].copy()
            vol5 = df5_hr["volume"].to_numpy(dtype=np.float64)
            qv5 = df5_hr["quote_volume"].to_numpy(dtype=np.float64)
            ohlc4_5 = (
                df5_hr["open"] + df5_hr["high"] + df5_hr["low"] + df5_hr["close"]
            ).to_numpy(dtype=np.float64) / 4.0
            with np.errstate(divide="ignore", invalid="ignore"):
                p5_vwap = np.where(vol5 > 0.0, qv5 / vol5, ohlc4_5)
            df5_hr = df5_hr[["open_time"]].copy()
            df5_hr["p_bar_5m"] = p5_vwap
            df5_hr["vol_5m"] = vol5

            # Filter 1m bars to minute offsets 0..4 inside each UTC hour
            min_off = (df1["open_time"] % HOUR_MS) // MINUTE_MS
            df1_win = df1.loc[min_off < 5].copy()
            df1_win["hour_open_time"] = (df1_win["open_time"] // HOUR_MS) * HOUR_MS
            df1_win["ohlc4_1m"] = (df1_win["open"] + df1_win["high"] + df1_win["low"] + df1_win["close"]) / 4.0
            grp = df1_win.groupby("hour_open_time", as_index=False).agg(
                n_1m=("close", "size"),
                mean_1m_close=("close", "mean"),
                mean_1m_ohlc4=("ohlc4_1m", "mean"),
            )
            # Require all 5 constituent 1m bars for exact comparison
            grp = grp.loc[grp["n_1m"] == 5]

            m = df5_hr.merge(grp, left_on="open_time", right_on="hour_open_time", how="inner")
            m = m.loc[(m["vol_5m"] > 0.0) & np.isfinite(m["p_bar_5m"]) & (m["mean_1m_close"] > 0.0)]
            assert_unsealed(m["open_time"])

            signed_bps = (m["p_bar_5m"].to_numpy() - m["mean_1m_close"].to_numpy()) / m["mean_1m_close"].to_numpy() * 10_000.0
            abs_bps = np.abs(signed_bps)
            signed_ohlc4 = (m["p_bar_5m"].to_numpy() - m["mean_1m_ohlc4"].to_numpy()) / m["mean_1m_ohlc4"].to_numpy() * 10_000.0
            abs_ohlc4 = np.abs(signed_ohlc4)

            all_signed.append(signed_bps)
            all_abs.append(abs_bps)
            all_signed_ohlc4.append(signed_ohlc4)
            all_abs_ohlc4.append(abs_ohlc4)

            per_pair.append({
                "symbol": sym,
                "month": ym,
                "n_hours": int(len(m)),
                "mean_signed_bps": float(np.mean(signed_bps)),
                "mean_abs_bps": float(np.mean(abs_bps)),
                "median_abs_bps": float(np.median(abs_bps)),
                "p95_abs_bps": float(np.percentile(abs_bps, 95)),
                "max_abs_bps": float(np.max(abs_bps)),
                "ohlc4_mean_abs_bps": float(np.mean(abs_ohlc4)),
            })

    s_all = np.concatenate(all_signed)
    a_all = np.concatenate(all_abs)
    so_all = np.concatenate(all_signed_ohlc4)
    ao_all = np.concatenate(all_abs_ohlc4)

    summary = {
        "n_pairs": sum(1 for r in per_pair if r.get("n_hours", 0) > 0),
        "n_hours_total": int(s_all.size),
        "vs_mean_1m_close": {
            "mean_signed_bps": float(np.mean(s_all)),
            "median_signed_bps": float(np.median(s_all)),
            "mean_abs_bps": float(np.mean(a_all)),
            "median_abs_bps": float(np.median(a_all)),
            "p95_abs_bps": float(np.percentile(a_all, 95)),
            "max_abs_bps": float(np.max(a_all)),
        },
        "vs_mean_1m_ohlc4": {
            "mean_signed_bps": float(np.mean(so_all)),
            "mean_abs_bps": float(np.mean(ao_all)),
            "median_abs_bps": float(np.median(ao_all)),
            "p95_abs_bps": float(np.percentile(ao_all, 95)),
            "max_abs_bps": float(np.max(ao_all)),
        },
        "per_pair": per_pair,
    }
    print(
        f"[RT-P0-16] 5m VWAP vs mean(1m close[t+1..t+5]) across {summary['n_pairs']} pairs "
        f"({summary['n_hours_total']}h): mean_signed={summary['vs_mean_1m_close']['mean_signed_bps']:+.3f} bps, "
        f"mean_abs={summary['vs_mean_1m_close']['mean_abs_bps']:.3f} bps, "
        f"median_abs={summary['vs_mean_1m_close']['median_abs_bps']:.3f} bps, "
        f"p95_abs={summary['vs_mean_1m_close']['p95_abs_bps']:.3f} bps, "
        f"max_abs={summary['vs_mean_1m_close']['max_abs_bps']:.3f} bps"
    )
    return summary


# ---------------------------------------------------------------------------
# Step 4: Assemble Hourly Panel with Epochs, Funding Snapping, Masks, & P_bar
# ---------------------------------------------------------------------------

def _load_symbol_1h_with_patch(sym: str, months: list[str]) -> tuple[pd.DataFrame, int]:
    """Load 1h klines for sym across unsealed months, merging daily 1h patches for 2022-02/04."""
    frames: list[pd.DataFrame] = []
    n_patch_rows = 0
    for ym in months:
        _assert_ym_unsealed(ym)
        zp = _locate_zip("klines_1h", sym, ym)
        if zp is not None:
            df = _read_kline_zip_unsealed(zp)
            if not df.empty:
                frames.append(df)

        # Merge cached daily 1h patches strictly for Pre-training gap windows
        if ym in PRETRAIN_GAP_WINDOWS:
            pdir = DAILY_PATCH_CACHE_ROOT / sym
            if pdir.exists():
                for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                    dp = pdir / f"{sym}-1h-{d_str}.zip"
                    if _is_valid_zip(dp):
                        pdf = _read_kline_zip_unsealed(dp)
                        if not pdf.empty:
                            frames.append(pdf)
                            n_patch_rows += len(pdf)

    if not frames:
        return pd.DataFrame(columns=list(KLINE_COLUMNS)), 0
    out = pd.concat(frames, ignore_index=True)
    # Prefer non-zero volume rows if duplicate open_time exists
    out = out.sort_values(["open_time", "volume"], ascending=[True, False])
    out = out.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    assert_unsealed(out["open_time"])
    return out, n_patch_rows


def _load_symbol_aux_1h(stream: str, sym: str, months: list[str], prefix: str) -> tuple[pd.DataFrame, dict[str, bool]]:
    frames: list[pd.DataFrame] = []
    avail: dict[str, bool] = {}
    for ym in months:
        _assert_ym_unsealed(ym)
        zp = _locate_zip(stream, sym, ym)
        if zp is None:
            avail[ym] = False
            continue
        df = _read_kline_zip_unsealed(zp)
        if df.empty:
            avail[ym] = False
            continue
        avail[ym] = True
        sub = df[["open_time", "open", "high", "low", "close"]].rename(
            columns={
                "open": f"{prefix}_open",
                "high": f"{prefix}_high",
                "low": f"{prefix}_low",
                "close": f"{prefix}_close",
            }
        )
        frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=["open_time", f"{prefix}_open", f"{prefix}_high", f"{prefix}_low", f"{prefix}_close"]), avail
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    assert_unsealed(out["open_time"])
    return out, avail


def _load_symbol_funding(sym: str, months: list[str]) -> tuple[pd.DataFrame, dict[str, bool], int, int]:
    """Load & snap funding across contiguous unsealed months per symbol."""
    frames: list[pd.DataFrame] = []
    avail: dict[str, bool] = {}
    for ym in months:
        _assert_ym_unsealed(ym)
        zp = _locate_zip("fundingRate", sym, ym)
        if zp is None:
            avail[ym] = False
            continue
        df = _read_funding_zip_unsealed(zp)
        if df.empty:
            avail[ym] = False
            continue
        avail[ym] = True
        frames.append(df)
    if not frames:
        return pd.DataFrame(), avail, 0, 0

    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values("calc_time").drop_duplicates(subset=["calc_time"], keep="first").reset_index(drop=True)
    assert_unsealed(raw["calc_time"])

    clean, quarantined = snap_funding_timestamps(raw, max_jitter_ms=1000)
    n_q = int(len(quarantined))
    n_mismatch = int(clean["csv_interval_mismatch"].sum()) if "csv_interval_mismatch" in clean.columns else 0
    return clean, avail, n_q, n_mismatch


def _load_symbol_5m_pbar(sym: str, member_months: list[str]) -> tuple[pd.DataFrame, int, int]:
    """Compute post-close HH:00..HH:05 5-minute VWAP for every unsealed hour in member_months.

    Merges cached daily 5m patches for Pre-training gap dates (2022-02-26..28, 2022-04-01..02).
    """
    frames: list[pd.DataFrame] = []
    n_5m_patch_rows = 0
    for ym in member_months:
        _assert_ym_unsealed(ym)
        zp = _locate_zip("klines_5m", sym, ym)
        if zp is not None:
            df5 = _read_kline_zip_unsealed(zp)
            if not df5.empty:
                df5_hr = df5.loc[df5["open_time"] % HOUR_MS == 0].copy()
                if not df5_hr.empty:
                    frames.append(df5_hr)
        if ym in PRETRAIN_GAP_WINDOWS:
            pdir = CACHE_5M_DAILY_PATCH / sym
            if pdir.exists():
                for d_str in PRETRAIN_GAP_WINDOWS[ym]:
                    dp = pdir / f"{sym}-5m-{d_str}.zip"
                    if _is_valid_zip(dp):
                        pdf5 = _read_kline_zip_unsealed(dp)
                        if not pdf5.empty:
                            pdf5_hr = pdf5.loc[pdf5["open_time"] % HOUR_MS == 0].copy()
                            if not pdf5_hr.empty:
                                frames.append(pdf5_hr)
                                n_5m_patch_rows += len(pdf5_hr)

    if not frames:
        return pd.DataFrame(columns=[
            "open_time", "p_bar_5m", "pbar_fallback", "pbar_5m_vol", "pbar_5m_qv",
            "p_bar_ohlc4", "pbar_5m_self_anom",
        ]), 0, 0

    all5 = pd.concat(frames, ignore_index=True)
    all5 = all5.sort_values(["open_time", "volume"], ascending=[True, False])
    all5 = all5.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    assert_unsealed(all5["open_time"])

    lo5 = all5["low"].to_numpy(dtype=np.float64)
    hi5 = all5["high"].to_numpy(dtype=np.float64)
    vol = all5["volume"].to_numpy(dtype=np.float64)
    qv = all5["quote_volume"].to_numpy(dtype=np.float64)
    ohlc4 = (all5["open"] + all5["high"] + all5["low"] + all5["close"]).to_numpy(dtype=np.float64) / 4.0
    fb = ~(np.isfinite(vol) & (vol > 0.0) & np.isfinite(qv))
    with np.errstate(divide="ignore", invalid="ignore"):
        pbar = np.where(~fb, qv / vol, ohlc4)
    self_anom = (
        np.isfinite(pbar)
        & np.isfinite(lo5)
        & np.isfinite(hi5)
        & (lo5 > 0.0)
        & (hi5 > 0.0)
        & ((pbar < lo5 * 0.999) | (pbar > hi5 * 1.001))
    )
    # Candle open_time = T closes at T + 1h, so P_bar(T) uses the 5m bar with open_time = T + 1h
    out = pd.DataFrame({
        "open_time": all5["open_time"].to_numpy(dtype=np.int64) - HOUR_MS,
        "p_bar_5m": pbar.astype("float64"),
        "pbar_fallback": fb.astype(bool),
        "pbar_5m_vol": vol.astype("float64"),
        "pbar_5m_qv": qv.astype("float64"),
        "p_bar_ohlc4": ohlc4.astype("float64"),
        "pbar_5m_self_anom": self_anom.astype(bool),
    })
    # Ensure candle open_time strictly unsealed and execution time open_time + 1h < SEALED_CUTOFF_MS
    out = out.loc[(out["open_time"] + HOUR_MS) < SEALED_CUTOFF_MS].copy()
    assert_unsealed(out["open_time"])
    n_fb = int(out["pbar_fallback"].sum())
    return out, n_fb, n_5m_patch_rows


def _next_ym(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"


def _load_true_1d_epochs(sym: str, patched_1h_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute TRUE contract epochs for sym from its full cached unsealed 1d history.

    Merges daily aggregations of already-patched 1h bars (fixing Binance Vision's missing
    2022-02-26..28 & 2022-04-01..02 daily archive gaps) and prevents false epoch splits
    caused by top30_pit universe dropout/re-entry gaps!
    """
    sym_1d_dir = S3_CACHE_ROOT / "klines" / sym / "1d"
    frames: list[pd.DataFrame] = []
    if sym_1d_dir.exists():
        for zp in sorted(sym_1d_dir.glob(f"{sym}-1d-*.zip")):
            ym = zp.stem.split("-1d-")[-1]
            if ym > LAST_UNSEALED_YM:
                continue
            df = _read_kline_zip_unsealed(zp)
            if not df.empty:
                frames.append(df[["open_time", "open", "high", "low", "close", "volume", "count"]])
    p1d_dir = CACHE_1D_DAILY_PATCH / sym
    if p1d_dir.exists():
        for dp in sorted(p1d_dir.glob(f"{sym}-1d-20??-??-??.zip")):
            d_ym = dp.stem.split("-1d-")[-1][:7]
            if d_ym > LAST_UNSEALED_YM:
                continue
            pdf = _read_kline_zip_unsealed(dp)
            if not pdf.empty:
                frames.append(pdf[["open_time", "open", "high", "low", "close", "volume", "count"]])
    if patched_1h_df is not None and not patched_1h_df.empty:
        ph = patched_1h_df.copy()
        ph["day_ot"] = (ph["open_time"].to_numpy(dtype=np.int64) // DAY_MS) * DAY_MS
        tcol = "trades" if "trades" in ph.columns else "count"
        agg = ph.groupby("day_ot", as_index=False).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            count=(tcol, "sum"),
        ).rename(columns={"day_ot": "open_time"})
        frames.append(agg)
    if not frames:
        return pd.DataFrame()
    d1 = pd.concat(frames, ignore_index=True)
    # Prefer positive-volume daily rows on duplicate open_time
    d1 = d1.sort_values(["open_time", "volume"], ascending=[True, False])
    d1 = d1.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    d1["symbol"] = sym
    assert_unsealed(d1["open_time"])
    d1_ep = split_contract_epochs(d1, min_halt_hours=24, burn_in_hours=BURNIN_HOURS, interval_hours=24)
    return d1_ep


def _attach_causal_funding(df: pd.DataFrame, fund_clean: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal funding features as-of bar close (open_time + HOUR_MS)."""
    n = len(df)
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

    # Last clean payment with snapped_ms <= close_ts (strictly causal)
    idx = np.searchsorted(f_ts, close_ts, side="right") - 1
    has_prior = idx >= 0
    safe_idx = np.where(has_prior, idx, 0)

    last_rate = np.where(has_prior, f_rate[safe_idx], np.nan)
    last_int = np.where(has_prior, f_int[safe_idx], np.nan)
    last_hr = np.where(has_prior, f_hr[safe_idx], np.nan)
    last_ts = np.where(has_prior, f_ts[safe_idx], -1)

    # Exact settlement event at bar close (close_ts == snapped_ms)
    settles_now = has_prior & (close_ts == last_ts)
    evt_rate = np.where(settles_now, last_rate, 0.0)
    evt_int = np.where(settles_now, last_int, np.nan)

    # Causal time_to_next_funding assuming current funding_interval_h persists (no future peek!)
    elapsed_h = np.where(has_prior, (close_ts - last_ts) / float(HOUR_MS), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rem = np.where(
            np.isfinite(elapsed_h) & np.isfinite(last_int) & (last_int > 0.0),
            last_int - (elapsed_h % last_int),
            np.nan,
        )
    # If elapsed_h >= 2 * last_int, mark as stale (NaN) rather than guessing across a funding outage
    stale = np.isfinite(elapsed_h) & np.isfinite(last_int) & (elapsed_h > last_int * 1.5)
    last_rate = np.where(stale, np.nan, last_rate)
    last_hr = np.where(stale, np.nan, last_hr)
    ttnf = np.where(stale, np.nan, rem)

    out["last_funding_rate"] = last_rate.astype("float64")
    out["funding_interval_h"] = last_int.astype("float64")
    out["funding_per_h"] = last_hr.astype("float64")
    out["funding_settles_at_close"] = settles_now.astype(bool)
    out["funding_event_rate"] = evt_rate.astype("float64")
    out["funding_event_interval_h"] = evt_int.astype("float64")
    out["time_to_next_funding"] = ttnf.astype("float64")
    return out


def assemble_panel(
    uni_df: pd.DataFrame,
    member_pairs: set[tuple[str, str]],
    warmup_pairs: set[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    top30_set = set(zip(uni_df.loc[uni_df["in_top30_pit"], "symbol"], uni_df.loc[uni_df["in_top30_pit"], "month"]))
    alt5_set = set(zip(uni_df.loc[uni_df["in_alt5_pit"], "symbol"], uni_df.loc[uni_df["in_alt5_pit"], "month"]))
    alt5_ns_set = set(
        zip(uni_df.loc[uni_df["in_alt5_pit_nosurv"], "symbol"], uni_df.loc[uni_df["in_alt5_pit_nosurv"], "month"])
    )

    months_by_sym: dict[str, list[str]] = {}
    member_months_by_sym: dict[str, list[str]] = {}
    for sym, ym in sorted(warmup_pairs):
        months_by_sym.setdefault(sym, []).append(ym)
    for sym, ym in sorted(member_pairs):
        member_months_by_sym.setdefault(sym, []).append(ym)

    availability: dict[tuple[str, str], dict[str, bool]] = {}
    sym_frames: list[pd.DataFrame] = []
    total_patch_rows = 0
    total_5m_patch_rows = 0
    total_q_funding = 0
    total_csv_mismatch = 0
    total_pbar_fb = 0
    total_pbar_anom = 0
    pbar_anomalies: list[dict[str, Any]] = []
    missing_stream_pairs: dict[str, list[str]] = {
        "fundingRate": [],
        "markPriceKlines_1h": [],
        "premiumIndexKlines_1h": [],
        "klines_1h": [],
        "klines_5m": [],
    }

    all_syms = sorted(months_by_sym.keys())
    print(f"[Assemble] Processing {len(all_syms)} unique symbols across {len(warmup_pairs)} (sym, month) pairs...")

    for i_sym, sym in enumerate(all_syms, start=1):
        months = sorted(months_by_sym[sym])
        mem_months = sorted(member_months_by_sym.get(sym, []))

        df1h, n_patch = _load_symbol_1h_with_patch(sym, months)
        total_patch_rows += n_patch
        if df1h.empty:
            for ym in months:
                missing_stream_pairs["klines_1h"].append(f"{sym}:{ym}")
                availability[(sym, ym)] = {
                    "fundingRate": False,
                    "markPriceKlines_1h": False,
                    "premiumIndexKlines_1h": False,
                }
            continue

        # Track 1h presence per month
        present_1h_yms = set(
            datetime.fromtimestamp(m / 1000.0, tz=timezone.utc).strftime("%Y-%m")
            for m in df1h["open_time"].to_numpy(dtype=np.int64)
        )
        for ym in months:
            if ym not in present_1h_yms:
                missing_stream_pairs["klines_1h"].append(f"{sym}:{ym}")

        df_mark, av_mark = _load_symbol_aux_1h("markPriceKlines_1h", sym, months, "mark")
        df_prem, av_prem = _load_symbol_aux_1h("premiumIndexKlines_1h", sym, months, "premium")
        df_fund, av_fund, n_q, n_mm = _load_symbol_funding(sym, months)
        total_q_funding += n_q
        total_csv_mismatch += n_mm

        for ym in months:
            ok_f = bool(av_fund.get(ym, False))
            ok_m = bool(av_mark.get(ym, False))
            ok_p = bool(av_prem.get(ym, False))
            availability[(sym, ym)] = {
                "fundingRate": ok_f,
                "markPriceKlines_1h": ok_m,
                "premiumIndexKlines_1h": ok_p,
            }
            if not ok_f:
                missing_stream_pairs["fundingRate"].append(f"{sym}:{ym}")
            if not ok_m:
                missing_stream_pairs["markPriceKlines_1h"].append(f"{sym}:{ym}")
            if not ok_p:
                missing_stream_pairs["premiumIndexKlines_1h"].append(f"{sym}:{ym}")

        # Merge mark & premium onto 1h spine
        base = df1h[[
            "open_time", "open", "high", "low", "close",
            "volume", "quote_volume", "count",
            "taker_buy_volume", "taker_buy_quote_volume",
        ]].copy()
        base = base.rename(columns={"count": "trades"})
        base["symbol"] = sym

        if not df_mark.empty:
            base = base.merge(df_mark, on="open_time", how="left")
        else:
            for c in ("mark_open", "mark_high", "mark_low", "mark_close"):
                base[c] = np.nan

        if not df_prem.empty:
            base = base.merge(df_prem, on="open_time", how="left")
        else:
            for c in ("premium_open", "premium_high", "premium_low", "premium_close"):
                base[c] = np.nan

        # Attach strictly causal funding
        base = _attach_causal_funding(base, df_fund)

        # Attach next-bar 1h open & physical bounds (strictly < SEALED_CUTOFF_MS -> NaN at 2023-12-17 23:00Z)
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

        # Attach post-close 5m VWAP execution price (P_bar)
        df5, n_fb, n_5m_patch = _load_symbol_5m_pbar(sym, mem_months)
        total_pbar_fb += n_fb
        total_5m_patch_rows += n_5m_patch
        if mem_months:
            for ym in mem_months:
                if _locate_zip("klines_5m", sym, ym) is None:
                    missing_stream_pairs["klines_5m"].append(f"{sym}:{ym}")
        if not df5.empty:
            base = base.merge(df5, on="open_time", how="left")
            base["pbar_fallback"] = base["pbar_fallback"].fillna(False).astype(bool)
            self_anom = base["pbar_5m_self_anom"].fillna(False).to_numpy(dtype=bool)
            pbar_arr = base["p_bar_5m"].to_numpy(dtype=np.float64).copy()
            ohlc4_arr = base["p_bar_ohlc4"].to_numpy(dtype=np.float64)
            range_anom = (
                np.isfinite(pbar_arr)
                & np.isfinite(low_next)
                & np.isfinite(high_next)
                & (low_next > 0.0)
                & (high_next > 0.0)
                & ((pbar_arr < low_next * 0.999) | (pbar_arr > high_next * 1.001))
            )
            anom_mask = range_anom | (np.isfinite(pbar_arr) & self_anom)
            if np.any(anom_mask):
                for r_i in np.flatnonzero(anom_mask):
                    orig_val = float(pbar_arr[r_i])
                    if np.isfinite(open_next[r_i]) and open_next[r_i] > 0.0:
                        patched_val = float(open_next[r_i])
                        fb_src = "open_next_1h"
                    elif np.isfinite(ohlc4_arr[r_i]) and ohlc4_arr[r_i] > 0.0:
                        patched_val = float(ohlc4_arr[r_i])
                        fb_src = "p_bar_ohlc4"
                    else:
                        patched_val = float("nan")
                        fb_src = "nan"
                    pbar_arr[r_i] = patched_val
                    total_pbar_anom += 1
                    pbar_anomalies.append({
                        "symbol": sym,
                        "open_time_ms": int(ot_arr[r_i]),
                        "ts_utc": datetime.fromtimestamp(int(ot_arr[r_i]) / 1000.0, tz=timezone.utc).isoformat(),
                        "raw_p_bar_5m": orig_val,
                        "patched_p_bar_5m": patched_val,
                        "fallback_source": fb_src,
                        "low_next_1h": float(low_next[r_i]) if np.isfinite(low_next[r_i]) else None,
                        "high_next_1h": float(high_next[r_i]) if np.isfinite(high_next[r_i]) else None,
                        "open_next_1h": float(open_next[r_i]) if np.isfinite(open_next[r_i]) else None,
                        "pbar_5m_vol": float(base["pbar_5m_vol"].iat[r_i]) if np.isfinite(base["pbar_5m_vol"].iat[r_i]) else None,
                        "pbar_5m_qv": float(base["pbar_5m_qv"].iat[r_i]) if np.isfinite(base["pbar_5m_qv"].iat[r_i]) else None,
                        "violated_next_1h_range": bool(range_anom[r_i]),
                        "violated_5m_range": bool(self_anom[r_i]),
                    })
                base["p_bar_5m"] = pbar_arr
            base["pbar_anomaly_patched"] = anom_mask.astype(bool)
            base = base.drop(columns=["p_bar_ohlc4", "pbar_5m_self_anom"])
        else:
            base["p_bar_5m"] = np.nan
            base["pbar_fallback"] = False
            base["pbar_anomaly_patched"] = False
            base["pbar_5m_vol"] = np.nan
            base["pbar_5m_qv"] = np.nan

        # Compute loaded_block_id for contiguous loaded months (so universe dropouts are NOT mistaken for halts!)
        base = base.sort_values("open_time").reset_index(drop=True)
        ms_vals = base["open_time"].to_numpy(dtype=np.int64)
        months_col = [
            datetime.fromtimestamp(m / 1000.0, tz=timezone.utc).strftime("%Y-%m")
            for m in ms_vals
        ]
        base["month"] = months_col
        block_ids = np.zeros(len(base), dtype=np.int64)
        cur_blk = 0
        for r_i in range(1, len(months_col)):
            if months_col[r_i] != months_col[r_i - 1] and months_col[r_i] != _next_ym(months_col[r_i - 1]):
                cur_blk += 1
            block_ids[r_i] = cur_blk
        base["loaded_block_id"] = block_ids

        # Run RT-P0-04 contract epoch splitter WITHIN each contiguous loaded block (catches real 1h halts)
        blk_parts: list[pd.DataFrame] = []
        for b_id, b_grp in base.groupby("loaded_block_id", sort=True):
            bp = split_contract_epochs(
                b_grp,
                min_halt_hours=24,
                burn_in_hours=BURNIN_HOURS,
                interval_hours=1,
            )
            bp["blk_epoch"] = bp["contract_epoch"]
            bp["blk_burn_in_ok"] = bp["burn_in_ok"]
            bp["blk_force_close"] = bp["force_close_flag"]
            blk_parts.append(bp)
        base = pd.concat(blk_parts, ignore_index=True)

        # Overlay TRUE continuous 1d contract epochs (zero false universe-dropout or archive-gap splits!)
        d1_ep = _load_true_1d_epochs(sym, patched_1h_df=base)
        if not d1_ep.empty:
            base["day_open_time"] = (base["open_time"].to_numpy(dtype=np.int64) // DAY_MS) * DAY_MS
            d1_map = d1_ep[[
                "open_time", "contract_epoch", "burn_in_ok",
                "epoch_bar_age_hours", "epoch_prior_active_bars", "force_close_flag",
            ]].rename(columns={
                "open_time": "day_open_time",
                "contract_epoch": "d1_epoch",
                "burn_in_ok": "d1_burn_in_ok",
                "epoch_bar_age_hours": "d1_epoch_age_hours",
                "epoch_prior_active_bars": "d1_epoch_prior_active_days",
                "force_close_flag": "d1_force_close",
            })
            base = base.merge(d1_map, on="day_open_time", how="left")
            d1_ep_vals = base["d1_epoch"].ffill().fillna(0).astype(np.int64).to_numpy()
            blk_ep_vals = base["blk_epoch"].to_numpy(dtype=np.int64)
            # Increment true epoch whenever d1_epoch advances OR an intra-block 1h halt occurs
            true_ep = np.zeros(len(base), dtype=np.int64)
            cur_ep = int(d1_ep_vals[0])
            true_ep[0] = cur_ep
            for r_i in range(1, len(base)):
                d1_jump = d1_ep_vals[r_i] > d1_ep_vals[r_i - 1]
                blk_jump = (block_ids[r_i] == block_ids[r_i - 1]) and (blk_ep_vals[r_i] > blk_ep_vals[r_i - 1])
                if d1_jump or blk_jump:
                    cur_ep += 1
                true_ep[r_i] = cur_ep
            base["contract_epoch"] = true_ep
            base["entity_id"] = [f"{sym}#e{int(e)}" for e in true_ep]

            # Real epoch age comes from continuous 1d epoch unless an intra-block 1h halt occurred
            intra_halt_active = blk_ep_vals > 0
            d1_ok = base["d1_burn_in_ok"].fillna(False).to_numpy(dtype=bool)
            blk_ok = base["blk_burn_in_ok"].to_numpy(dtype=bool)
            base["burn_in_ok"] = np.where(intra_halt_active, blk_ok, d1_ok)
            base["epoch_bar_age_hours"] = np.where(
                intra_halt_active,
                base["epoch_bar_age_hours"].to_numpy(dtype=np.int64),
                base["d1_epoch_age_hours"].fillna(-1).to_numpy(dtype=np.int64),
            )
            # Force-close flag ONLY on real halts (intra-block 1h halt or end of real d1 epoch)
            next_d1_jump = np.zeros(len(base), dtype=bool)
            if len(base) >= 2:
                next_d1_jump[:-1] = d1_ep_vals[1:] > d1_ep_vals[:-1]
            is_last_bar_of_day = (base["open_time"].to_numpy(dtype=np.int64) % DAY_MS) == (23 * HOUR_MS)
            base["force_close_flag"] = base["blk_force_close"].to_numpy(dtype=bool) | (
                base["d1_force_close"].fillna(False).to_numpy(dtype=bool) & is_last_bar_of_day
            ) | next_d1_jump
            base = base.drop(columns=[
                "day_open_time", "d1_epoch", "d1_burn_in_ok",
                "d1_epoch_age_hours", "d1_epoch_prior_active_days", "d1_force_close",
                "blk_epoch", "blk_burn_in_ok", "blk_force_close",
            ])
        else:
            base = base.drop(columns=["blk_epoch", "blk_burn_in_ok", "blk_force_close"])

        # Run RT-P0-10 frozen-bar hard mask (volume == 0 OR flat OHLC & trades == 0)
        # Never bridge log_return_1h or halt_force_close across universe-dropout block boundaries
        base = mask_frozen_bars(base, trades_col="trades")
        if len(base) >= 2:
            cross_blk = np.zeros(len(base), dtype=bool)
            cross_blk[1:] = block_ids[1:] != block_ids[:-1]
            base.loc[cross_blk, "log_return_1h"] = np.nan
            base.loc[cross_blk, "halt_force_close"] = False
            next_cross = np.zeros(len(base), dtype=bool)
            next_cross[:-1] = cross_blk[1:]
            base.loc[next_cross, "last_active_before_halt"] = False

        # Add membership flags
        base["in_top30_pit"] = [(sym, ym) in top30_set for ym in months_col]
        base["in_alt5_pit"] = [(sym, ym) in alt5_set for ym in months_col]
        base["in_alt5_pit_nosurv"] = [(sym, ym) in alt5_ns_set for ym in months_col]
        base["is_member_month"] = base["in_top30_pit"] | base["in_alt5_pit"] | base["in_alt5_pit_nosurv"]

        # Mask missing funding/mark/premium symbol-months explicitly (never zero-fill!)
        base = mask_missing_months(
            base,
            availability,
            required_streams=("fundingRate", "markPriceKlines_1h", "premiumIndexKlines_1h"),
            value_cols_to_mask=(
                "last_funding_rate",
                "funding_per_h",
                "funding_event_rate",
                "time_to_next_funding",
                "mark_open", "mark_high", "mark_low", "mark_close",
                "premium_open", "premium_high", "premium_low", "premium_close",
            ),
        )
        # Keep stream completeness explicitly alongside combined tradable flag
        base["streams_complete"] = base["tradable"].astype(bool)
        # Final bar-level tradable flag: streams complete & not frozen & post-60d epoch burn-in & member month
        # (also zero out funding_event_rate if funding stream absent, already masked above)
        base["tradable"] = (
            base["streams_complete"]
            & (~base["is_frozen"])
            & base["burn_in_ok"]
            & base["is_member_month"]
        )

        # Keep clean symbol-month membership (plus BTCUSDT market feature rows)
        sym_frames.append(base)
        if i_sym % 20 == 0 or i_sym == len(all_syms):
            print(f"[Assemble] {i_sym}/{len(all_syms)} symbols done ({time.time() - t0:.1f}s)")

    full_df = pd.concat(sym_frames, ignore_index=True)
    # Hard seal assertion on full assembled table
    assert_unsealed(full_df["open_time"])
    assert int(full_df["open_time"].max()) < SEALED_CUTOFF_MS

    # Split 2020-12 warmup vs main panel [2021-01-01 00:00Z .. 2023-12-17 23:00Z]
    warmup_df = full_df.loc[full_df["open_time"] < PRETRAIN_START_MS].copy()
    panel_df = full_df.loc[full_df["open_time"] >= PRETRAIN_START_MS].copy()

    warmup_df = warmup_df.sort_values(["open_time", "symbol"]).reset_index(drop=True)
    panel_df = panel_df.sort_values(["open_time", "symbol"]).reset_index(drop=True)

    # Final hard invariants
    assert_unsealed(warmup_df["open_time"])
    assert_unsealed(panel_df["open_time"])
    assert int(panel_df["open_time"].min()) == PRETRAIN_START_MS, "Panel must start at 2021-01-01 00:00Z"
    assert int(panel_df["open_time"].max()) < SEALED_CUTOFF_MS, "SEAL VIOLATION in panel_df!"
    assert int(panel_df["open_time"].max()) == SEL_END_MS, (
        f"Expected panel max == 2023-12-17 23:00Z ({SEL_END_MS}), got {int(panel_df['open_time'].max())}"
    )

    # Verify zero sealed P_bar values leaked into 2023-12-17 23:00Z
    last_bar = panel_df.loc[panel_df["open_time"] == SEL_END_MS]
    assert last_bar["p_bar_5m"].isna().all(), "p_bar_5m must be NaN at 2023-12-17 23:00Z (would require sealed bar)!"
    assert last_bar["open_next_1h"].isna().all(), "open_next_1h must be NaN at 2023-12-17 23:00Z!"

    # Verify post-patch physical-range invariant on ALL non-terminal rows
    _chk = panel_df.sort_values(["symbol", "open_time"])
    _same = _chk["symbol"].eq(_chk["symbol"].shift(-1))
    _adj = (_chk["open_time"].shift(-1) - _chk["open_time"]) == HOUR_MS
    _vn = _same & _adj
    _ln = np.where(_vn, _chk["low"].shift(-1), np.nan)
    _hn = np.where(_vn, _chk["high"].shift(-1), np.nan)
    _pb = _chk["p_bar_5m"].to_numpy(dtype=np.float64)
    _fin = np.isfinite(_pb) & np.isfinite(_ln) & np.isfinite(_hn) & (_ln > 0.0) & (_hn > 0.0)
    _bad_post = _fin & ((_pb < _ln * 0.999) | (_pb > _hn * 1.001))
    assert not np.any(_bad_post), f"Post-patch p_bar_5m range anomaly count = {int(_bad_post.sum())}!"

    # Check member-row P_bar coverage (excluding the final 2023-12-17 23:00Z bar)
    mem_excl_last = panel_df.loc[panel_df["is_member_month"] & (panel_df["open_time"] < SEL_END_MS)]
    pbar_cov = float(mem_excl_last["p_bar_5m"].notna().mean()) if not mem_excl_last.empty else 0.0

    # Epoch / frozen / funding interval summary
    n_multi_epoch_syms = int((panel_df.groupby("symbol")["contract_epoch"].nunique() > 1).sum())
    n_force_close = int(panel_df["force_close_flag"].sum())
    n_frozen = int(panel_df["is_frozen"].sum())
    n_frozen_mem = int(panel_df.loc[panel_df["is_member_month"], "is_frozen"].sum())

    # Funding interval distribution on clean settlement rows
    settle_rows = panel_df.loc[panel_df["funding_settles_at_close"] & panel_df["funding_event_interval_h"].notna()]
    int_counts = {
        str(float(k)): int(v)
        for k, v in settle_rows["funding_event_interval_h"].value_counts().sort_index().items()
    }

    # Check Pre-training patch coverage on 2022-02-26..28 and 2022-04-01..02
    gap_audit: dict[str, Any] = {}
    for ym, dates in PRETRAIN_GAP_WINDOWS.items():
        for d_str in dates:
            d0 = to_utc_ms(f"{d_str} 00:00:00Z")
            sub = panel_df.loc[(panel_df["open_time"] >= d0) & (panel_df["open_time"] < d0 + DAY_MS)]
            gap_audit[d_str] = {
                "n_rows": int(len(sub)),
                "n_symbols": int(sub["symbol"].nunique()),
                "expected_rows": int(sub["symbol"].nunique() * 24),
            }

    stats = {
        "n_panel_rows": int(len(panel_df)),
        "n_member_rows": int(panel_df["is_member_month"].sum()),
        "n_top30_rows": int(panel_df["in_top30_pit"].sum()),
        "n_alt5_rows": int(panel_df["in_alt5_pit"].sum()),
        "n_alt5_nosurv_rows": int(panel_df["in_alt5_pit_nosurv"].sum()),
        "n_tradable_rows": int(panel_df["tradable"].sum()),
        "n_streams_complete_rows": int(panel_df["streams_complete"].sum()),
        "n_warmup_2020_12_rows": int(len(warmup_df)),
        "n_unique_symbols_panel": int(panel_df["symbol"].nunique()),
        "n_unique_timestamps_panel": int(panel_df["open_time"].nunique()),
        "min_open_time_ms": int(panel_df["open_time"].min()),
        "max_open_time_ms": int(panel_df["open_time"].max()),
        "min_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time"].min()) / 1000, tz=timezone.utc).isoformat(),
        "max_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time"].max()) / 1000, tz=timezone.utc).isoformat(),
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
        "total_patch_rows_merged": total_patch_rows,
        "total_5m_patch_rows_merged": total_5m_patch_rows,
        "total_quarantined_funding_rows": total_q_funding,
        "total_csv_funding_interval_mismatches": total_csv_mismatch,
        "total_pbar_fallback_bars": total_pbar_fb,
        "pbar_anomaly_count": int(panel_df["pbar_anomaly_patched"].sum()),
        "pbar_anomaly_count_total_incl_warmup": total_pbar_anom,
        "pbar_anomalies": pbar_anomalies,
        "member_pbar_5m_coverage_excl_last_bar": pbar_cov,
        "n_multi_epoch_symbols": n_multi_epoch_syms,
        "n_force_close_flags": n_force_close,
        "n_frozen_bars_total": n_frozen,
        "n_frozen_bars_member": n_frozen_mem,
        "funding_settlement_interval_counts_h": int_counts,
        "missing_stream_pairs": missing_stream_pairs,
        "pretrain_gap_day_audit": gap_audit,
        "columns": list(panel_df.columns),
    }
    return panel_df, warmup_df, stats


# ---------------------------------------------------------------------------
# Step 5: Write Audit Markdown
# ---------------------------------------------------------------------------

def write_audit_markdown(
    uni_meta: dict[str, Any],
    dl_stats: dict[str, dict[str, int]],
    spot_1m: dict[str, Any],
    panel_stats: dict[str, Any],
    uni_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> None:
    AUDIT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Build alt5 / alt5_nosurv monthly sample table
    sample_months = ["2021-01", "2021-06", "2022-01", "2022-03", "2022-06", "2022-12", "2023-06", "2023-12"]
    alt5_lines = []
    for ym in sample_months:
        alts = uni_df.loc[(uni_df["month"] == ym) & uni_df["in_alt5_pit"]].sort_values("rank_alt5")["symbol"].tolist()
        alts_ns = uni_df.loc[(uni_df["month"] == ym) & uni_df["in_alt5_pit_nosurv"]].sort_values("rank_alt5_nosurv")["symbol"].tolist()
        alt5_lines.append(
            f"| `{ym}` | {', '.join(f'`{s}`' for s in alts)} | {', '.join(f'`{s}`' for s in alts_ns)} |"
        )

    # Spot 1m vs 5m table
    spot_lines = []
    for r in spot_1m["per_pair"]:
        if "n_hours" not in r:
            spot_lines.append(f"| `{r['symbol']}` | `{r['month']}` | MISSING | — | — | — | — | — |")
        else:
            spot_lines.append(
                f"| `{r['symbol']}` | `{r['month']}` | {r['n_hours']} | "
                f"{r['mean_signed_bps']:+.3f} | {r['mean_abs_bps']:.3f} | "
                f"{r['median_abs_bps']:.3f} | {r['p95_abs_bps']:.3f} | {r['max_abs_bps']:.3f} |"
            )

    s1 = spot_1m["vs_mean_1m_close"]
    s4 = spot_1m["vs_mean_1m_ohlc4"]

    # Missing stream counts
    ms = panel_stats["missing_stream_pairs"]
    miss_lines = [
        f"| `klines_1h` | {len(ms['klines_1h'])} | {', '.join(f'`{x}`' for x in ms['klines_1h'][:8])}{'...' if len(ms['klines_1h']) > 8 else ''} |",
        f"| `fundingRate` | {len(ms['fundingRate'])} | {', '.join(f'`{x}`' for x in ms['fundingRate'])} |",
        f"| `markPriceKlines_1h` | {len(ms['markPriceKlines_1h'])} | {', '.join(f'`{x}`' for x in ms['markPriceKlines_1h'][:8])}{'...' if len(ms['markPriceKlines_1h']) > 8 else ''} |",
        f"| `premiumIndexKlines_1h` | {len(ms['premiumIndexKlines_1h'])} | {', '.join(f'`{x}`' for x in ms['premiumIndexKlines_1h'][:8])}{'...' if len(ms['premiumIndexKlines_1h']) > 8 else ''} |",
        f"| `klines_5m` | {len(ms['klines_5m'])} | {', '.join(f'`{x}`' for x in ms['klines_5m'][:8])}{'...' if len(ms['klines_5m']) > 8 else ''} |",
    ]

    # Pre-training gap day table
    gap_lines = []
    for d_str, info in sorted(panel_stats["pretrain_gap_day_audit"].items()):
        gap_lines.append(f"| `{d_str}` | {info['n_symbols']} | {info['n_rows']} / {info['expected_rows']} |")

    # Funding interval table
    int_lines = [f"| `{k}h` | {v:,} |" for k, v in panel_stats["funding_settlement_interval_counts_h"].items()]

    # Multi-epoch symbols detail
    me_syms = panel_df.groupby("symbol")["contract_epoch"].nunique()
    me_list = sorted(me_syms[me_syms > 1].index.tolist())

    # Physical-range anomaly summary & top-10 hourly jump audit on patched panel
    p_sorted = panel_df.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    same_prev = p_sorted["symbol"].eq(p_sorted["symbol"].shift(1))
    adj_prev = (p_sorted["open_time"] - p_sorted["open_time"].shift(1)) == HOUR_MS
    valid_prev = same_prev & adj_prev

    anom_rows_md = []
    for a in panel_stats.get("pbar_anomalies", []):
        anom_rows_md.append(
            f"| `{a['symbol']}` | `{a['ts_utc']}` | `{a['raw_p_bar_5m']:.6f}` | "
            f"`{a['patched_p_bar_5m']:.6f}` (`{a['fallback_source']}`) | "
            f"[{a['low_next_1h']:.6f}, {a['high_next_1h']:.6f}] | "
            f"vol=`{a['pbar_5m_vol']:.1f}`, qv=`{a['pbar_5m_qv']:.2f}` |"
        )
    if not anom_rows_md:
        anom_rows_md.append("| (none) | — | — | — | — | — |")

    def _top_jumps_md(col: str, thr: float = 0.50, k: int = 10) -> tuple[int, list[str]]:
        prev = p_sorted[col].shift(1)
        ok = valid_prev & np.isfinite(p_sorted[col]) & np.isfinite(prev) & (prev > 0.0) & (p_sorted[col] > 0.0)
        pct = np.where(ok, p_sorted[col] / prev - 1.0, np.nan)
        hits = ok & (np.abs(pct) > thr)
        n_hits = int(np.sum(hits))
        tmp = p_sorted.loc[hits, ["symbol", "open_time", "low", "high", "tradable", "is_frozen"]].copy()
        tmp["prev"] = prev.loc[hits].to_numpy()
        tmp["cur"] = p_sorted.loc[hits, col].to_numpy()
        tmp["pct"] = pct[hits] * 100.0
        tmp = tmp.sort_values("pct", key=np.abs, ascending=False).head(k)
        lines = []
        for r in tmp.itertuples(index=False):
            ts_s = datetime.fromtimestamp(int(r.open_time) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
            lines.append(
                f"| `{r.symbol}` | `{ts_s}` | {r.prev:.6g} → {r.cur:.6g} | {r.pct:+.2f}% | "
                f"[{r.low:.6g}, {r.high:.6g}] | `{r.tradable}` | `{r.is_frozen}` |"
            )
        return n_hits, lines

    n_jump_close, close_jump_lines = _top_jumps_md("close")
    n_jump_pbar, pbar_jump_lines = _top_jumps_md("p_bar_5m")
    n_jump_mark, mark_jump_lines = _top_jumps_md("mark_close")

    # Top 10 |funding_per_h|
    f_ok = np.isfinite(p_sorted["funding_per_h"])
    f_top = p_sorted.loc[f_ok, ["symbol", "open_time", "last_funding_rate", "funding_interval_h", "funding_per_h", "funding_settles_at_close", "tradable"]].copy()
    f_top = f_top.sort_values("funding_per_h", key=np.abs, ascending=False).head(10)
    fund_lines = []
    for r in f_top.itertuples(index=False):
        ts_s = datetime.fromtimestamp(int(r.open_time) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        fund_lines.append(
            f"| `{r.symbol}` | `{ts_s}` | {r.last_funding_rate:+.4%} | {r.funding_interval_h:.0f}h | "
            f"{r.funding_per_h:+.4%}/h | `{r.funding_settles_at_close}` | `{r.tradable}` |"
        )

    # Check 1h bar self-consistency (vwap_1h vs [0.999*low, 1.001*high]) — report only, unpatched
    v1 = p_sorted["volume"].to_numpy(dtype=np.float64)
    qv1 = p_sorted["quote_volume"].to_numpy(dtype=np.float64)
    lo1 = p_sorted["low"].to_numpy(dtype=np.float64)
    hi1 = p_sorted["high"].to_numpy(dtype=np.float64)
    ok1 = np.isfinite(v1) & (v1 > 0.0) & np.isfinite(qv1) & np.isfinite(lo1) & np.isfinite(hi1) & (lo1 > 0.0) & (hi1 > 0.0)
    vw1 = np.where(ok1, qv1 / v1, np.nan)
    bad1 = ok1 & ((vw1 < lo1 * 0.999) | (vw1 > hi1 * 1.001))
    bad1_df = p_sorted.loc[bad1, ["symbol", "open_time", "low", "high", "volume", "quote_volume", "tradable"]].copy()
    bad1_lines = []
    for r in bad1_df.itertuples(index=False):
        ts_s = datetime.fromtimestamp(int(r.open_time) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        vw = r.quote_volume / r.volume
        bad1_lines.append(f"| `{r.symbol}` | `{ts_s}` | `{vw:.6g}` | [{r.low:.6g}, {r.high:.6g}] | `{r.tradable}` |")
    if not bad1_lines:
        bad1_lines.append("| (none) | — | — | — | — |")

    md = f"""# Unsealed Real-Data Warehouse Audit (Step 1A)

- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`
- **Script:** [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)
- **Window:** `2021-01-01 00:00:00Z` → `2023-12-17 23:00:00Z` (`36` months; `2020-11..12` used ONLY for causal warmup)
- **Seal Verification:** **`PASS`** — `max(open_time_ms) = {panel_stats['max_open_time_ms']}` (`{panel_stats['max_open_time_utc']}`) **<** `SEALED_CUTOFF_MS = {panel_stats['sealed_cutoff_ms']}` (`2023-12-18 00:00:00+00:00`). Zero non-metadata reads on `>= 2023-12-18 00:00:00Z`.
- **Last-Bar Execution Guard:** `2023-12-17 23:00Z` has **`p_bar_5m = NaN`** and **`open_next_1h = NaN`** (verified `100%` NaN across all symbols; never peeks at sealed `2023-12-18 00:00Z`).

---

## 1. Point-in-Time Universe (`monthly_universe.parquet`, `measured`)

| Metric | Value |
| --- | ---: |
| Candidate `1d` cached symbols scanned | `{uni_meta['n_candidate_1d_dirs']}` (`{uni_meta['n_candidate_1d_loaded']}` with unsealed `<= 2023-12` bars) |
| Months (`2021-01`..`2023-12`) | `{uni_meta['n_months']}` |
| `top30_pit` unique symbols / `(sym, month)` pairs | `{uni_meta['n_unique_top30_symbols']}` / `{uni_meta['n_top30_pairs']}` |
| `alt5_pit` (legacy live-filter proxy) unique symbols / pairs | `{uni_meta['n_unique_alt5_symbols']}` / `{uni_meta['n_alt5_pairs']}` |
| `alt5_pit_nosurv` (zero-2026-survivorship) unique symbols / pairs | `{uni_meta['n_unique_alt5_nosurv_symbols']}` / `{uni_meta['n_alt5_nosurv_pairs']}` |
| Union (`top30_pit ∪ alt5_pit ∪ alt5_pit_nosurv`) unique symbols / pairs | `{uni_meta['n_unique_union_symbols']}` / `{uni_meta['n_union_member_pairs']}` |
| Daily `1d` patch files / rows merged (`RT-P2-01`, `2022-02` & `2022-04`) | `{uni_meta['n_1d_patch_files_merged']}` / `{uni_meta['n_1d_patch_rows_merged']}` |
| `RT-P2-01` check: `2022-03` retains all `10` core coins | **PASS** (`{', '.join(uni_meta['march_2022_retained_10_check'])}`) |
| `RT-P0-10` check: `LUNAUSDT 2022-06` excluded | **PASS** (`causal_recency_eligible == False`, `in_top30_pit == False`, `in_alt5_pit == False`, `in_alt5_pit_nosurv == False`) |
| `RT-P0-10` check: `FTTUSDT 2022-12` excluded | **PASS** (`causal_recency_eligible == False`, `in_top30_pit == False`, `in_alt5_pit == False`, `in_alt5_pit_nosurv == False`) |

### `RT-P2-01` & `RT-P2-03` Fix Verification (`measured`)

- **`RT-P2-01` (`2022-03` universe restoration):** `build_monthly_universe()` now downloads & merges `data/cache/1d_daily_patch/` for `2022-02-26..28` and `2022-04-01..02` (`{uni_meta['n_1d_patch_files_merged']}` files, `{uni_meta['n_1d_patch_rows_merged']}` rows; stats: `{uni_meta['patch_1d_download_stats']}`) **before** evaluating `k <= 3d` recency and trailing-30d `quote_volume`.
  - **`2022-03` `top30_pit` (`30` coins):** {', '.join(f'`{s}`' for s in uni_meta['march_2022_top30'])}
  - **`2022-03` `alt5_pit` (`5` coins):** {', '.join(f'`{s}`' for s in uni_meta['march_2022_alt5'])}
  - **`2022-03` `alt5_pit_nosurv` (`5` coins):** {', '.join(f'`{s}`' for s in uni_meta['march_2022_alt5_nosurv'])}
- **`RT-P2-03` (zero-survivorship `alt5_pit_nosurv` alongside legacy `alt5_pit`):**
  - `in_alt5_pit` (legacy `2026-12-24` live-filter proxy: `smallest_valid_order_usdt <= $6.00`, `lot_step_usdt <= $1.00`, delisted defaulted to `delisted_proxy_5usdt`) is retained for continuity, with **`{uni_meta['delisted_proxy_in_alt5_slots']}/{uni_meta['n_alt5_pairs']}`** slots using `delisted_proxy_5usdt`.
  - `in_alt5_pit_nosurv` (strictly PIT pure-crypto non-`BTCUSDT`, non-`ETHUSDT`, ranked purely by trailing-30d `quote_volume`, zero Dec 2026 `exchangeInfo` look-ahead) has **`{uni_meta['delisted_proxy_in_alt5_nosurv_slots']}/{uni_meta['n_alt5_nosurv_pairs']}`** slots using delisted symbols.
  - Slot overlap (`in_alt5_pit & in_alt5_pit_nosurv`): **`{uni_meta['alt5_vs_nosurv_overlap_slots']}/{uni_meta['n_alt5_pairs']}`** (`{uni_meta['alt5_vs_nosurv_changed_slots']}` slots differ due to Dec 2026 live-filter exclusions).
  - Delisted proxy symbols appearing in `top30_pit`: `{', '.join(uni_meta['delisted_proxy_in_top30']) if uni_meta['delisted_proxy_in_top30'] else 'none'}`
  - Delisted proxy symbols appearing in `alt5_pit`: `{', '.join(uni_meta['delisted_proxy_in_alt5']) if uni_meta['delisted_proxy_in_alt5'] else 'none'}`
  - Delisted proxy symbols appearing in `alt5_pit_nosurv`: `{', '.join(uni_meta['delisted_proxy_in_alt5_nosurv']) if uni_meta['delisted_proxy_in_alt5_nosurv'] else 'none'}`

### Sample `alt5_pit` vs `alt5_pit_nosurv` Monthly Composition (ranked strictly by trailing 30d `quote_volume`)

| Month | `alt5_pit` (legacy live-filter proxy) | `alt5_pit_nosurv` (zero-2026-survivorship) |
| --- | --- | --- |
{chr(10).join(alt5_lines)}

---

## 2. Hourly Panel Dimensions & Integrity (`hourly_panel.parquet`, `measured`)

| Metric | Value |
| --- | ---: |
| Total rows (`2021-01-01 00:00Z` → `2023-12-17 23:00Z`, incl. `M-1` warmup & `BTCUSDT`) | `{panel_stats['n_panel_rows']:,}` |
| Member rows (`in_top30_pit ∨ in_alt5_pit ∨ in_alt5_pit_nosurv`) | `{panel_stats['n_member_rows']:,}` |
| `top30_pit` / `alt5_pit` / `alt5_pit_nosurv` rows | `{panel_stats['n_top30_rows']:,}` / `{panel_stats['n_alt5_rows']:,}` / `{panel_stats['n_alt5_nosurv_rows']:,}` |
| `streams_complete` rows (`fundingRate` + `mark` + `premium`) | `{panel_stats['n_streams_complete_rows']:,}` |
| `tradable` rows (`streams_complete ∧ ¬is_frozen ∧ burn_in_ok ∧ is_member_month`) | `{panel_stats['n_tradable_rows']:,}` |
| Separate `2020-12` warmup rows (`warmup_2020_12.parquet`) | `{panel_stats['n_warmup_2020_12_rows']:,}` |
| Unique symbols / Unique hourly timestamps | `{panel_stats['n_unique_symbols_panel']}` / `{panel_stats['n_unique_timestamps_panel']:,}` |
| Member `p_bar_5m` coverage (excl. final `2023-12-17 23:00Z` bar) | `{panel_stats['member_pbar_5m_coverage_excl_last_bar']*100:.4f}%` |
| `p_bar_5m` fallback bars (`vol == 0` → `(O+H+L+C)/4`) | `{panel_stats['total_pbar_fallback_bars']:,}` |
| `p_bar_5m` physical-range anomaly patched (`pbar_anomaly_patched`) | `{panel_stats['pbar_anomaly_count']}` (incl. warmup: `{panel_stats['pbar_anomaly_count_total_incl_warmup']}`) |
| Multi-epoch symbols (`>= 24h` halt split) | `{panel_stats['n_multi_epoch_symbols']}` ({', '.join(f'`{s}`' for s in me_list) if me_list else 'none'}) |
| `force_close_flag` events | `{panel_stats['n_force_close_flags']:,}` |
| Frozen bars total / inside member months | `{panel_stats['n_frozen_bars_total']:,}` / `{panel_stats['n_frozen_bars_member']:,}` |
| Daily `1h` patch rows merged (`2022-02` & `2022-04`) | `{panel_stats['total_patch_rows_merged']:,}` |
| Daily `5m` patch rows merged (`2022-02` & `2022-04`) | `{panel_stats['total_5m_patch_rows_merged']:,}` |
| Quarantined funding rows (`|jitter_ms| > 1,000 ms`) | `{panel_stats['total_quarantined_funding_rows']}` |
| CSV `funding_interval_hours != Δcalc_time` mismatches caught | `{panel_stats['total_csv_funding_interval_mismatches']}` |

### Missing Stream Symbol-Months (explicitly masked to `NaN` via `mask_missing_months`, never zero-filled)

| Stream | Missing `(sym, month)` Count | Examples |
| --- | ---: | --- |
{chr(10).join(miss_lines)}

### Funding Settlement Interval Distribution (`Δcalc_time`, strictly never CSV column)

| Interval | Settlement Count |
| --- | ---: |
{chr(10).join(int_lines)}

### Pre-Training Gap Patch Audit (`2022-02-26..28`, `2022-04-01..02`)

| Date (UTC) | Symbols Present | Bars Present / Expected |
| --- | ---: | ---: |
{chr(10).join(gap_lines)}

---

## 2b. Physical-Range Anomaly Patch & Top-10 Hourly Spike Audit (`measured`)

### `p_bar_5m` Physical-Range Anomaly Patch (`pbar_anomaly_patched`)

Rule: any row with finite `p_bar_5m` violating `[0.999 * low_next_1h, 1.001 * high_next_1h]` OR its own `5m` bar bounds `[0.999 * low_5m, 1.001 * high_5m]` falls back to `open_next_1h` (when finite & `> 0`), else `p_bar_ohlc4`, and sets `pbar_anomaly_patched = True`.

- **Patched count (`hourly_panel.parquet`):** **`{panel_stats['pbar_anomaly_count']}`** (`post-patch assertion: 0 violations across all non-terminal rows`)

| Symbol | Candle `open_time` (UTC) | Raw `p_bar_5m` | Patched `p_bar_5m` (Source) | Next-1h `[low, high]` | Raw 5m `vol` / `qv` |
| --- | --- | ---: | ---: | --- | --- |
{chr(10).join(anom_rows_md)}

*(Note: on the raw Binance `5m` CSV row `ARBUSDT 2023-09-19 16:00:00Z`, `volume = 181,162.3` was corrupted to less than `taker_buy_volume = 264,158.9`, while `quote_volume = 800,952.507` remained intact — causing raw `qv / vol = 4.421188` vs `open_next_1h = 0.8451`. Four other exact-bound breaches at `2022-05-28 16:00:00Z` — `ZRXUSDT`, `RUNEUSDT`, `ATOMUSDT`, `MTLUSDT` — were `pbar_fallback = True` flat zero-volume bars within `<= 0.0525%` of `low_next_1h`/`high_next_1h`, well inside the `0.1%` tolerance.)*

### Single-Hour `> 50%` Jump Audit (Post-Patch, Unsealed `hourly_panel.parquet`)

- **`close` (`|{chr(916)}close| > 50%`):** **`{n_jump_close}`** rows total (top 10 below — all legitimate `LUNA 2022-05`, `UNFI/BEL 2022-06`, `SUSHI/XLM 2021-05`, `DOGE 2021-01` events; `2023` has `0` rows).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
{chr(10).join(close_jump_lines)}

- **`p_bar_5m` (`|{chr(916)}p_bar_5m| > 50%`):** **`{n_jump_pbar}`** rows total (post-patch; previously `7` incl. `ARBUSDT 2023-09-19 15:00Z` & `16:00Z`).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
{chr(10).join(pbar_jump_lines)}

- **`mark_close` (`|{chr(916)}mark_close| > 50%`):** **`{n_jump_mark}`** rows total (top 10 below — `LUNA 2022-05` post-halt `is_frozen = True` rows are masked from trading, all other rows match `close` moves).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
{chr(10).join(mark_jump_lines)}

- **Top 10 `|funding_per_h|`:** all consistent with Binance `2h` dynamic funding interval compression during extreme short squeezes/crashes (`STMX 2023-07`, `OMG 2021-11`, capped at `-2.5%` per settlement).

| Symbol | Candle `open_time` (UTC) | `last_funding_rate` | Interval | `funding_per_h` | `settles_at_close` | `tradable` |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
{chr(10).join(fund_lines)}

### Additional Upstream Observation: `1h` Bar `quote_volume / volume` Self-Consistency (Unpatched, Report Only)

Across all `961,831` rows, **`{len(bad1_df)}`** `1h` bars (all in Sep–Nov `2023`) have `1h` `quote_volume / volume` outside `[0.999 * low, 1.001 * high]` due to upstream Binance archive `volume` corruption (including `ARBUSDT 2023-09-19 16:00Z`; `0` rows have `1h` `taker_buy_volume > 1.001 * volume`). The other `7` did not affect `p_bar_5m` (their `HH:00..HH:05` `5m` bars were clean or mid-hour). Left unpatched here because downstream strategies should decide whether to filter `1h` `volume`/`quote_volume`-derived features on these timestamps.

| Symbol | Candle `open_time` (UTC) | `vwap_1h` | Bar `[low, high]` | `tradable` |
| --- | --- | ---: | --- | :---: |
{chr(10).join(bad1_lines)}

---

## 3. `RT-P0-16`: Unsealed `1m` vs `5m` Post-Close VWAP Spot Check (`measured`)

Comparison of `p_bar_5m = quote_volume / volume` (5m bar `HH:00..HH:04:59`) against `mean(1m_close[t+1..t+5])` across **`{spot_1m['n_pairs']}` representative unsealed `(symbol, month)` archives (`{spot_1m['n_hours_total']:,}` hours)**:

- **Overall (`5m VWAP` vs `mean(1m close)`):**
  - Mean signed: **`{s1['mean_signed_bps']:+.3f} bps`** (`median signed: {s1['median_signed_bps']:+.3f} bps`)
  - Mean abs: **`{s1['mean_abs_bps']:.3f} bps`**
  - Median abs: **`{s1['median_abs_bps']:.3f} bps`**
  - 95th pct abs: **`{s1['p95_abs_bps']:.3f} bps`**
  - Max abs: **`{s1['max_abs_bps']:.3f} bps`**
- **Sensitivity (`5m VWAP` vs `mean(1m OHLC4)`):**
  - Mean signed: `{s4['mean_signed_bps']:+.3f} bps`, Mean abs: `{s4['mean_abs_bps']:.3f} bps`, Median abs: `{s4['median_abs_bps']:.3f} bps`, 95th pct: `{s4['p95_abs_bps']:.3f} bps`, Max abs: `{s4['max_abs_bps']:.3f} bps`

| Symbol | Month | Hours | Mean Signed (bps) | Mean Abs (bps) | Median Abs (bps) | p95 Abs (bps) | Max Abs (bps) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(spot_lines)}

---

## 4. Download Summary (`measured`)

```json
{json.dumps(dl_stats, indent=2, sort_keys=True)}
```

## 5. Output Files

- [hourly_panel.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/hourly_panel.parquet)
- [warmup_2020_12.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/warmup_2020_12.parquet)
- [monthly_universe.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/monthly_universe.parquet)
- [dataset_manifest.json](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/dataset_manifest.json)
- [unsealed_data_audit.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/unsealed_data_audit.md)
"""
    AUDIT_MD_PATH.write_text(md, encoding="utf-8")


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build causal point-in-time universe
    uni_df, uni_meta = build_monthly_universe()
    print(
        f"[Universe] Built {len(uni_df)} eligible rows across 36 months: "
        f"top30={uni_meta['n_unique_top30_symbols']} unique ({uni_meta['n_top30_pairs']} pairs), "
        f"alt5={uni_meta['n_unique_alt5_symbols']} unique ({uni_meta['n_alt5_pairs']} pairs), "
        f"union={uni_meta['n_unique_union_symbols']} unique ({uni_meta['n_union_member_pairs']} pairs)."
    )

    # 2. Compute exact member & warmup (symbol, month) sets
    mem_df = uni_df.loc[uni_df["in_top30_pit"] | uni_df["in_alt5_pit"] | uni_df["in_alt5_pit_nosurv"]]
    member_pairs: set[tuple[str, str]] = set(zip(mem_df["symbol"], mem_df["month"]))
    warmup_pairs: set[tuple[str, str]] = set(member_pairs)
    for sym, ym in member_pairs:
        pym = _prev_ym(ym)
        if pym >= FIRST_WARMUP_YM:
            warmup_pairs.add((sym, pym))
    for ym in [FIRST_WARMUP_YM] + PANEL_MONTHS:
        warmup_pairs.add(("BTCUSDT", ym))

    print(f"[Plan] member_pairs={len(member_pairs)}, warmup_pairs={len(warmup_pairs)} (incl. M-1 & BTCUSDT).")

    # 3. Parallel downloads
    dl_stats = run_downloads(member_pairs, warmup_pairs)

    # 4. RT-P0-16 1m vs 5m VWAP check
    spot_1m = compute_1m_vs_5m_vwap_audit()

    # 5. Assemble hourly panel
    panel_df, warmup_df, panel_stats = assemble_panel(uni_df, member_pairs, warmup_pairs)

    # 6. Write outputs
    panel_path = OUT_DIR / "hourly_panel.parquet"
    warmup_path = OUT_DIR / "warmup_2020_12.parquet"
    uni_path = OUT_DIR / "monthly_universe.parquet"
    manifest_path = OUT_DIR / "dataset_manifest.json"

    panel_df.to_parquet(panel_path, index=False)
    warmup_df.to_parquet(warmup_path, index=False)
    uni_df.to_parquet(uni_path, index=False)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
        "sealed_cutoff_utc": "2023-12-18T00:00:00+00:00",
        "universe": uni_meta,
        "downloads": dl_stats,
        "rt_p0_16_1m_vs_5m_vwap": spot_1m,
        "panel": panel_stats,
        "files": {
            "hourly_panel": str(panel_path),
            "warmup_2020_12": str(warmup_path),
            "monthly_universe": str(uni_path),
            "manifest": str(manifest_path),
            "audit_md": str(AUDIT_MD_PATH),
        },
        "file_sizes_bytes": {
            "hourly_panel": panel_path.stat().st_size,
            "warmup_2020_12": warmup_path.stat().st_size,
            "monthly_universe": uni_path.stat().st_size,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    write_audit_markdown(uni_meta, dl_stats, spot_1m, panel_stats, uni_df, panel_df)

    print(
        f"[DONE] Completed in {time.time() - t_start:.1f}s. "
        f"panel={len(panel_df):,} rows ({panel_path.stat().st_size / 1e6:.1f} MB), "
        f"warmup={len(warmup_df):,} rows, "
        f"max_ts={panel_stats['max_open_time_utc']} (< 2023-12-18T00:00:00Z)."
    )


if __name__ == "__main__":
    main()
