"""Point-in-time unsealed data loaders and RT-P0-04 / RT-P0-09 / RT-P0-10 guards.

All non-metadata loaders enforce ``assert_unsealed()`` (blocking >= 2023-12-18 00:00:00 UTC).
Implements:
- RT-P0-04: Contract epoch splitter ``(symbol, contract_epoch)`` at >= 24h halts & migrations
- RT-P0-09: Funding timestamp snapping (±1,000 ms), delta-based interval_h, explicit missing masks
- RT-P0-10: Pre-training daily/klines 1h gap patching, causal k <= 3d recency filter, frozen-bar mask
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import io
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Sequence
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from research.pipeline.splits import (
    HOUR_MS,
    PRETRAIN_END_MS,
    SEALED_CUTOFF_MS,
    US_TIMESTAMP_THRESHOLD,
    SealedSliceError,
    assert_unsealed,
    to_utc_ms,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
S3_CACHE_ROOT: Path = PROJECT_ROOT / "data" / "cache" / "s3" / "data" / "futures" / "um" / "monthly"
DAILY_PATCH_CACHE_ROOT: Path = PROJECT_ROOT / "data" / "cache" / "1h_daily_patch"
PARQUET_CACHE_ROOT: Path = PROJECT_ROOT / "data" / "cache" / "parquet"
CACHE_TS_COLUMNS: tuple[str, ...] = ("open_time", "close_time", "calc_time")

BINANCE_VISION_DAILY_1H_URL = (
    "https://data.binance.vision/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{date}.zip"
)

# Binance VIP 0 USDT-M taker fee (sourced: Binance fee schedule)
TAKER_FEE_BPS_PER_SIDE: float = 5.0
BURNIN_HOURS: int = 1440  # 60d * 24h
MAX_FUNDING_JITTER_MS: int = 1000
RECENCY_MAX_INACTIVE_HOURS: int = 72  # k <= 3d

# Pre-training gap windows documented in RT-P0-10 (strictly unsealed < 2022-10-10)
PRETRAIN_GAP_WINDOWS: dict[str, tuple[str, ...]] = {
    "2022-02": ("2022-02-26", "2022-02-27", "2022-02-28"),
    "2022-04": ("2022-04-01", "2022-04-02"),
}

KLINE_COLUMNS: tuple[str, ...] = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)

FUNDING_COLUMNS: tuple[str, ...] = (
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
)

_YM_RE = re.compile(r"(20\d{2}-\d{2})")
_LAST_UNSEALED_YM = "2023-12"


# ---------------------------------------------------------------------------
# Generic zip / CSV utilities (dynamic header sniffing + ms/us unit handling)
# ---------------------------------------------------------------------------

def normalize_epoch_ms_series(series: pd.Series) -> pd.Series:
    """Convert integer/string timestamps to int64 UTC epoch ms (auto-detecting us >= 1e14)."""
    arr = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.int64)
    arr = np.where(arr >= US_TIMESTAMP_THRESHOLD, arr // 1_000, arr)
    return pd.Series(arr, index=series.index, dtype="int64")


def _sniff_has_header(first_line: str) -> bool:
    """Return True if the first CSV line is a header (first token is non-numeric)."""
    if not first_line:
        return False
    first_token = first_line.lstrip("\ufeff").strip().split(",", 1)[0].strip().strip('"')
    if not first_token:
        return False
    # Handle integer or float timestamp literals cleanly
    token_check = first_token[1:] if first_token.startswith("-") else first_token
    return not token_check.replace(".", "", 1).isdigit()


def read_binance_csv_from_zip(
    zip_path: Path | str,
    expected_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Read the CSV inside a Binance Vision zip archive with dynamic header sniffing."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        member = csv_members[0] if csv_members else zf.namelist()[0]
        raw_bytes = zf.read(member)

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return pd.DataFrame(columns=list(expected_columns) if expected_columns else [])

    has_header = _sniff_has_header(lines[0])
    if has_header:
        df = pd.read_csv(io.StringIO(text))
        df.columns = [str(c).strip() for c in df.columns]
    else:
        df = pd.read_csv(io.StringIO(text), header=None)
        if expected_columns is not None and len(df.columns) == len(expected_columns):
            df.columns = list(expected_columns)
    return df


# ---------------------------------------------------------------------------
# Parquet cache layer for Binance zip-contained CSV archives (CSV -> Parquet)
# ---------------------------------------------------------------------------

def parquet_cache_path_for_zip(
    zip_path: Path | str,
    cache_root: Path | str | None = None,
) -> Path:
    """Return the deterministic Parquet cache path mirroring ``zip_path``.

    ``data/cache/<rel>.zip`` maps to ``<cache_root>/<rel>.parquet``. Zips stored
    outside ``data/cache`` (e.g. temporary test fixtures) map to
    ``<cache_root>/_external/<sha1-prefix>/<stem>.parquet``.
    """
    root = PARQUET_CACHE_ROOT if cache_root is None else Path(cache_root)
    zp = Path(zip_path).resolve()
    cache_base = (PROJECT_ROOT / "data" / "cache").resolve()
    try:
        rel = zp.relative_to(cache_base)
    except ValueError:
        digest = hashlib.sha1(str(zp).encode("utf-8")).hexdigest()[:16]
        return root / "_external" / digest / (zp.stem + ".parquet")
    return root / rel.with_suffix(".parquet")


def _drop_sealed_rows_for_cache(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose timestamp columns are >= ``SEALED_CUTOFF_MS`` (cache invariant)."""
    out = df
    for col in CACHE_TS_COLUMNS:
        if col not in out.columns:
            continue
        try:
            vals = pd.to_numeric(out[col], errors="coerce")
        except (TypeError, ValueError):
            continue
        arr = vals.to_numpy(dtype="float64")
        finite = np.isfinite(arr)
        ms = np.where(
            finite,
            np.where(arr >= float(US_TIMESTAMP_THRESHOLD), arr / 1000.0, arr),
            np.nan,
        )
        keep = (~finite) | (ms < float(SEALED_CUTOFF_MS))
        if not bool(np.all(keep)):
            out = out.loc[keep]
    if out is df:
        return df
    return out.reset_index(drop=True)


def read_binance_zip_cached(
    zip_path: Path | str,
    expected_columns: Optional[Sequence[str]] = None,
    *,
    cache_root: Path | str | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
) -> pd.DataFrame:
    """Parquet-cache-first reader for a Binance zip-contained CSV archive.

    The Parquet cache stores ONLY unsealed rows: any ``open_time`` / ``close_time`` /
    ``calc_time`` >= ``SEALED_CUTOFF_MS`` is dropped before the atomic cache write
    (temp file + ``os.replace``). Raw zips stay untouched. On cache miss the CSV
    inside the zip is read via :func:`read_binance_csv_from_zip`, filtered to the
    unsealed slice, cached, and returned. Callers remain responsible for their own
    ``assert_unsealed`` checks.
    """
    zip_path = Path(zip_path)
    cache_path = parquet_cache_path_for_zip(zip_path, cache_root)

    if use_cache and cache_path.is_file():
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            # Corrupt/partial cache entry: rebuild from the raw zip.
            pass

    df = read_binance_csv_from_zip(zip_path, expected_columns=expected_columns)
    df_f = _drop_sealed_rows_for_cache(df)
    if df_f.empty:
        return df_f
    if write_cache and all(isinstance(c, str) for c in df_f.columns):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        try:
            df_f.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, cache_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return df_f


def _extract_ym_from_filename(path: Path) -> Optional[str]:
    m = _YM_RE.search(path.name)
    return m.group(1) if m else None


def load_cached_klines(
    symbol: str,
    interval: str = "1h",
    year_months: Optional[Sequence[str]] = None,
    cache_root: Path | str = S3_CACHE_ROOT,
    patch_root: Optional[Path | str] = DAILY_PATCH_CACHE_ROOT,
    allow_metadata_only: bool = False,
) -> pd.DataFrame:
    """Load cached unsealed Binance klines (1h or 1d) for ``symbol``.

    Strictly enforces ``assert_unsealed()``:
    - Any requested or matched month > ``2023-12`` raises ``SealedSliceError`` unless ``allow_metadata_only``.
    - For ``2023-12``, rows are filtered to ``open_time < SEALED_CUTOFF_MS`` before returning.
    - If ``interval == "1h"`` and ``patch_root`` contains daily patch zips for the requested months,
      missing bars are merged in strictly for unsealed Pre-training dates.
    """
    cache_root = Path(cache_root)
    sym_dir = cache_root / "klines" / symbol / interval
    if year_months is not None and not allow_metadata_only:
        for ym in year_months:
            if ym > _LAST_UNSEALED_YM:
                raise SealedSliceError(
                    f"Blocked kline load for {symbol} {interval} {ym}: inside sealed slice."
                )

    if not sym_dir.exists():
        return pd.DataFrame(columns=list(KLINE_COLUMNS) + ["symbol"])

    wanted_ym = set(year_months) if year_months is not None else None
    zip_files: list[Path] = []
    for p in sorted(sym_dir.glob(f"{symbol}-{interval}-*.zip")):
        ym = _extract_ym_from_filename(p)
        if ym is None:
            continue
        if wanted_ym is not None and ym not in wanted_ym:
            continue
        if ym > _LAST_UNSEALED_YM:
            if wanted_ym is not None and not allow_metadata_only:
                raise SealedSliceError(f"Blocked sealed zip: {p.name}")
            if not allow_metadata_only:
                continue
        zip_files.append(p)

    frames: list[pd.DataFrame] = []
    for p in zip_files:
        if allow_metadata_only:
            df = read_binance_csv_from_zip(p, expected_columns=KLINE_COLUMNS)
        else:
            df = read_binance_zip_cached(p, expected_columns=KLINE_COLUMNS)
        if df.empty:
            continue
        if "open_time" not in df.columns and len(df.columns) >= 12:
            df.columns = list(KLINE_COLUMNS[: len(df.columns)])
        df["open_time"] = normalize_epoch_ms_series(df["open_time"])
        if "close_time" in df.columns:
            df["close_time"] = normalize_epoch_ms_series(df["close_time"])
        if not allow_metadata_only:
            df = df.loc[df["open_time"] < SEALED_CUTOFF_MS].copy()
        if not df.empty:
            frames.append(df)

    # Merge any cached daily 1h patches (strictly unsealed Pre-training only)
    if interval == "1h" and patch_root is not None:
        pdir = Path(patch_root) / symbol
        if pdir.exists():
            for dp in sorted(pdir.glob(f"{symbol}-1h-20??-??-??.zip")):
                d_ym = _extract_ym_from_filename(dp)
                if wanted_ym is not None and d_ym not in wanted_ym:
                    continue
                if d_ym is not None and d_ym > _LAST_UNSEALED_YM and not allow_metadata_only:
                    continue
                if allow_metadata_only:
                    pdf = read_binance_csv_from_zip(dp, expected_columns=KLINE_COLUMNS)
                else:
                    pdf = read_binance_zip_cached(dp, expected_columns=KLINE_COLUMNS)
                if pdf.empty:
                    continue
                if "open_time" not in pdf.columns and len(pdf.columns) >= 12:
                    pdf.columns = list(KLINE_COLUMNS[: len(pdf.columns)])
                pdf["open_time"] = normalize_epoch_ms_series(pdf["open_time"])
                if "close_time" in pdf.columns:
                    pdf["close_time"] = normalize_epoch_ms_series(pdf["close_time"])
                if not allow_metadata_only:
                    pdf = pdf.loc[pdf["open_time"] < SEALED_CUTOFF_MS].copy()
                if not pdf.empty:
                    frames.append(pdf)

    if not frames:
        return pd.DataFrame(columns=list(KLINE_COLUMNS) + ["symbol"])

    out = pd.concat(frames, ignore_index=True)
    for col in ("open", "high", "low", "close", "volume", "quote_volume",
                "taker_buy_volume", "taker_buy_quote_volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if "count" in out.columns:
        out["count"] = pd.to_numeric(out["count"], errors="coerce").fillna(0).astype("int64")

    # Prefer non-zero volume rows if duplicate open_time exists, else first
    out = out.sort_values(["open_time", "volume"], ascending=[True, False])
    out = out.drop_duplicates(subset=["open_time"], keep="first").reset_index(drop=True)
    out["symbol"] = symbol
    assert_unsealed(out["open_time"], allow_metadata_only=allow_metadata_only)
    return out


def load_cached_funding(
    symbol: str,
    year_months: Optional[Sequence[str]] = None,
    cache_root: Path | str = S3_CACHE_ROOT,
    allow_metadata_only: bool = False,
) -> pd.DataFrame:
    """Load cached unsealed Binance ``fundingRate`` monthly archives for ``symbol``.

    Strictly enforces ``assert_unsealed()``. Keeps ``funding_interval_hours`` solely
    for audit comparison; downstream interval math MUST use ``snap_funding_timestamps()``.
    """
    cache_root = Path(cache_root)
    sym_dir = cache_root / "fundingRate" / symbol
    if year_months is not None and not allow_metadata_only:
        for ym in year_months:
            if ym > _LAST_UNSEALED_YM:
                raise SealedSliceError(
                    f"Blocked funding load for {symbol} {ym}: inside sealed slice."
                )

    if not sym_dir.exists():
        return pd.DataFrame(columns=list(FUNDING_COLUMNS) + ["symbol"])

    wanted_ym = set(year_months) if year_months is not None else None
    zip_files: list[Path] = []
    for p in sorted(sym_dir.glob(f"{symbol}-fundingRate-*.zip")):
        ym = _extract_ym_from_filename(p)
        if ym is None:
            continue
        if wanted_ym is not None and ym not in wanted_ym:
            continue
        if ym > _LAST_UNSEALED_YM:
            if wanted_ym is not None and not allow_metadata_only:
                raise SealedSliceError(f"Blocked sealed funding zip: {p.name}")
            if not allow_metadata_only:
                continue
        zip_files.append(p)

    frames: list[pd.DataFrame] = []
    for p in zip_files:
        if allow_metadata_only:
            df = read_binance_csv_from_zip(p, expected_columns=FUNDING_COLUMNS)
        else:
            df = read_binance_zip_cached(p, expected_columns=FUNDING_COLUMNS)
        if df.empty:
            continue
        if "calc_time" not in df.columns and len(df.columns) >= 3:
            df.columns = list(FUNDING_COLUMNS[: len(df.columns)])
        df["calc_time"] = normalize_epoch_ms_series(df["calc_time"])
        if "last_funding_rate" in df.columns:
            df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
        if "funding_interval_hours" in df.columns:
            df["funding_interval_hours"] = pd.to_numeric(
                df["funding_interval_hours"], errors="coerce"
            ).astype("float64")
        if not allow_metadata_only:
            df = df.loc[df["calc_time"] < SEALED_CUTOFF_MS].copy()
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS) + ["symbol"])

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("calc_time").drop_duplicates(subset=["calc_time"], keep="first").reset_index(drop=True)
    out["symbol"] = symbol
    assert_unsealed(out["calc_time"], allow_metadata_only=allow_metadata_only)
    return out


# ---------------------------------------------------------------------------
# RT-P0-04 — Contract Epoch Splitter
# ---------------------------------------------------------------------------

def _split_single_symbol_epochs(
    g: pd.DataFrame,
    min_halt_hours: int,
    mig_ms_list: list[int],
    burn_in_hours: int,
    interval_hours: int,
) -> pd.DataFrame:
    out = g.copy()
    ot_arr = np.array([to_utc_ms(v) for v in out["open_time"]], dtype=np.int64)
    order = np.argsort(ot_arr, kind="mergesort")
    out = out.iloc[order].reset_index(drop=True)
    ot_arr = ot_arr[order]

    vol_arr = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    active = vol_arr > 0.0
    # Exclude flat OHLC + zero-trade frozen bars from active count when columns exist
    trades_col = "trades" if "trades" in out.columns else ("count" if "count" in out.columns else None)
    if trades_col is not None and all(c in out.columns for c in ("open", "high", "low", "close")):
        o = pd.to_numeric(out["open"], errors="coerce").to_numpy(dtype=np.float64)
        h = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype=np.float64)
        l = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype=np.float64)
        c = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=np.float64)
        tr = pd.to_numeric(out[trades_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        flat_zero_trades = (o == h) & (h == l) & (l == c) & (tr <= 0.0)
        active = active & (~flat_zero_trades)
    n = len(out)

    contract_epoch = np.zeros(n, dtype=np.int64)
    burn_in_ok = np.zeros(n, dtype=bool)
    force_close_flag = np.zeros(n, dtype=bool)
    in_halt = np.zeros(n, dtype=bool)
    epoch_bar_age_hours = np.full(n, -1, dtype=np.int64)
    epoch_prior_active_bars = np.full(n, -1, dtype=np.int64)
    required_active_bars = (int(burn_in_hours) + int(interval_hours) - 1) // int(interval_hours)

    active_idx = np.flatnonzero(active)
    if len(active_idx) == 0:
        out["open_time_ms"] = ot_arr
        out["contract_epoch"] = contract_epoch
        out["epoch_bar_age_hours"] = epoch_bar_age_hours
        out["epoch_prior_active_bars"] = epoch_prior_active_bars
        out["burn_in_ok"] = burn_in_ok
        out["force_close_flag"] = force_close_flag
        out["in_halt"] = ~active
        if "symbol" in out.columns:
            out["entity_id"] = [f"{s}#e0" for s in out["symbol"]]
        return out

    mig_sorted = sorted(int(m) for m in mig_ms_list)
    first_act = int(active_idx[0])
    last_act = int(active_idx[-1])

    # Pre-launch zero-vol bars belong to epoch 0 and are marked in_halt
    if first_act > 0:
        in_halt[:first_act] = True

    cur_epoch = 0
    cur_epoch_start_ms = int(ot_arr[first_act])
    prior_active_bars = 0
    prev_act_i = first_act

    contract_epoch[first_act] = cur_epoch
    epoch_bar_age_hours[first_act] = 0
    epoch_prior_active_bars[first_act] = 0
    burn_in_ok[first_act] = (0 >= burn_in_hours) and (0 >= required_active_bars)

    for k in range(1, len(active_idx)):
        i = int(active_idx[k])
        prev_ts = int(ot_arr[prev_act_i])
        curr_ts = int(ot_arr[i])

        # Inactive hours strictly between two active bars (0 for adjacent bars)
        gap_inactive_hours = (curr_ts - prev_ts) // HOUR_MS - interval_hours
        halt_split = gap_inactive_hours >= min_halt_hours
        mig_split = any(prev_ts < m_ts <= curr_ts for m_ts in mig_sorted)

        # Any intervening zero-vol rows sit in halt (or inactive) region
        if i > prev_act_i + 1:
            contract_epoch[prev_act_i + 1 : i] = cur_epoch
            in_halt[prev_act_i + 1 : i] = True

        if halt_split or mig_split:
            force_close_flag[prev_act_i] = True
            cur_epoch += 1
            cur_epoch_start_ms = curr_ts
            prior_active_bars = 0
        else:
            prior_active_bars += 1

        contract_epoch[i] = cur_epoch
        age_h = (curr_ts - cur_epoch_start_ms) // HOUR_MS
        epoch_bar_age_hours[i] = age_h
        epoch_prior_active_bars[i] = prior_active_bars
        burn_in_ok[i] = (age_h >= burn_in_hours) and (prior_active_bars >= required_active_bars)
        prev_act_i = i

    # Trailing zero-vol bars after last active bar
    if last_act < n - 1:
        contract_epoch[last_act + 1 :] = cur_epoch
        in_halt[last_act + 1 :] = True
        trailing_inactive_h = (int(ot_arr[-1]) - int(ot_arr[last_act])) // HOUR_MS
        if trailing_inactive_h >= min_halt_hours:
            force_close_flag[last_act] = True

    out["open_time_ms"] = ot_arr
    out["contract_epoch"] = contract_epoch
    out["epoch_bar_age_hours"] = epoch_bar_age_hours
    out["epoch_prior_active_bars"] = epoch_prior_active_bars
    out["burn_in_ok"] = burn_in_ok
    out["force_close_flag"] = force_close_flag
    out["in_halt"] = in_halt
    if "symbol" in out.columns:
        out["entity_id"] = [f"{s}#e{int(e)}" for s, e in zip(out["symbol"], contract_epoch)]
    return out


def split_contract_epochs(
    df: pd.DataFrame,
    min_halt_hours: int = 24,
    migration_timestamps_ms: Optional[Mapping[str, Iterable[int]] | Iterable[int]] = None,
    burn_in_hours: int = BURNIN_HOURS,
    interval_hours: int = 1,
) -> pd.DataFrame:
    """Split tickers into distinct ``(symbol, contract_epoch)`` entities (RT-P0-04).

    Splits at every:
    1. Active-trading halt >= ``min_halt_hours`` (missing bars or ``volume == 0`` inside
       ``[first_active, last_active]``), OR
    2. Explicit migration / ``*SETTLED`` / ``onboardDate`` timestamp boundary.

    Outputs ``contract_epoch``, ``epoch_bar_age_hours``, ``epoch_prior_active_bars``,
    ``burn_in_ok`` (requiring BOTH elapsed hours >= ``burn_in_hours`` AND prior active
    non-frozen bars >= ``ceil(burn_in_hours / interval_hours)`` per epoch),
    ``force_close_flag`` at the last active bar before each halt/migration (and trailing
    delisting halt >= ``min_halt_hours``), and ``in_halt``.
    """
    if df.empty:
        out = df.copy()
        for col in ("open_time_ms", "contract_epoch", "epoch_bar_age_hours", "epoch_prior_active_bars"):
            out[col] = pd.Series(dtype="int64")
        for col in ("burn_in_ok", "force_close_flag", "in_halt"):
            out[col] = pd.Series(dtype="bool")
        return out

    if "symbol" in df.columns:
        parts: list[pd.DataFrame] = []
        for sym, grp in df.groupby("symbol", sort=False):
            if isinstance(migration_timestamps_ms, Mapping):
                mig_list = [to_utc_ms(x) for x in migration_timestamps_ms.get(str(sym), ())]
            elif migration_timestamps_ms is not None:
                mig_list = [to_utc_ms(x) for x in migration_timestamps_ms]
            else:
                mig_list = []
            parts.append(
                _split_single_symbol_epochs(
                    grp,
                    min_halt_hours=min_halt_hours,
                    mig_ms_list=mig_list,
                    burn_in_hours=burn_in_hours,
                    interval_hours=interval_hours,
                )
            )
        return pd.concat(parts, ignore_index=True)

    mig_list = []
    if migration_timestamps_ms is not None and not isinstance(migration_timestamps_ms, Mapping):
        mig_list = [to_utc_ms(x) for x in migration_timestamps_ms]
    return _split_single_symbol_epochs(
        df,
        min_halt_hours=min_halt_hours,
        mig_ms_list=mig_list,
        burn_in_hours=burn_in_hours,
        interval_hours=interval_hours,
    )


def compute_force_close_cost(
    position_notional: float,
    side_fee_bps: float = TAKER_FEE_BPS_PER_SIDE,
    half_spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> float:
    """Compute one-way forced-close execution cost in USDT (default: 5.0 bps VIP 0 taker)."""
    total_bps = float(side_fee_bps) + float(half_spread_bps) + float(slippage_bps)
    return abs(float(position_notional)) * (total_bps / 10_000.0)


def ensure_no_cross_epoch_windows(
    epochs: Sequence[int] | np.ndarray,
    window_starts: Sequence[int] | np.ndarray,
    window_ends: Sequence[int] | np.ndarray,
) -> None:
    """Assert every inclusive window ``[s, e]`` stays strictly inside a single ``contract_epoch``."""
    ep = np.asarray(epochs)
    for s, e in zip(window_starts, window_ends):
        s_i, e_i = int(s), int(e)
        if s_i < 0 or e_i < s_i or e_i >= len(ep):
            raise ValueError(f"Invalid window bounds [{s_i}, {e_i}] for length {len(ep)}.")
        seg = ep[s_i : e_i + 1]
        if not np.all(seg == seg[0]):
            raise ValueError(
                f"Cross-epoch window detected in [{s_i}, {e_i}]: epochs={np.unique(seg).tolist()}."
            )


# ---------------------------------------------------------------------------
# RT-P0-09 — Funding Timestamp Snapping, Delta Interval, & Missing Masks
# ---------------------------------------------------------------------------

def snap_funding_timestamps(
    df: pd.DataFrame,
    max_jitter_ms: int = MAX_FUNDING_JITTER_MS,
    prev_snapped_ms: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snap funding ``calc_time`` to nearest exact UTC hour and derive ``interval_h`` from delta.

    NEVER uses the CSV ``funding_interval_hours`` column to compute ``interval_h`` or
    ``hourly_funding_rate``. Any row with ``|calc_time - snapped_ms| > max_jitter_ms`` is
    quarantined into the second returned DataFrame.

    Returns ``(clean_df, quarantined_df)``.
    """
    if df.empty:
        empty = df.copy()
        for col in ("calc_time_ms", "snapped_ms", "jitter_ms"):
            empty[col] = pd.Series(dtype="int64")
        empty["jitter_quarantined"] = pd.Series(dtype="bool")
        empty["interval_h"] = pd.Series(dtype="float64")
        empty["hourly_funding_rate"] = pd.Series(dtype="float64")
        empty["csv_interval_mismatch"] = pd.Series(dtype="bool")
        return empty.copy(), empty.copy()

    work = df.copy()
    ct_ms = normalize_epoch_ms_series(work["calc_time"]).to_numpy(dtype=np.int64)
    snapped_ms = ((ct_ms + HOUR_MS // 2) // HOUR_MS) * HOUR_MS
    jitter_ms = ct_ms - snapped_ms
    quarantined_mask = np.abs(jitter_ms) > int(max_jitter_ms)

    work["calc_time_ms"] = ct_ms
    work["snapped_ms"] = snapped_ms
    work["jitter_ms"] = jitter_ms
    work["jitter_quarantined"] = quarantined_mask

    quarantined_df = work.loc[quarantined_mask].copy().reset_index(drop=True)
    quarantined_df["interval_h"] = np.nan
    quarantined_df["hourly_funding_rate"] = np.nan
    quarantined_df["csv_interval_mismatch"] = False

    clean_df = work.loc[~quarantined_mask].copy()
    clean_df = clean_df.sort_values(["snapped_ms", "calc_time_ms"])
    clean_df = clean_df.drop_duplicates(subset=["snapped_ms"], keep="first").reset_index(drop=True)

    # Derive interval_h STRICTLY from Δ(snapped calc_time) — NEVER from CSV column!
    # RT-P1-03: Never bridge Δcalc_time across a quarantined (> max_jitter_ms) row.
    sn_arr = clean_df["snapped_ms"].to_numpy(dtype=np.int64)
    q_ct_arr = (
        quarantined_df["calc_time_ms"].to_numpy(dtype=np.int64)
        if not quarantined_df.empty
        else np.empty(0, dtype=np.int64)
    )
    q_sn_arr = (
        quarantined_df["snapped_ms"].to_numpy(dtype=np.int64)
        if not quarantined_df.empty
        else np.empty(0, dtype=np.int64)
    )

    def _has_quarantined_between(lo_ms: int, hi_ms: int) -> bool:
        if q_ct_arr.size == 0:
            return False
        return bool(
            np.any((q_ct_arr > lo_ms) & (q_ct_arr < hi_ms))
            or np.any((q_sn_arr > lo_ms) & (q_sn_arr < hi_ms))
        )

    interval_h = np.full(len(clean_df), np.nan, dtype=np.float64)
    if len(clean_df) >= 1 and prev_snapped_ms is not None:
        prev_ms_i = int(prev_snapped_ms)
        dt_h = (sn_arr[0] - prev_ms_i) / float(HOUR_MS)
        if dt_h > 0 and not _has_quarantined_between(prev_ms_i, int(sn_arr[0])):
            interval_h[0] = dt_h
    if len(clean_df) >= 2:
        for i in range(1, len(clean_df)):
            lo_ms = int(sn_arr[i - 1])
            hi_ms = int(sn_arr[i])
            dt_h = (hi_ms - lo_ms) / float(HOUR_MS)
            if dt_h > 0 and not _has_quarantined_between(lo_ms, hi_ms):
                interval_h[i] = dt_h

    clean_df["interval_h"] = interval_h
    rates = pd.to_numeric(clean_df["last_funding_rate"], errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        hourly = np.where(np.isfinite(interval_h) & (interval_h > 0), rates / interval_h, np.nan)
    clean_df["hourly_funding_rate"] = hourly

    # Audit-only comparison against CSV column (does NOT affect interval_h or hourly_funding_rate)
    if "funding_interval_hours" in clean_df.columns:
        csv_col = pd.to_numeric(clean_df["funding_interval_hours"], errors="coerce").to_numpy(dtype=np.float64)
        mismatch = np.isfinite(interval_h) & np.isfinite(csv_col) & (csv_col != interval_h)
        clean_df["csv_interval_mismatch"] = mismatch
    else:
        clean_df["csv_interval_mismatch"] = False

    return clean_df, quarantined_df


def mask_missing_months(
    panel_df: pd.DataFrame,
    symbol_month_availability: Mapping[tuple[str, str], Mapping[str, bool]],
    required_streams: Sequence[str] = (
        "fundingRate",
        "markPriceKlines_1h",
        "premiumIndexKlines_1h",
    ),
    value_cols_to_mask: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Explicitly mask missing funding/mark/premium symbol-months as ``NaN`` & ``tradable = False``.

    Never zero-fills missing symbol-months.
    """
    out = panel_df.copy()
    if "symbol" not in out.columns:
        raise ValueError("panel_df must contain a 'symbol' column.")

    if "month" in out.columns:
        months = out["month"].astype(str).to_numpy()
    elif "open_time" in out.columns:
        ms_arr = np.array([to_utc_ms(v) for v in out["open_time"]], dtype=np.int64)
        months = np.array(
            [datetime.fromtimestamp(m / 1000.0, tz=timezone.utc).strftime("%Y-%m") for m in ms_arr]
        )
    else:
        raise ValueError("panel_df must contain either 'month' or 'open_time'.")

    syms = out["symbol"].astype(str).to_numpy()
    tradable = np.ones(len(out), dtype=bool)
    missing_stream_reason: list[str] = []

    for i, (sym, ym) in enumerate(zip(syms, months)):
        avail = symbol_month_availability.get((sym, ym))
        if avail is None:
            tradable[i] = False
            missing_stream_reason.append("missing_entry")
            continue
        missing = [s for s in required_streams if not bool(avail.get(s, False))]
        if missing:
            tradable[i] = False
            missing_stream_reason.append(",".join(missing))
        else:
            missing_stream_reason.append("")

    if value_cols_to_mask is None:
        default_candidates = (
            "funding_rate",
            "last_funding_rate",
            "hourly_funding_rate",
            "funding_per_h",
            "mark_close",
            "mark_open",
            "premium_close",
            "premium_open",
        )
        cols = [c for c in default_candidates if c in out.columns]
    else:
        cols = [c for c in value_cols_to_mask if c in out.columns]

    mask_bad = ~tradable
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
        out.loc[mask_bad, c] = np.nan

    if "tradable" in out.columns:
        out["tradable"] = out["tradable"].astype(bool) & tradable
    else:
        out["tradable"] = tradable
    out["missing_stream_reason"] = missing_stream_reason
    return out


# ---------------------------------------------------------------------------
# RT-P0-10 — Pre-training Daily Patch, k <= 3d Recency, & Frozen-Bar Mask
# ---------------------------------------------------------------------------

def _expected_hours_in_month(ym: str) -> int:
    year, month = int(ym[:4]), int(ym[5:7])
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        nxt = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        nxt = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    return int((nxt - start).total_seconds() // 3600)


def _prev_ym(ym: str) -> str:
    year, month = int(ym[:4]), int(ym[5:7])
    if month == 1:
        return f"{year - 1:04d}-12"
    return f"{year:04d}-{month - 1:02d}"


def find_missing_pretrain_gap_symbols(
    cache_root: Path | str = S3_CACHE_ROOT,
) -> dict[str, list[str]]:
    """Return ``{sym: [missing_dates...]}`` for cached Pre-training 1h gap windows."""
    cache_root = Path(cache_root)
    result: dict[str, list[str]] = {}
    for ym, gap_dates in PRETRAIN_GAP_WINDOWS.items():
        prev_ym = _prev_ym(ym)
        # Build set of exact expected open_time ms for each gap date
        date_expected_ms: dict[str, set[int]] = {}
        for d in gap_dates:
            dt0 = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            base_ms = to_utc_ms(dt0)
            date_expected_ms[d] = {base_ms + h * HOUR_MS for h in range(24)}

        pattern = cache_root / "klines"
        for zip_path in sorted(pattern.glob(f"*/1h/*-1h-{ym}.zip")):
            sym = zip_path.name.split("-1h-")[0]
            df = read_binance_zip_cached(zip_path, expected_columns=KLINE_COLUMNS)
            if df.empty:
                continue
            if "open_time" not in df.columns:
                df.columns = list(KLINE_COLUMNS[: len(df.columns)])
            present_ms = set(normalize_epoch_ms_series(df["open_time"]).tolist())
            first_present_ms = min(present_ms)
            # A symbol existed prior to the month if it has a cached prior-month 1d or 1h archive
            existed_prior = (
                (pattern / sym / "1d" / f"{sym}-1d-{prev_ym}.zip").exists()
                or (pattern / sym / "1h" / f"{sym}-1h-{prev_ym}.zip").exists()
            )
            for d, exp_set in date_expected_ms.items():
                # Skip pre-launch dates for symbols newly listed mid-month (e.g., FTTUSDT 2022-04-15)
                if not existed_prior and max(exp_set) < first_present_ms:
                    continue
                if not exp_set.issubset(present_ms):
                    result.setdefault(sym, []).append(d)
    for sym in result:
        result[sym] = sorted(set(result[sym]))
    return result


def _is_valid_zip_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _download_single_daily_zip(sym: str, date_str: str, patch_root: Path, timeout_s: float) -> tuple[str, str, str, int]:
    """Download one daily 1h kline zip if not cached. Returns (sym, date, status, n_rows)."""
    # Strict unsealed Pre-training guard
    dt_ms = to_utc_ms(f"{date_str} 00:00:00Z")
    assert_unsealed(dt_ms)
    if dt_ms > PRETRAIN_END_MS:
        raise SealedSliceError(f"Daily patch restricted to Pre-training (< 2022-10-10), got {date_str}.")

    dest_dir = patch_root / sym
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{sym}-1h-{date_str}.zip"

    if _is_valid_zip_file(dest):
        df = read_binance_csv_from_zip(dest, expected_columns=KLINE_COLUMNS)
        return sym, date_str, "cached", len(df)

    url = BINANCE_VISION_DAILY_1H_URL.format(sym=sym, date=date_str)
    req = urllib.request.Request(url, headers={"User-Agent": "quant-research-pipeline/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return sym, date_str, f"http_{resp.status}", 0
            data = resp.read()
    except urllib.error.HTTPError as e:
        return sym, date_str, f"http_{e.code}", 0
    except Exception as e:
        return sym, date_str, f"error:{type(e).__name__}", 0

    tmp = dest.with_suffix(".zip.part")
    tmp.write_bytes(data)
    if not _is_valid_zip_file(tmp):
        tmp.unlink(missing_ok=True)
        return sym, date_str, "bad_zip", 0
    tmp.replace(dest)
    df = read_binance_csv_from_zip(dest, expected_columns=KLINE_COLUMNS)
    return sym, date_str, "downloaded", len(df)


def fetch_and_patch_pretrain_1h_gaps(
    symbols_dates: Optional[Mapping[str, Sequence[str]]] = None,
    cache_root: Path | str = S3_CACHE_ROOT,
    patch_root: Path | str = DAILY_PATCH_CACHE_ROOT,
    max_workers: int = 8,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Download & cache missing Pre-training 1h bars for ``2022-02-26..28`` and ``2022-04-01..02``.

    Strictly unsealed Pre-training dates only (< 2022-10-10). Uses disk cache in ``patch_root``
    and multi-threaded downloads for uncached files.
    """
    cache_root = Path(cache_root)
    patch_root = Path(patch_root)
    patch_root.mkdir(parents=True, exist_ok=True)

    targets = (
        {s: list(ds) for s, ds in symbols_dates.items()}
        if symbols_dates is not None
        else find_missing_pretrain_gap_symbols(cache_root=cache_root)
    )

    jobs: list[tuple[str, str]] = []
    for sym, dates in sorted(targets.items()):
        for d in sorted(dates):
            dt_ms = to_utc_ms(f"{d} 00:00:00Z")
            assert_unsealed(dt_ms)
            if dt_ms >= to_utc_ms("2022-10-10 00:00:00Z"):
                raise SealedSliceError(f"Refusing to patch date >= 2022-10-10: {sym} {d}")
            jobs.append((sym, d))

    downloaded = 0
    cached = 0
    failed: list[tuple[str, str, str]] = []
    recovered_by_sym_date: dict[str, int] = {}
    recovered_by_month: dict[str, int] = {"2022-02": 0, "2022-04": 0}
    total_recovered = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_single_daily_zip, s, d, patch_root, timeout_s) for s, d in jobs]
        for fut in as_completed(futs):
            sym, d, status, n_rows = fut.result()
            if status == "downloaded":
                downloaded += 1
            elif status == "cached":
                cached += 1
            else:
                failed.append((sym, d, status))
            if n_rows > 0:
                recovered_by_sym_date[f"{sym}:{d}"] = n_rows
                ym = d[:7]
                recovered_by_month[ym] = recovered_by_month.get(ym, 0) + n_rows
                total_recovered += n_rows

    return {
        "n_jobs": len(jobs),
        "n_symbols": len(targets),
        "files_downloaded": downloaded,
        "files_cached": cached,
        "files_failed": failed,
        "recovered_by_month": recovered_by_month,
        "total_recovered_bars": total_recovered,
        "recovered_by_sym_date": recovered_by_sym_date,
    }


def causal_recency_eligible(
    active_dates_by_sym: Mapping[str, Sequence[Any]],
    month_start_utc: Any,
    max_inactive_hours: int = RECENCY_MAX_INACTIVE_HOURS,
) -> dict[str, bool]:
    """Causal ``k <= 3d`` active-trading recency filter evaluated at ``month_start_utc``.

    Only considers active timestamps (``volume > 0``) strictly ``< month_start_utc``.
    A symbol is eligible iff ``max(active_ts < M_start) >= M_start - max_inactive_hours``.
    """
    m_start_ms = to_utc_ms(month_start_utc)
    cutoff_ms = m_start_ms - int(max_inactive_hours) * HOUR_MS
    out: dict[str, bool] = {}
    for sym, ts_list in active_dates_by_sym.items():
        if not ts_list:
            out[sym] = False
            continue
        prior = [t for t in (to_utc_ms(x) for x in ts_list) if t < m_start_ms]
        if not prior:
            out[sym] = False
        else:
            out[sym] = max(prior) >= cutoff_ms
    return out


def mask_frozen_bars(
    df: pd.DataFrame,
    price_cols: tuple[str, str, str, str] = ("open", "high", "low", "close"),
    vol_col: str = "volume",
    trades_col: Optional[str] = None,
) -> pd.DataFrame:
    """Hard-mask frozen bars: ``volume == 0`` OR (``O == H == L == C`` AND ``trades == 0``).

    Replaces returns/vol/targets on frozen bars (and returns bridging a frozen bar) with ``NaN``
    so zero fake 0.0 returns enter statistics or training. Flags ``halt_force_close = True``
    on halt onset (transition from active -> frozen).
    """
    out = df.copy()
    o_col, h_col, l_col, c_col = price_cols
    if trades_col is None:
        if "trades" in out.columns:
            trades_col = "trades"
        elif "count" in out.columns:
            trades_col = "count"

    vol = pd.to_numeric(out[vol_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    o = pd.to_numeric(out[o_col], errors="coerce").to_numpy(dtype=np.float64)
    h = pd.to_numeric(out[h_col], errors="coerce").to_numpy(dtype=np.float64)
    l = pd.to_numeric(out[l_col], errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(out[c_col], errors="coerce").to_numpy(dtype=np.float64)

    flat_ohlc = (o == h) & (h == l) & (l == c)
    if trades_col is not None and trades_col in out.columns:
        trades = pd.to_numeric(out[trades_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        is_frozen = (vol <= 0.0) | (flat_ohlc & (trades <= 0.0))
    else:
        is_frozen = vol <= 0.0

    n = len(out)
    log_ret = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_ret = np.log(c[1:] / c[:-1])
        valid_pair = (~is_frozen[1:]) & (~is_frozen[:-1]) & np.isfinite(raw_ret)
        log_ret[1:] = np.where(valid_pair, raw_ret, np.nan)

    prev_frozen = np.zeros(n, dtype=bool)
    next_frozen = np.zeros(n, dtype=bool)
    if n >= 2:
        prev_frozen[1:] = is_frozen[:-1]
        next_frozen[:-1] = is_frozen[1:]

    # Halt onset: active bar transitioning immediately into frozen bar
    if n >= 2:
        halt_force_close = np.zeros(n, dtype=bool)
        halt_force_close[1:] = is_frozen[1:] & (~is_frozen[:-1])
    else:
        halt_force_close = np.zeros(n, dtype=bool)

    last_active_before_halt = (~is_frozen) & next_frozen

    out["is_frozen"] = is_frozen
    out["log_return_1h"] = log_ret
    out["halt_force_close"] = halt_force_close
    out["last_active_before_halt"] = last_active_before_halt

    # Mask any pre-existing return, volatility, or target columns to NaN on frozen bars
    for col in out.columns:
        if col in ("log_return_1h",):
            continue
        if col.startswith(("ret_", "return_", "sigma_", "vol_est", "target_")):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
            out.loc[is_frozen, col] = np.nan

    return out


def filter_replay_memory_rows(df: pd.DataFrame, frozen_col: str = "is_frozen") -> pd.DataFrame:
    """Reject all frozen rows before replay-memory insertion (0 frozen entries allowed)."""
    if frozen_col not in df.columns:
        df = mask_frozen_bars(df)
    clean = df.loc[~df[frozen_col].astype(bool)].copy().reset_index(drop=True)
    if not clean.empty and clean[frozen_col].astype(bool).any():
        raise AssertionError("Replay memory invariant violated: frozen bar leaked past filter.")
    return clean
