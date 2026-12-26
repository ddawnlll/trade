"""Canonical UTC split boundaries, 25h open-time purge gap, and runtime seal guard.

Implements RT-P0-05 from locked ``research/phase1/phase1_preregistration.md``:
- Pre-training: 2021-01-01 00:00Z .. 2022-10-10 23:00Z (last valid h=24 open_time: 2022-10-09 22:00Z)
- Purge Gap 1:  2022-10-11 00:00Z .. 2022-10-11 23:00Z (excluded)
- Selection:    2022-10-12 00:00Z .. 2023-12-17 23:00Z (last valid h=24 open_time: 2023-12-16 22:00Z)
- Purge Gap 2:  2023-12-18 00:00Z .. 2023-12-18 23:00Z (excluded + SEALED)
- Final:        2023-12-19 00:00Z .. 2026-11-30 23:00Z (SEALED)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Union

import numpy as np
import pandas as pd

# Immutable seed for RT loader tests (phase1_preregistration.md Sec 3)
SEED_RT_LOADERS: int = 20260105

# Exact integer millisecond constants
MINUTE_MS: int = 60_000
HOUR_MS: int = 3_600_000
DAY_MS: int = 86_400_000
PBAR_DELAY_MINUTES: int = 5
PBAR_DELAY_MS: int = PBAR_DELAY_MINUTES * MINUTE_MS
US_TIMESTAMP_THRESHOLD: int = 10**14
# Reject ambiguous Unix-seconds ints/floats (< 2001-09-09T01:46:40Z in ms)
MS_TIMESTAMP_MIN: int = 10**12

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


class SealedSliceError(Exception):
    """Raised on any non-metadata access to Purge Gap 2 or Final (>= 2023-12-18 00:00Z)."""


class LeakageDetectedError(Exception):
    """Raised when a causality, fill-proxy, or scaler leakage audit detects look-ahead."""


def _utc_ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, tz="UTC")


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    delta = dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


# Canonical UTC boundaries (pd.Timestamp, UTC-aware)
PRETRAIN_START: pd.Timestamp = _utc_ts(2021, 1, 1, 0, 0)
PRETRAIN_END: pd.Timestamp = _utc_ts(2022, 10, 10, 23, 0)
PRETRAIN_LAST_H24: pd.Timestamp = _utc_ts(2022, 10, 9, 22, 0)

GAP1_START: pd.Timestamp = _utc_ts(2022, 10, 11, 0, 0)
GAP1_END: pd.Timestamp = _utc_ts(2022, 10, 11, 23, 0)

SEL_START: pd.Timestamp = _utc_ts(2022, 10, 12, 0, 0)
SEL_END: pd.Timestamp = _utc_ts(2023, 12, 17, 23, 0)
SEL_LAST_H24: pd.Timestamp = _utc_ts(2023, 12, 16, 22, 0)

GAP2_START: pd.Timestamp = _utc_ts(2023, 12, 18, 0, 0)
GAP2_END: pd.Timestamp = _utc_ts(2023, 12, 18, 23, 0)

FINAL_START: pd.Timestamp = _utc_ts(2023, 12, 19, 0, 0)
FINAL_END: pd.Timestamp = _utc_ts(2026, 11, 30, 23, 0)

# Exact integer epoch-millisecond counterparts (immune to pandas 3.x datetime unit differences)
PRETRAIN_START_MS: int = _utc_ms(2021, 1, 1, 0, 0)
PRETRAIN_END_MS: int = _utc_ms(2022, 10, 10, 23, 0)
PRETRAIN_LAST_H24_MS: int = _utc_ms(2022, 10, 9, 22, 0)

GAP1_START_MS: int = _utc_ms(2022, 10, 11, 0, 0)
GAP1_END_MS: int = _utc_ms(2022, 10, 11, 23, 0)

SEL_START_MS: int = _utc_ms(2022, 10, 12, 0, 0)
SEL_END_MS: int = _utc_ms(2023, 12, 17, 23, 0)
SEL_LAST_H24_MS: int = _utc_ms(2023, 12, 16, 22, 0)

GAP2_START_MS: int = _utc_ms(2023, 12, 18, 0, 0)
GAP2_END_MS: int = _utc_ms(2023, 12, 18, 23, 0)

FINAL_START_MS: int = _utc_ms(2023, 12, 19, 0, 0)
FINAL_END_MS: int = _utc_ms(2026, 11, 30, 23, 0)

# Runtime hard seal cutoff: anything >= 2023-12-18 00:00:00 UTC is sealed
SEALED_CUTOFF_MS: int = GAP2_START_MS

_SLICE_BOUNDS_MS = {
    "pretrain": (PRETRAIN_START_MS, GAP1_START_MS),
    "pre_training": (PRETRAIN_START_MS, GAP1_START_MS),
    "pre-training": (PRETRAIN_START_MS, GAP1_START_MS),
    "selection": (SEL_START_MS, GAP2_START_MS),
    "sel": (SEL_START_MS, GAP2_START_MS),
}

_SEALED_SLICE_NAMES = {"final", "test", "gap2", "purge_gap_2"}

TimestampLike = Union[int, np.integer, float, pd.Timestamp, datetime, np.datetime64, str]


def to_utc_ms(ts: TimestampLike) -> int:
    """Convert a scalar timestamp (ms/us int, datetime, pd.Timestamp, np.datetime64, ISO str) to UTC epoch ms.

    RT-P1-02: Explicitly rejects booleans, None, NaT, NaN, +/-inf, and ambiguous Unix-seconds ints (< 1e12).
    """
    if ts is None or ts is pd.NaT:
        raise ValueError("Cannot convert None or NaT timestamp to UTC ms.")
    if isinstance(ts, (bool, np.bool_)):
        raise ValueError("Cannot convert boolean timestamp to UTC ms.")
    if isinstance(ts, (int, np.integer)):
        val = int(ts)
        if val < MS_TIMESTAMP_MIN:
            raise ValueError(
                f"Ambiguous or invalid integer timestamp {val} (< {MS_TIMESTAMP_MIN}); "
                "expected UTC epoch milliseconds (>= 1e12) or microseconds (>= 1e14)."
            )
        return val // 1_000 if val >= US_TIMESTAMP_THRESHOLD else val
    if isinstance(ts, (float, np.floating)):
        fval = float(ts)
        if not np.isfinite(fval):
            raise ValueError(f"Cannot convert non-finite timestamp {fval!r} to UTC ms.")
        val = int(fval)
        if val < MS_TIMESTAMP_MIN:
            raise ValueError(
                f"Ambiguous or invalid float timestamp {fval!r} (< {MS_TIMESTAMP_MIN}); "
                "expected UTC epoch milliseconds (>= 1e12) or microseconds (>= 1e14)."
            )
        return val // 1_000 if val >= US_TIMESTAMP_THRESHOLD else val
    if isinstance(ts, pd.Timestamp):
        if pd.isna(ts):
            raise ValueError("Cannot convert NaT pd.Timestamp to UTC ms.")
        if ts.tzinfo is None:
            dt = ts.to_pydatetime().replace(tzinfo=timezone.utc)
        else:
            dt = ts.tz_convert("UTC").to_pydatetime()
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000
    if isinstance(ts, datetime):
        dt = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000
    if isinstance(ts, np.datetime64):
        if np.isnat(ts):
            raise ValueError("Cannot convert np.datetime64('NaT') timestamp to UTC ms.")
        return to_utc_ms(pd.Timestamp(ts))
    if isinstance(ts, str):
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            raise ValueError(f"Cannot convert string timestamp {ts!r} to UTC ms (parsed as NaT).")
        return to_utc_ms(parsed)
    raise TypeError(f"Unsupported timestamp type: {type(ts).__name__}")


def _to_utc_ms_array(values: Any) -> np.ndarray:
    """Convert an array-like of timestamps to a 1D int64 numpy array of UTC epoch ms."""
    if isinstance(values, pd.Series):
        if pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError("Cannot convert boolean Series to UTC ms timestamps.")
        if pd.api.types.is_integer_dtype(values.dtype):
            arr = values.to_numpy(dtype=np.int64, copy=False)
            if arr.size > 0 and int(arr.min()) < MS_TIMESTAMP_MIN:
                raise ValueError(
                    f"Ambiguous or invalid integer timestamp {int(arr.min())} (< {MS_TIMESTAMP_MIN})."
                )
            return np.where(arr >= US_TIMESTAMP_THRESHOLD, arr // 1_000, arr)
        return np.fromiter((to_utc_ms(v) for v in values), dtype=np.int64, count=len(values))
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.bool_):
            raise ValueError("Cannot convert boolean ndarray to UTC ms timestamps.")
        if np.issubdtype(values.dtype, np.integer):
            arr = values.astype(np.int64, copy=False)
            if arr.size > 0 and int(arr.min()) < MS_TIMESTAMP_MIN:
                raise ValueError(
                    f"Ambiguous or invalid integer timestamp {int(arr.min())} (< {MS_TIMESTAMP_MIN})."
                )
            return np.where(arr >= US_TIMESTAMP_THRESHOLD, arr // 1_000, arr)
    seq = list(values)
    return np.fromiter((to_utc_ms(v) for v in seq), dtype=np.int64, count=len(seq))


def assert_unsealed(ts: Any, allow_metadata_only: bool = False) -> None:
    """Raise ``SealedSliceError`` if any timestamp is >= 2023-12-18 00:00:00 UTC.

    RT-P1-02: Explicitly rejects None, pd.NaT, np.datetime64('NaT'), NaN, +/-inf,
    booleans, and ambiguous Unix-seconds ints (< 1e12) with ``ValueError``.
    Accepts a scalar timestamp (ms/us int, pd.Timestamp, datetime, np.datetime64, ISO str)
    or an iterable / pandas Series / numpy array of timestamps.
    """
    if allow_metadata_only:
        return

    if ts is None or ts is pd.NaT:
        raise ValueError("Invalid timestamp: None or pd.NaT cannot pass unsealed check.")
    if isinstance(ts, (bool, np.bool_)):
        raise ValueError("Invalid timestamp: boolean cannot pass unsealed check.")

    if isinstance(ts, (int, np.integer, float, np.floating, pd.Timestamp, datetime, np.datetime64, str)):
        ts_ms = to_utc_ms(ts)
        if ts_ms >= SEALED_CUTOFF_MS:
            dt_str = datetime.fromtimestamp(ts_ms / 1_000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%fZ")
            raise SealedSliceError(
                f"Access blocked: timestamp {dt_str} ({ts_ms} ms) is inside sealed Gap 2 / Final "
                f"(cutoff >= 2023-12-18 00:00:00Z, {SEALED_CUTOFF_MS} ms)."
            )
        return

    if isinstance(ts, (pd.Series, pd.Index, np.ndarray, list, tuple)):
        if len(ts) == 0:
            return
        arr = _to_utc_ms_array(ts)
        max_ms = int(arr.max())
        if max_ms >= SEALED_CUTOFF_MS:
            dt_str = datetime.fromtimestamp(max_ms / 1_000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%fZ")
            n_bad = int((arr >= SEALED_CUTOFF_MS).sum())
            raise SealedSliceError(
                f"Access blocked: {n_bad} timestamp(s) >= sealed cutoff 2023-12-18 00:00:00Z "
                f"(max={dt_str}, {max_ms} ms)."
            )
        return

    if isinstance(ts, Iterable):
        assert_unsealed(list(ts), allow_metadata_only=False)
        return

    raise TypeError(f"Unsupported timestamp input type: {type(ts).__name__}")


def _resolve_slice_bounds_ms(slice_name: str) -> tuple[int, int]:
    key = slice_name.strip().lower()
    if key in _SEALED_SLICE_NAMES:
        raise SealedSliceError(f"Slice '{slice_name}' is sealed and cannot be queried for targets.")
    if key not in _SLICE_BOUNDS_MS:
        raise ValueError(f"Unknown slice_name '{slice_name}'. Expected one of: pretrain, selection.")
    return _SLICE_BOUNDS_MS[key]


def is_valid_horizon_open_time(open_time_utc: TimestampLike, horizon_h: int, slice_name: str) -> bool:
    """Check strict RT-P0-05 25h open-time purge rule for target horizon ``horizon_h``.

    Predicate:
        slice_start_ms <= open_time_ms
        AND open_time_ms + (horizon_h + 1) * HOUR_MS + 5 * MINUTE_MS < gap_start_ms

    For h=24:
      - Pre-training accepts 2022-10-09 22:00Z (P_bar_{t+24} ends 2022-10-10 23:05Z < 2022-10-11 00:00Z)
        and rejects 2022-10-09 23:00Z+ (ends >= 2022-10-11 00:05Z).
      - Selection accepts 2023-12-16 22:00Z (P_bar_{t+24} ends 2023-12-17 23:05Z < 2023-12-18 00:00Z)
        and rejects 2023-12-16 23:00Z+ (ends >= 2023-12-18 00:05Z).
    """
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be > 0, got {horizon_h}.")
    slice_start_ms, gap_start_ms = _resolve_slice_bounds_ms(slice_name)
    ot_ms = to_utc_ms(open_time_utc)
    if ot_ms < slice_start_ms:
        return False
    pbar_end_ms = ot_ms + (int(horizon_h) + 1) * HOUR_MS + PBAR_DELAY_MS
    return pbar_end_ms < gap_start_ms


def mask_slice_targets(open_times_ms: Any, horizon_h: int, slice_name: str) -> np.ndarray:
    """Return boolean mask (True = valid target) enforcing RT-P0-05 for all ``open_times_ms``."""
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be > 0, got {horizon_h}.")
    slice_start_ms, gap_start_ms = _resolve_slice_bounds_ms(slice_name)
    arr = _to_utc_ms_array(open_times_ms)
    pbar_end_ms = arr + (int(horizon_h) + 1) * HOUR_MS + PBAR_DELAY_MS
    return (arr >= slice_start_ms) & (pbar_end_ms < gap_start_ms)
