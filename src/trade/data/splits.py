"""Canonical UTC split boundaries and fail-closed Final-slice seal guard.

Boundaries (25h open-time purge gap between slices):
- Pre-training: 2021-01-01 00:00Z .. 2022-10-10 23:00Z (last valid h=24: 2022-10-09 22:00Z)
- Purge Gap 1:  2022-10-11 00:00Z .. 2022-10-11 23:00Z
- Selection:    2022-10-12 00:00Z .. 2023-12-17 23:00Z (last valid h=24: 2023-12-16 22:00Z)
- Purge Gap 2:  2023-12-18 00:00Z .. 2023-12-18 23:00Z (SEALED)
- Final (50%):  2023-12-19 00:00Z .. 2026-11-30 23:00Z (SEALED)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Union

import numpy as np
import pandas as pd

MINUTE_MS: int = 60_000
HOUR_MS: int = 3_600_000
DAY_MS: int = 86_400_000
PURGE_GAP_H: int = 25
NS_TIMESTAMP_THRESHOLD: int = 10**17
US_TIMESTAMP_THRESHOLD: int = 10**14
MS_TIMESTAMP_MIN: int = 10**12


def _normalize_int_ts_to_ms(val: int) -> int:
    if val < MS_TIMESTAMP_MIN:
        raise ValueError(
            f"Ambiguous or invalid integer timestamp {val} (< {MS_TIMESTAMP_MIN}); "
            "expected UTC epoch ms (>= 1e12), us (>= 1e14), or ns (>= 1e17)."
        )
    if val >= NS_TIMESTAMP_THRESHOLD:
        return val // 1_000_000
    if val >= US_TIMESTAMP_THRESHOLD:
        return val // 1_000
    return val

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


class SealedSliceError(Exception):
    """Raised on any access to Purge Gap 2 or the sealed Final slice (>= 2023-12-18Z)."""


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    delta = dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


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

SEALED_CUTOFF_MS: int = GAP2_START_MS

TimestampLike = Union[int, np.integer, float, pd.Timestamp, datetime, np.datetime64, str]


def to_utc_ms(ts: TimestampLike) -> int:
    """Convert scalar timestamp to UTC epoch ms; fail closed on invalid/ambiguous inputs."""
    if ts is None or ts is pd.NaT:
        raise ValueError("Cannot convert None or NaT timestamp to UTC ms.")
    if isinstance(ts, (bool, np.bool_)):
        raise ValueError("Cannot convert boolean timestamp to UTC ms.")
    if isinstance(ts, (int, np.integer)):
        return _normalize_int_ts_to_ms(int(ts))
    if isinstance(ts, (float, np.floating)):
        fval = float(ts)
        if not np.isfinite(fval):
            raise ValueError(f"Cannot convert non-finite timestamp {fval!r} to UTC ms.")
        return _normalize_int_ts_to_ms(int(fval))
    if isinstance(ts, pd.Timestamp):
        if pd.isna(ts):
            raise ValueError("Cannot convert NaT pd.Timestamp to UTC ms.")
        dt = (
            ts.to_pydatetime().replace(tzinfo=timezone.utc)
            if ts.tzinfo is None
            else ts.tz_convert("UTC").to_pydatetime()
        )
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000
    if isinstance(ts, datetime):
        dt = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000
    if isinstance(ts, np.datetime64):
        if np.isnat(ts):
            raise ValueError("Cannot convert np.datetime64('NaT') to UTC ms.")
        return to_utc_ms(pd.Timestamp(ts))
    if isinstance(ts, str):
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            raise ValueError(f"Cannot convert string timestamp {ts!r} to UTC ms.")
        return to_utc_ms(parsed)
    raise TypeError(f"Unsupported timestamp type: {type(ts).__name__}")


def _to_utc_ms_array(values: Any) -> np.ndarray:
    """Convert iterable/array/Series of timestamps into int64 UTC ms, failing closed."""
    if isinstance(values, pd.Series):
        if len(values) == 0:
            return np.empty(0, dtype=np.int64)
        if pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError("Cannot convert boolean Series to UTC ms.")
        if values.isna().any():
            raise ValueError("Timestamp Series contains null/NaT/NaN values.")
        if pd.api.types.is_integer_dtype(values.dtype):
            arr = values.to_numpy(dtype=np.int64)
            if np.any(arr < MS_TIMESTAMP_MIN):
                raise ValueError(f"Timestamp Series contains value < {MS_TIMESTAMP_MIN}.")
            return np.where(
                arr >= NS_TIMESTAMP_THRESHOLD,
                arr // 1_000_000,
                np.where(arr >= US_TIMESTAMP_THRESHOLD, arr // 1_000, arr),
            )
        return np.array([to_utc_ms(v) for v in values.tolist()], dtype=np.int64)
    if isinstance(values, np.ndarray):
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        if values.dtype == np.bool_:
            raise ValueError("Cannot convert boolean array to UTC ms.")
        if np.issubdtype(values.dtype, np.integer):
            arr = values.astype(np.int64, copy=False)
            if np.any(arr < MS_TIMESTAMP_MIN):
                raise ValueError(f"Timestamp array contains value < {MS_TIMESTAMP_MIN}.")
            return np.where(
                arr >= NS_TIMESTAMP_THRESHOLD,
                arr // 1_000_000,
                np.where(arr >= US_TIMESTAMP_THRESHOLD, arr // 1_000, arr),
            )
        return np.array([to_utc_ms(v) for v in values.ravel()], dtype=np.int64)
    if isinstance(values, Iterable) and not isinstance(values, (str, bytes)):
        return np.array([to_utc_ms(v) for v in values], dtype=np.int64)
    return np.array([to_utc_ms(values)], dtype=np.int64)


def assert_unsealed(timestamps: Any, context: str = "unnamed") -> None:
    """Fail-closed guard blocking any timestamp >= ``SEALED_CUTOFF_MS``."""
    arr = _to_utc_ms_array(timestamps)
    if arr.size == 0:
        raise ValueError(f"Empty timestamp input passed to assert_unsealed ({context}).")
    mx = int(np.max(arr))
    if mx >= SEALED_CUTOFF_MS:
        ts_iso = datetime.fromtimestamp(mx / 1_000, tz=timezone.utc).isoformat()
        raise SealedSliceError(
            f"Sealed slice access blocked in {context}: max={mx} ({ts_iso}) "
            f">= SEALED_CUTOFF_MS={SEALED_CUTOFF_MS} (2023-12-18T00:00:00+00:00)."
        )
