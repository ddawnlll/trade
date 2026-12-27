"""Canonical UTC split boundaries and fail-closed seal guards (single source of truth).

Supports versioned splits:
- ``split_version="v1"`` (default, legacy):
    * Pre-training: 2021-01-01 00:00Z .. 2022-10-10 23:00Z (last valid h=24: 2022-10-09 22:00Z)
    * Purge Gap 1:  2022-10-11 00:00Z .. 2022-10-11 23:00Z
    * Selection:    2022-10-12 00:00Z .. 2023-12-17 23:00Z (last valid h=24: 2023-12-16 22:00Z)
    * Purge Gap 2:  2023-12-18 00:00Z .. 2023-12-18 23:00Z (SEALED)
    * Final:        2023-12-19 00:00Z .. 2026-11-30 23:00Z (SEALED)
- ``split_version="v3"`` (Phase 17, explicitly opt-in):
    * Warmup:       2020-01-01 00:00Z .. 2020-06-30 23:00Z
    * Development:  2020-07-01 00:00Z .. 2024-12-31 23:00Z
        - Double lock: 2023-12-18..2024-12-31 requires valid Phase 17 preregistration SHA-256 lock.
    * Purge Gap:    2025-01-01 00:00Z .. 2025-01-01 23:00Z (ALWAYS SEALED)
    * Final (v3):   2025-01-02 00:00Z .. 2026-11-30 23:00Z (ALWAYS SEALED)
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np
import pandas as pd

SEED_RT_LOADERS: int = 20260105
MINUTE_MS: int = 60_000
HOUR_MS: int = 3_600_000
DAY_MS: int = 86_400_000
PBAR_DELAY_MINUTES: int = 5
PBAR_DELAY_MS: int = PBAR_DELAY_MINUTES * MINUTE_MS
PURGE_GAP_H: int = 25
NS_TIMESTAMP_THRESHOLD: int = 10**17
US_TIMESTAMP_THRESHOLD: int = 10**14
MS_TIMESTAMP_MIN: int = 10**12

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE17_PREREG_MD: Path = _REPO_ROOT / "research" / "phase17" / "phase17_preregistration.md"
PHASE17_PREREG_SHA: Path = _REPO_ROOT / "research" / "phase17" / "phase17_preregistration.sha256"


class SealedSliceError(Exception):
    """Raised on any access to a sealed Purge Gap or Final slice."""


class LeakageDetectedError(Exception):
    """Raised when a causality, fill-proxy, or scaler leakage audit detects look-ahead."""


def _utc_ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, tz="UTC")


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    delta = dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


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


# ---- Legacy v1 canonical UTC boundaries (default) ----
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

SEALED_CUTOFF_MS: int = GAP2_START_MS  # v1 default: 2023-12-18 00:00:00 UTC

# ---- Phase 17 v3 canonical UTC boundaries (opt-in only) ----
V3_WARMUP_START_MS: int = _utc_ms(2020, 1, 1, 0, 0)
V3_WARMUP_END_MS: int = _utc_ms(2020, 6, 30, 23, 0)
V3_DEV_START_MS: int = _utc_ms(2020, 7, 1, 0, 0)
V3_DEV_END_MS: int = _utc_ms(2024, 12, 31, 23, 0)
V3_EXAM_2024_START_MS: int = _utc_ms(2023, 12, 18, 0, 0)
V3_EXAM_2024_END_MS: int = _utc_ms(2024, 12, 31, 23, 0)
V3_GAP_START_MS: int = _utc_ms(2025, 1, 1, 0, 0)
V3_GAP_END_MS: int = _utc_ms(2025, 1, 1, 23, 0)
V3_FINAL_START_MS: int = _utc_ms(2025, 1, 2, 0, 0)
V3_FINAL_END_MS: int = _utc_ms(2026, 11, 30, 23, 0)
V3_SEALED_CUTOFF_MS: int = V3_GAP_START_MS  # v3 hard seal: 2025-01-01 00:00:00 UTC

_SLICE_BOUNDS_V1_MS = {
    "pretrain": (PRETRAIN_START_MS, GAP1_START_MS),
    "pre_training": (PRETRAIN_START_MS, GAP1_START_MS),
    "pre-training": (PRETRAIN_START_MS, GAP1_START_MS),
    "selection": (SEL_START_MS, GAP2_START_MS),
    "sel": (SEL_START_MS, GAP2_START_MS),
}
_SLICE_BOUNDS_V3_MS = {
    "dev": (V3_DEV_START_MS, V3_GAP_START_MS),
    "development": (V3_DEV_START_MS, V3_GAP_START_MS),
    "pretrain": (V3_DEV_START_MS, V3_GAP_START_MS),
    "exam_2024": (V3_EXAM_2024_START_MS, V3_GAP_START_MS),
}
_SEALED_SLICE_NAMES = {"final", "test", "gap2", "purge_gap_2", "v3_gap", "v3_final"}

TimestampLike = Union[int, np.integer, float, pd.Timestamp, datetime, np.datetime64, str]


def verify_phase17_prereg_lock(
    prereg_md: Path = PHASE17_PREREG_MD,
    prereg_sha: Path = PHASE17_PREREG_SHA,
) -> str:
    """Verify Phase 17 preregistration SHA-256 lock file matches the markdown document."""
    if not prereg_md.exists() or not prereg_sha.exists():
        raise SealedSliceError(
            "Phase 17 v3 2024 unlock rejected: missing preregistration or SHA-256 lock file "
            f"({prereg_md}, {prereg_sha})."
        )
    expected = prereg_sha.read_text(encoding="utf-8").strip().split()[0].lower()
    if len(expected) != 64:
        raise SealedSliceError(f"Invalid SHA-256 lock content in {prereg_sha}.")
    actual = hashlib.sha256(prereg_md.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise SealedSliceError(
            f"Phase 17 preregistration SHA-256 mismatch: expected={expected}, actual={actual}."
        )
    return actual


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
    if isinstance(values, (pd.Series, pd.Index)):
        if len(values) == 0:
            return np.empty(0, dtype=np.int64)
        if pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError("Cannot convert boolean Series/Index to UTC ms.")
        if pd.isna(values).any():
            raise ValueError("Timestamp Series/Index contains null/NaT/NaN values.")
        if pd.api.types.is_integer_dtype(values.dtype):
            arr = values.to_numpy(dtype=np.int64)
            if np.any(arr < MS_TIMESTAMP_MIN):
                raise ValueError(f"Timestamp Series/Index contains value < {MS_TIMESTAMP_MIN}.")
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


def assert_unsealed(
    timestamps: Any,
    context: str = "unnamed",
    *,
    allow_metadata_only: bool = False,
    split_version: str = "v1",
    prereg_md: Path = PHASE17_PREREG_MD,
    prereg_sha: Path = PHASE17_PREREG_SHA,
) -> None:
    """Fail-closed seal guard.

    - ``split_version="v1"`` (default): blocks all timestamps >= ``2023-12-18 00:00:00 UTC``.
    - ``split_version="v3"``: double-locked:
        1. ALWAYS blocks all timestamps >= ``2025-01-01 00:00:00 UTC``.
        2. Blocks ``2023-12-18 00:00:00 UTC .. 2024-12-31 23:59:59 UTC`` unless the
           Phase 17 preregistration SHA-256 lock file passes verification.
    """
    if allow_metadata_only:
        return
    arr = _to_utc_ms_array(timestamps)
    if arr.size == 0:
        raise ValueError(f"Empty timestamp input passed to assert_unsealed ({context}).")
    mx = int(np.max(arr))
    sv = str(split_version).strip().lower()
    if sv == "v1":
        if mx >= SEALED_CUTOFF_MS:
            ts_iso = datetime.fromtimestamp(mx / 1_000, tz=timezone.utc).isoformat()
            raise SealedSliceError(
                f"Sealed slice access blocked in {context} (v1): max={mx} ({ts_iso}) "
                f">= SEALED_CUTOFF_MS={SEALED_CUTOFF_MS} (2023-12-18T00:00:00+00:00)."
            )
        return
    if sv == "v3":
        if mx >= V3_SEALED_CUTOFF_MS:
            ts_iso = datetime.fromtimestamp(mx / 1_000, tz=timezone.utc).isoformat()
            raise SealedSliceError(
                f"Sealed Final slice access blocked in {context} (v3): max={mx} ({ts_iso}) "
                f">= V3_SEALED_CUTOFF_MS={V3_SEALED_CUTOFF_MS} (2025-01-01T00:00:00+00:00)."
            )
        if mx >= V3_EXAM_2024_START_MS:
            # Second lock: require verified Phase 17 preregistration SHA-256 before reading 2023-12-18..2024-12-31
            verify_phase17_prereg_lock(prereg_md=prereg_md, prereg_sha=prereg_sha)
        return
    raise ValueError(f"Unsupported split_version: {split_version!r}. Expected 'v1' or 'v3'.")


def _resolve_slice_bounds_ms(slice_name: str, split_version: str = "v1") -> tuple[int, int]:
    key = slice_name.strip().lower()
    if key in _SEALED_SLICE_NAMES:
        raise SealedSliceError(f"Slice '{slice_name}' is sealed and cannot be queried for targets.")
    sv = str(split_version).strip().lower()
    bounds = _SLICE_BOUNDS_V1_MS if sv == "v1" else (_SLICE_BOUNDS_V3_MS if sv == "v3" else None)
    if bounds is None:
        raise ValueError(f"Unsupported split_version: {split_version!r}.")
    if key not in bounds:
        raise ValueError(f"Unknown slice_name '{slice_name}' for split_version={sv!r}.")
    return bounds[key]


def is_valid_horizon_open_time(
    open_time_utc: TimestampLike,
    horizon_h: int,
    slice_name: str,
    *,
    split_version: str = "v1",
) -> bool:
    """Check strict 25h open-time purge rule for target horizon ``horizon_h``."""
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be > 0, got {horizon_h}.")
    slice_start_ms, gap_start_ms = _resolve_slice_bounds_ms(slice_name, split_version=split_version)
    ot_ms = to_utc_ms(open_time_utc)
    if ot_ms < slice_start_ms:
        return False
    pbar_end_ms = ot_ms + (int(horizon_h) + 1) * HOUR_MS + PBAR_DELAY_MS
    return pbar_end_ms < gap_start_ms


def mask_slice_targets(
    open_times_ms: Any,
    horizon_h: int,
    slice_name: str,
    *,
    split_version: str = "v1",
) -> np.ndarray:
    """Return boolean mask (True = valid target) enforcing 25h open-time purge rule."""
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be > 0, got {horizon_h}.")
    slice_start_ms, gap_start_ms = _resolve_slice_bounds_ms(slice_name, split_version=split_version)
    arr = _to_utc_ms_array(open_times_ms)
    pbar_end_ms = arr + (int(horizon_h) + 1) * HOUR_MS + PBAR_DELAY_MS
    return (arr >= slice_start_ms) & (pbar_end_ms < gap_start_ms)
