"""Re-export canonical split boundaries and fail-closed seal guards from ``trade.data.splits``.

Single source of truth (Phase 17): all boundary definitions and double-lock guards live in
``src/trade/data/splits.py``. Legacy callers of ``assert_unsealed(ts, allow_metadata_only=...)``
remain fully compatible.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trade.data.splits import (  # noqa: E402,F401
    DAY_MS,
    FINAL_END,
    FINAL_END_MS,
    FINAL_START,
    FINAL_START_MS,
    GAP1_END,
    GAP1_END_MS,
    GAP1_START,
    GAP1_START_MS,
    GAP2_END,
    GAP2_END_MS,
    GAP2_START,
    GAP2_START_MS,
    HOUR_MS,
    MINUTE_MS,
    MS_TIMESTAMP_MIN,
    PBAR_DELAY_MINUTES,
    PBAR_DELAY_MS,
    PHASE17_PREREG_MD,
    PHASE17_PREREG_SHA,
    PRETRAIN_END,
    PRETRAIN_END_MS,
    PRETRAIN_LAST_H24,
    PRETRAIN_LAST_H24_MS,
    PRETRAIN_START,
    PRETRAIN_START_MS,
    SEALED_CUTOFF_MS,
    SEED_RT_LOADERS,
    SEL_END,
    SEL_END_MS,
    SEL_LAST_H24,
    SEL_LAST_H24_MS,
    SEL_START,
    SEL_START_MS,
    US_TIMESTAMP_THRESHOLD,
    V3_DEV_END_MS,
    V3_DEV_START_MS,
    V3_EXAM_2024_END_MS,
    V3_EXAM_2024_START_MS,
    V3_FINAL_END_MS,
    V3_FINAL_START_MS,
    V3_GAP_END_MS,
    V3_GAP_START_MS,
    V3_SEALED_CUTOFF_MS,
    V3_WARMUP_END_MS,
    V3_WARMUP_START_MS,
    LeakageDetectedError,
    SealedSliceError,
    TimestampLike,
    _to_utc_ms_array,
    is_valid_horizon_open_time,
    mask_slice_targets,
    to_utc_ms,
    verify_phase17_prereg_lock,
)
from trade.data.splits import assert_unsealed as _core_assert_unsealed  # noqa: E402


def assert_unsealed(ts: Any, allow_metadata_only: bool = False, *, split_version: str = "v1") -> None:
    """Backward-compatible wrapper delegating to ``trade.data.splits.assert_unsealed``."""
    if allow_metadata_only:
        return
    if hasattr(ts, "__len__") and not isinstance(ts, (str, bytes)) and len(ts) == 0:
        return
    _core_assert_unsealed(ts, context="research.pipeline.splits", split_version=split_version)
