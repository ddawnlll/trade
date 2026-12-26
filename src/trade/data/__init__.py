"""Data access, split enforcement, and read-only Binance public market-data client."""

from __future__ import annotations

from trade.data.splits import (
    DAY_MS,
    FINAL_END_MS,
    FINAL_START_MS,
    GAP1_END_MS,
    GAP1_START_MS,
    GAP2_END_MS,
    GAP2_START_MS,
    HOUR_MS,
    PRETRAIN_END_MS,
    PRETRAIN_LAST_H24_MS,
    PRETRAIN_START_MS,
    SEALED_CUTOFF_MS,
    SEL_END_MS,
    SEL_LAST_H24_MS,
    SEL_START_MS,
    SealedSliceError,
    assert_unsealed,
    to_utc_ms,
)

__all__ = [
    "DAY_MS",
    "HOUR_MS",
    "PRETRAIN_START_MS",
    "PRETRAIN_END_MS",
    "PRETRAIN_LAST_H24_MS",
    "GAP1_START_MS",
    "GAP1_END_MS",
    "SEL_START_MS",
    "SEL_END_MS",
    "SEL_LAST_H24_MS",
    "GAP2_START_MS",
    "GAP2_END_MS",
    "FINAL_START_MS",
    "FINAL_END_MS",
    "SEALED_CUTOFF_MS",
    "SealedSliceError",
    "assert_unsealed",
    "to_utc_ms",
]
