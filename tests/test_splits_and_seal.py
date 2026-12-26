"""Tests for fail-closed UTC split boundaries and Final-slice seal guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.data.splits import (
    PRETRAIN_END_MS,
    SEALED_CUTOFF_MS,
    SEL_END_MS,
    SealedSliceError,
    assert_unsealed,
    to_utc_ms,
)


def test_unsealed_timestamps_pass() -> None:
    assert_unsealed(PRETRAIN_END_MS, "test_pre")
    assert_unsealed(SEL_END_MS, "test_sel")
    assert_unsealed([PRETRAIN_END_MS, SEL_END_MS, SEALED_CUTOFF_MS - 1], "test_list")


def test_sealed_timestamps_blocked() -> None:
    with pytest.raises(SealedSliceError):
        assert_unsealed(SEALED_CUTOFF_MS, "exact_cutoff")
    with pytest.raises(SealedSliceError):
        assert_unsealed("2024-01-01T00:00:00Z", "final_iso")
    with pytest.raises(SealedSliceError):
        assert_unsealed(np.array([SEL_END_MS, SEALED_CUTOFF_MS + 3_600_000], dtype=np.int64), "arr")


@pytest.mark.parametrize("bad", [None, pd.NaT, True, False, float("nan"), float("inf"), 1_700_000_000, ""])
def test_invalid_timestamps_fail_closed(bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        to_utc_ms(bad)  # type: ignore[arg-type]


def test_empty_array_rejected() -> None:
    with pytest.raises(ValueError):
        assert_unsealed([], "empty")
