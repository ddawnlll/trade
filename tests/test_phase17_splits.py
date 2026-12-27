"""Phase 17 tests: versioned v1/v3 splits, double-locked v3 seal, and single-source-of-truth parity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from research.pipeline import splits as pipe_splits
from trade.data import splits as src_splits
from trade.data.splits import (
    SEALED_CUTOFF_MS,
    V3_EXAM_2024_START_MS,
    V3_SEALED_CUTOFF_MS,
    SealedSliceError,
    assert_unsealed,
    to_utc_ms,
)


def test_single_source_of_truth_constants() -> None:
    assert pipe_splits.SEALED_CUTOFF_MS == src_splits.SEALED_CUTOFF_MS == to_utc_ms("2023-12-18 00:00:00Z")
    assert pipe_splits.V3_SEALED_CUTOFF_MS == src_splits.V3_SEALED_CUTOFF_MS == to_utc_ms("2025-01-01 00:00:00Z")
    assert pipe_splits.V3_EXAM_2024_START_MS == src_splits.V3_EXAM_2024_START_MS == SEALED_CUTOFF_MS


def test_v1_default_still_blocks_2023_12_18() -> None:
    assert_unsealed(to_utc_ms("2023-12-17 23:00:00Z"))
    with pytest.raises(SealedSliceError):
        assert_unsealed(to_utc_ms("2023-12-18 00:00:00Z"))
    with pytest.raises(SealedSliceError):
        pipe_splits.assert_unsealed(to_utc_ms("2024-06-01 00:00:00Z"))


def test_v3_always_blocks_2025_01_01_and_after() -> None:
    for ts in ("2025-01-01 00:00:00Z", "2025-01-02 00:00:00Z", "2026-11-30 23:00:00Z"):
        with pytest.raises(SealedSliceError):
            assert_unsealed(to_utc_ms(ts), split_version="v3")
        with pytest.raises(SealedSliceError):
            pipe_splits.assert_unsealed(to_utc_ms(ts), split_version="v3")
    assert V3_SEALED_CUTOFF_MS == to_utc_ms("2025-01-01 00:00:00Z")


def test_v3_2024_unlock_requires_valid_prereg_sha256(tmp_path: Path) -> None:
    md = tmp_path / "prereg.md"
    sha = tmp_path / "prereg.sha256"
    # Missing files -> rejected
    with pytest.raises(SealedSliceError):
        assert_unsealed(V3_EXAM_2024_START_MS, split_version="v3", prereg_md=md, prereg_sha=sha)

    # Corrupted hash -> rejected
    md.write_text("locked content", encoding="utf-8")
    sha.write_text("0" * 64 + "  prereg.md\n", encoding="utf-8")
    with pytest.raises(SealedSliceError, match="SHA-256 mismatch"):
        assert_unsealed(V3_EXAM_2024_START_MS, split_version="v3", prereg_md=md, prereg_sha=sha)

    # Valid hash -> allows 2024, STILL blocks 2025-01-01!
    digest = hashlib.sha256(md.read_bytes()).hexdigest()
    sha.write_text(f"{digest}  prereg.md\n", encoding="utf-8")
    assert_unsealed(to_utc_ms("2024-12-31 23:00:00Z"), split_version="v3", prereg_md=md, prereg_sha=sha)
    with pytest.raises(SealedSliceError):
        assert_unsealed(to_utc_ms("2025-01-01 00:00:00Z"), split_version="v3", prereg_md=md, prereg_sha=sha)
