"""Artifact-parity regression tests for the CSV -> Parquet research artifact migration.

The 8 CSV originals were deleted only after exact `pd.read_csv(...).equals(pd.read_parquet(...))`
parity was verified (see docs/EVIDENCE.md "CSV -> Parquet Migration"). These tests pin the
migrated Parquet artifacts (schema, row counts, sha256 digests) so any accidental change is
caught, and verify the trials ledger append round-trip + `run_feasibility.py` regeneration parity.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pipeline.artifacts import (
    TRIALS_COLUMNS,
    append_trials_rows,
    count_trials_rows,
    read_trials,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE0_DIR = REPO_ROOT / "research" / "phase0"
PHASE2_DIR = REPO_ROOT / "research" / "phase2"
TRIALS_PATH = REPO_ROOT / "research" / "trials.parquet"

# (relative path, rows, cols, sha256 at migration parity check)
UNCHANGED_ARTIFACTS = [
    ("research/phase0/symbol_feasibility.parquet", 517, 130, "EE5F54EABD92304D2E09AD2192C6B29527C82C3B28186F7B9691886F35A1D3F1"),
    ("research/phase0/account_comparison.parquet", 132, 41, "F37B7C8241A932A51F77A4AD734A3CE8CED8B6F59FEB37108643B0984CC19A10"),
    ("research/phase0/monthly_census.parquet", 71, 16, "C94D0050EF7367547FF074BFF1C16059590EAFD10A5DCEA3167490CDB4EDB9CF"),
    ("research/phase0/delisted_frozen_audit.parquet", 20, 28, "2D356C3A3372AAE5910C14637603737120B2E848B17A866468DF87932DA9642C"),
    ("research/phase0/funding_interval_audit.parquet", 282, 28, "C9E7F1B237D4B53834EC27B7B71B2B17296CBDA3F7F3E4A08F2005CD1C1B62C4"),
    ("research/phase0/oi_coverage.parquet", 30, 21, "C47DCC0C026B6F269AD4CF1A743BD4B8CC483B9485BF7A788142E740240175EA"),
    ("research/phase2/one_minute_coverage_audit.parquet", 1080, 6, "7A36CF8AA7CB0C0E0967919111ED653151872437CE279DB915255C92331568FD"),
]

TRIALS_DTYPES = {
    "trial_id": "str",
    "phase": "str",
    "date_utc": "str",
    "author": "str",
    "variant_name": "str",
    "universe": "str",
    "account_size_usdt": "int64",
    "slice": "str",
    "metric_name": "str",
    "metric_value": "float64",
    "ci_low": "float64",
    "ci_high": "float64",
    "status": "str",
    "notes": "str",
    "code_ref": "str",
}

CORE_PHASE_COUNTS = {
    "phase2_round1": 567,
    "phase2_round1_sanitized": 567,
    "phase2_round2": 648,
    "phase2_round3": 324,
    "phase3_stage1": 405,
    "phase4_portfolio": 486,
}


class TestParquetArtifacts:
    def test_no_csv_files_remain_under_research(self) -> None:
        csvs = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "research").rglob("*.csv"))
        assert csvs == []

    @pytest.mark.parametrize("rel,rows,cols,sha", UNCHANGED_ARTIFACTS)
    def test_parquet_artifact_shape_and_digest(self, rel: str, rows: int, cols: int, sha: str) -> None:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing migrated artifact {rel}"
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == sha
        df = pd.read_parquet(path)
        assert df.shape == (rows, cols)
        assert pd.read_parquet(path).equals(df)

    def test_trials_ledger_schema_counts_and_dtypes(self) -> None:
        assert TRIALS_PATH.is_file()
        df = pd.read_parquet(TRIALS_PATH)
        assert list(df.columns) == list(TRIALS_COLUMNS)
        assert {c: str(t) for c, t in df.dtypes.items()} == TRIALS_DTYPES
        assert len(df) >= 2997
        assert int(df["trial_id"].nunique()) == len(df)
        assert int(df.duplicated(subset=list(TRIALS_COLUMNS[:9])).sum() if False else df.duplicated(
            subset=["phase", "slice", "variant_name", "universe", "account_size_usdt", "metric_name"]
        ).sum()) == 0
        counts = df["phase"].value_counts().to_dict()
        for phase, n in CORE_PHASE_COUNTS.items():
            assert counts.get(phase) == n, f"{phase}: {counts.get(phase)} != {n}"
        assert len(df) == sum(counts.values())
        # migrated ledger order preserved at the start (Phase 2 Round 1 first row)
        assert str(df["trial_id"].iloc[0]) == "P2R1-0001"

    def test_read_trials_matches_parquet_without_modification(self) -> None:
        df = read_trials(TRIALS_PATH)
        raw = pd.read_parquet(TRIALS_PATH)
        pd.testing.assert_frame_equal(df, raw)
        assert count_trials_rows(TRIALS_PATH) == len(raw)

    def test_trials_append_helper_roundtrip(self, tmp_path: Path) -> None:
        tmp_trials = tmp_path / "trials.parquet"
        shutil.copy2(TRIALS_PATH, tmp_trials)
        before = pd.read_parquet(tmp_trials)
        row = [[
            "TEST-9999",
            "test_phase",
            "2026-12-25",
            "tester",
            "X|taker_1x",
            "top30_pit",
            10000,
            "selection",
            "net_sharpe",
            0.5,
            "",
            "",
            "EVALUATED",
            "note",
            "test_parquet_artifacts.py",
        ]]
        n = append_trials_rows(row, tmp_trials)
        assert n == 1
        after = pd.read_parquet(tmp_trials)
        assert len(after) == len(before) + 1
        assert {c: str(t) for c, t in after.dtypes.items()} == TRIALS_DTYPES
        pd.testing.assert_frame_equal(after.iloc[:-1].reset_index(drop=True), before.reset_index(drop=True))
        last = after.iloc[-1]
        assert last["trial_id"] == "TEST-9999"
        assert float(last["metric_value"]) == 0.5
        assert bool(pd.isna(last["ci_low"])) and bool(pd.isna(last["ci_high"]))

    def test_run_feasibility_rerun_parquet_value_parity(self, tmp_path: Path) -> None:
        """Re-running run_feasibility.py from raw JSONs reproduces committed Parquet values."""
        for fn in [
            "run_feasibility.py",
            "exchange_info.json",
            "ticker_prices.json",
            "book_tickers.json",
            "ticker_24hr.json",
        ]:
            shutil.copy2(PHASE0_DIR / fn, tmp_path / fn)
        proc = subprocess.run(
            [sys.executable, str(tmp_path / "run_feasibility.py")],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr[-500:]
        for stem in ("symbol_feasibility", "account_comparison"):
            committed = pd.read_parquet(PHASE0_DIR / f"{stem}.parquet")
            regen = pd.read_parquet(tmp_path / f"{stem}.parquet")
            pd.testing.assert_frame_equal(committed, regen, check_dtype=False, rtol=1e-9, atol=1e-9)
