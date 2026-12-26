"""Parquet artifact helpers (atomic writes + append-only trials ledger).

CSV -> Parquet migration (2026-12-25): the research ledger and table artifacts are
Parquet files. This module provides the shared schema-preserving helpers used by the
Phase 2/3/4 runners and verifiers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

TRIALS_COLUMNS: tuple[str, ...] = (
    "trial_id",
    "phase",
    "date_utc",
    "author",
    "variant_name",
    "universe",
    "account_size_usdt",
    "slice",
    "metric_name",
    "metric_value",
    "ci_low",
    "ci_high",
    "status",
    "notes",
    "code_ref",
)

_TRIALS_STR_COLS: tuple[str, ...] = (
    "trial_id",
    "phase",
    "date_utc",
    "author",
    "variant_name",
    "universe",
    "slice",
    "metric_name",
    "status",
    "notes",
    "code_ref",
)
_TRIALS_FLOAT_COLS: tuple[str, ...] = ("metric_value", "ci_low", "ci_high")


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to Parquet at ``path`` atomically (temp file + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def normalise_trials_frame(
    df: pd.DataFrame,
    columns: Sequence[str] = TRIALS_COLUMNS,
) -> pd.DataFrame:
    """Coerce a trials frame to the canonical Parquet schema/dtypes."""
    out = df.reindex(columns=list(columns)).copy()
    for c in _TRIALS_STR_COLS:
        if c in out.columns:
            out[c] = out[c].astype(object).where(out[c].notna(), "").astype(str)
    for c in _TRIALS_FLOAT_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    if "account_size_usdt" in out.columns:
        out["account_size_usdt"] = pd.to_numeric(
            out["account_size_usdt"], errors="raise"
        ).astype("int64")
    return out


def read_trials(path: Path) -> pd.DataFrame:
    """Read the trials ledger Parquet (empty schema frame if absent)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return normalise_trials_frame(pd.DataFrame(columns=list(TRIALS_COLUMNS)))
    return normalise_trials_frame(pd.read_parquet(path))


def count_trials_rows(path: Path) -> int:
    """Return the number of data rows in the trials ledger Parquet."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 0
    return int(len(pd.read_parquet(path)))


def append_trials_rows(
    rows: Sequence[Sequence[Any]] | pd.DataFrame,
    path: Path,
    columns: Sequence[str] = TRIALS_COLUMNS,
) -> int:
    """Append rows to the Parquet trials ledger atomically; returns rows appended."""
    if isinstance(rows, pd.DataFrame):
        new = rows.copy()
    elif isinstance(rows, (list, tuple)) and len(rows) > 0 and isinstance(rows[0], dict):
        new = pd.DataFrame(list(rows))
    else:
        new = pd.DataFrame([list(r) for r in rows], columns=list(columns))
    new = normalise_trials_frame(new, columns)
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        existing = read_trials(path)
        out = pd.concat([existing, new], ignore_index=True)
    else:
        out = new
    write_parquet_atomic(normalise_trials_frame(out, columns), path)
    return int(len(new))
