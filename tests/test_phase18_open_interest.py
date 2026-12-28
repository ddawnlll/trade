"""Tests for Phase-18 issue #5: Binance Vision ``daily/metrics`` 5-minute OI + long/short.

Offline by default: every network call is injected as ``fetch``.  The committed
archive coverage tables under ``research/phase18/`` are always tested.  A few
tests read the local pilot store (``/home/quant/data/phase18_metrics``) and skip
with a visible reason when it is absent.

Covered rules:
  * seal: 2025-01-01+ is never listed, requested, read or returned;
  * publication lag: at least one full 5-minute step, value never visible at its
    own timestamp;
  * missing is never zero: missing slot -> NaN + missing=True; empty CSV field
    -> NaN with present=True; explicit archive zeros stay 0.0;
  * archive coverage by coin and month, incl. pre-2021-12 marked 'missing'.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trade.data import open_interest as oi
from trade.data.open_interest import (
    EXPECTED_SLOTS_PER_DAY,
    METRICS_STEP_MS,
    PUBLICATION_LAG_MS,
    SEALED_CUTOFF_MS,
    STORED_COLUMNS,
    TESTABLE_YEARS,
    VALUE_COLUMNS,
    MetricsSchemaError,
    SealedDateError,
)

REPO = Path(__file__).resolve().parents[1]
PHASE18 = REPO / "research" / "phase18"
COVERAGE_GZ = PHASE18 / "oi_coverage.csv.gz"
COVERAGE_PREVIEW_CSV = PHASE18 / "oi_coverage_preview.csv"
BY_MONTH_CSV = PHASE18 / "oi_coverage_by_month.csv"
BY_SYMBOL_CSV = PHASE18 / "oi_coverage_by_symbol.csv"
MEASURED_CSV = PHASE18 / "oi_measured.csv"
MEASURED_SUMMARY = PHASE18 / "oi_measured_summary.json"
STORE = Path("/home/quant/data/phase18_metrics")

HEADER = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,"
    "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
    "count_long_short_ratio,sum_taker_long_short_vol_ratio"
)


def _slot_text(i: int) -> str:
    return f"{i // 12:02d}:{(i % 12) * 5:02d}:00"


def _day_csv(
    date: str,
    sym: str = "BTCUSDT",
    *,
    n: int = EXPECTED_SLOTS_PER_DAY,
    start_slot: int = 0,
    blank: dict[int, tuple[str, ...]] | None = None,
    zero: dict[int, tuple[str, ...]] | None = None,
    shuffle: bool = False,
) -> bytes:
    """Synthetic daily metrics CSV; rows are shuffled like the real archive."""
    blank = blank or {}
    zero = zero or {}
    rows: list[str] = []
    for k in range(n):
        i = start_slot + k
        vals = {
            "sum_open_interest": f"{1000.0 + i:.8f}",
            "sum_open_interest_value": f"{1_000_000.0 + i:.8f}",
            "count_toptrader_long_short_ratio": f"{1.0 + i / 1000.0:.8f}",
            "sum_toptrader_long_short_ratio": f"{1.1 + i / 1000.0:.8f}",
            "count_long_short_ratio": f"{1.2 + i / 1000.0:.8f}",
            "sum_taker_long_short_vol_ratio": f"{1.3 + i / 1000.0:.8f}",
        }
        for c in blank.get(i, ()):
            vals[c] = '""'
        for c in zero.get(i, ()):
            vals[c] = "0E-8"
        rows.append(
            f"{date} {_slot_text(i)},{sym},"
            + ",".join(vals[c] for c in VALUE_COLUMNS)
        )
    if shuffle:
        rows = rows[::-1]
    return (HEADER + "\n" + "\n".join(rows) + "\n").encode()


def _zip_of(csv_bytes: bytes, name: str = "X-metrics-2024-01-01.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, csv_bytes)
    return buf.getvalue()


def _checksum(body: bytes, name: str = "x.zip") -> bytes:
    return f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode()


class FakeArchive:
    """Injected fetch: serves ``url -> zip`` bodies and matching CHECKSUMs."""

    def __init__(self, files: dict[str, bytes], *, bad_checksum: set[str] | None = None) -> None:
        self.files = dict(files)
        self.bad_checksum = set(bad_checksum or ())
        self.calls: list[str] = []

    def __call__(self, url: str) -> tuple[bytes | None, int]:
        self.calls.append(url)
        if url.endswith(".CHECKSUM"):
            base = url[: -len(".CHECKSUM")]
            if base not in self.files:
                return None, 404
            body = self.files[base]
            text = b"0" * 64 + b"  x.zip\n" if base in self.bad_checksum else _checksum(body)
            return text, 200
        if url in self.files:
            return self.files[url], 200
        return None, 404


def _day_files(sym: str, dates: list[str], **kw: Any) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for d in dates:
        out[oi.archive_url(sym, d)] = _zip_of(_day_csv(d, sym, **kw), f"{sym}-metrics-{d}.csv")
    return out


# =========================================================================
# 1. seal / allowed window
# =========================================================================


def test_date_window_and_sealed_refusal() -> None:
    assert oi.assert_date_allowed("2024-12-31") == "2024-12-31"
    assert oi.assert_date_allowed("2020-01-01") == "2020-01-01"
    assert oi.assert_ym_allowed("2024-12") == "2024-12"
    assert SEALED_CUTOFF_MS == 1735689600000  # 2025-01-01T00:00:00Z

    for bad in ("2025-01-01", "2025-01-02", "2025-12-31", "2026-06-01"):
        with pytest.raises(SealedDateError):
            oi.archive_url("BTCUSDT", bad)
        with pytest.raises(SealedDateError):
            oi.assert_date_allowed(bad)
    with pytest.raises(SealedDateError):
        oi.assert_ym_allowed("2025-01")
    with pytest.raises(SealedDateError):
        oi.month_dates("2025-01")
    with pytest.raises(SealedDateError):
        oi.month_bounds_ms("2025-01")
    with pytest.raises(SealedDateError):
        oi.scan_prefix("BTCUSDT", 2025)
    with pytest.raises(SealedDateError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2025")
    with pytest.raises(SealedDateError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2025-01")
    # a prefix that would span all years (and hence 2025+) is refused outright
    with pytest.raises(ValueError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/")
    with pytest.raises(ValueError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/BTCUSDT")
    with pytest.raises(ValueError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/BTCUSDT/ETHUSDT-metrics-2024")
    with pytest.raises(ValueError):
        oi.list_vision_prefix("data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2019")

    with pytest.raises(ValueError):
        oi.assert_date_allowed("2019-12-31")
    with pytest.raises(ValueError):
        oi.assert_date_allowed("2024-02-30")
    with pytest.raises(ValueError):
        oi.assert_date_allowed("2024-13-01")
    with pytest.raises(ValueError):
        oi.assert_ym_allowed("2024-13")
    with pytest.raises(ValueError):
        oi.scan_prefix("BTCUSDT", 2019)
    with pytest.raises(ValueError):
        oi.list_vision_prefix("data/futures/um/monthly/klines/BTCUSDT/1m")
    with pytest.raises(ValueError):
        oi.archive_url("BTCUSDT", "2024/01/01")
    with pytest.raises(ValueError):
        oi.archive_url("btcusdt", "2024-01-01")


def test_month_helpers() -> None:
    assert len(oi.month_dates("2024-02")) == 29  # leap year
    assert len(oi.month_dates("2023-02")) == 28
    assert oi.month_dates("2024-02")[0] == "2024-02-01" and oi.month_dates("2024-02")[-1] == "2024-02-29"
    lo, hi = oi.month_bounds_ms("2024-12")
    assert lo == int(pd.Timestamp("2024-12-01", tz="UTC").value // 1_000_000)
    assert hi == SEALED_CUTOFF_MS
    dlo, dhi = oi.date_bounds_ms("2024-12-31")
    assert dhi == SEALED_CUTOFF_MS and dhi - dlo == 86_400_000


def test_download_month_refuses_sealed_before_any_request(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str) -> tuple[bytes | None, int]:
        calls.append(url)
        return None, 404

    with pytest.raises(SealedDateError):
        oi.download_month("BTCUSDT", "2025-01", tmp_path, fetch=fetch)
    with pytest.raises(SealedDateError):
        oi.download_month("BTCUSDT", "2026-02", tmp_path, fetch=fetch)
    with pytest.raises(SealedDateError):
        oi.month_parquet_path(tmp_path, "BTCUSDT", "2025-01")
    assert calls == []  # no URL was ever built or fetched
    assert list(tmp_path.rglob("*")) == []


def test_read_month_fails_closed_on_sealed_rows(tmp_path: Path) -> None:
    good = tmp_path / "BTCUSDT" / "BTCUSDT-metrics-2024-12.parquet"
    good.parent.mkdir(parents=True)
    pd.DataFrame(
        {"create_time_ms": [SEALED_CUTOFF_MS], **{c: [1.0] for c in VALUE_COLUMNS}}
    ).to_parquet(good, index=False)
    with pytest.raises(AssertionError):
        oi.read_month(tmp_path, "BTCUSDT", "2024-12")
    with pytest.raises(SealedDateError):
        oi.read_month(tmp_path, "BTCUSDT", "2025-01")


def test_align_grid_end_at_or_after_seal_refused() -> None:
    df = pd.DataFrame(
        {"create_time_ms": [SEALED_CUTOFF_MS - METRICS_STEP_MS], **{c: [1.0] for c in VALUE_COLUMNS}}
    )
    with pytest.raises(SealedDateError):
        oi.align_to_grid(df, SEALED_CUTOFF_MS - METRICS_STEP_MS, SEALED_CUTOFF_MS + METRICS_STEP_MS)


# =========================================================================
# 2. parsing (shuffled rows, empty fields, zeros, seal)
# =========================================================================


def test_parse_sorts_shuffled_rows_and_types() -> None:
    raw = _day_csv("2024-01-01", n=3, shuffle=True)
    df = oi.parse_metrics_csv(raw, symbol="BTCUSDT")
    assert list(df.columns) == list(STORED_COLUMNS)
    assert df["create_time_ms"].tolist() == [
        int(pd.Timestamp("2024-01-01 00:00:00", tz="UTC").value // 1_000_000),
        int(pd.Timestamp("2024-01-01 00:05:00", tz="UTC").value // 1_000_000),
        int(pd.Timestamp("2024-01-01 00:10:00", tz="UTC").value // 1_000_000),
    ]
    assert df["create_time_ms"].dtype == np.int64
    for c in VALUE_COLUMNS:
        assert df[c].dtype == np.float64
    assert df["sum_open_interest"].tolist() == [1000.0, 1001.0, 1002.0]
    assert df["sum_open_interest_value"].tolist() == [1_000_000.0, 1_000_001.0, 1_000_002.0]


def test_parse_empty_fields_are_nan_and_archive_zeros_stay_zero() -> None:
    raw = _day_csv(
        "2024-01-01",
        n=4,
        blank={1: ("count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio")},
        zero={2: ("sum_taker_long_short_vol_ratio",)},
    )
    df = oi.parse_metrics_csv(raw, symbol="BTCUSDT")
    assert np.isnan(df.loc[1, "count_toptrader_long_short_ratio"])
    assert np.isnan(df.loc[1, "sum_toptrader_long_short_ratio"])
    assert df.loc[1, "sum_taker_long_short_vol_ratio"] == pytest.approx(1.301)
    # explicit 0E-8 in the archive is real data, not missing
    assert df.loc[2, "sum_taker_long_short_vol_ratio"] == 0.0
    assert not np.isnan(df.loc[2, "sum_taker_long_short_vol_ratio"])
    # missing is never turned into zero
    assert int(df.isna().sum().sum()) == 2
    assert int((df[list(VALUE_COLUMNS)].to_numpy() == 0.0).sum()) == 1


def test_parse_drops_rows_at_or_after_sealed_cutoff() -> None:
    raw = (
        HEADER
        + "\n"
        + "2024-12-31 23:55:00,BTCUSDT,1,2,3,4,5,6\n"
        + "2025-01-01 00:00:00,BTCUSDT,7,8,9,10,11,12\n"
        + "2025-01-01 00:05:00,BTCUSDT,7,8,9,10,11,12\n"
    ).encode()
    df = oi.parse_metrics_csv(raw, symbol="BTCUSDT")
    assert len(df) == 1
    assert int(df["create_time_ms"].max()) < SEALED_CUTOFF_MS


def test_parse_exact_duplicate_rows_are_dropped_and_counted() -> None:
    """Early archive files list every 5-minute slot twice (identical rows)."""
    rows: list[str] = []
    for k in range(2):
        i = k
        row = f"2024-01-01 {_slot_text(i)},BTCUSDT,{1000.0 + i:.8f},{1_000_000.0 + i:.8f},1.0,1.1,1.2,1.3"
        rows.extend([row, row])  # identical duplicate of every row
    raw = (HEADER + "\n" + "\n".join(rows) + "\n").encode()
    stats: dict[str, int] = {}
    df = oi.parse_metrics_csv(raw, symbol="BTCUSDT", stats=stats)
    assert len(df) == 2
    assert stats["n_rows_raw"] == 4
    assert stats["n_duplicate_rows_removed"] == 2
    assert stats["n_sealed_rows_dropped"] == 0
    assert df["create_time_ms"].is_unique


def test_parse_rejects_conflicting_duplicates_symbol_mismatch_and_bad_schema() -> None:
    conflict = (
        HEADER
        + "\n"
        + "2024-12-31 00:00:00,BTCUSDT,1,2,3,4,5,6\n"
        + "2024-12-31 00:00:00,BTCUSDT,1,2,3,4,5,7\n"  # same time, different value
    ).encode()
    with pytest.raises(MetricsSchemaError, match="conflicting"):
        oi.parse_metrics_csv(conflict, symbol="BTCUSDT")
    with pytest.raises(MetricsSchemaError):
        oi.parse_metrics_csv(_day_csv("2024-01-01", n=1, sym="ETHUSDT"), symbol="BTCUSDT")
    with pytest.raises(MetricsSchemaError):
        oi.parse_metrics_csv(b"a,b,c\n1,2,3\n")
    with pytest.raises(MetricsSchemaError):
        oi.parse_metrics_csv(b"not,a,csv")


def test_parse_zip_and_checksum() -> None:
    body = _zip_of(_day_csv("2024-01-01", n=2), "BTCUSDT-metrics-2024-01-01.csv")
    df = oi.parse_metrics_zip(body, symbol="BTCUSDT", date="2024-01-01")
    assert len(df) == 2
    assert oi.verify_checksum(body, _checksum(body))
    assert not oi.verify_checksum(body + b"x", _checksum(body))
    assert not oi.verify_checksum(body, b"deadbeef  x.zip\n")
    with pytest.raises(MetricsSchemaError):
        oi.parse_metrics_zip(body, symbol="BTCUSDT", date="2024-01-02")  # rows outside the day
    with pytest.raises(SealedDateError):
        oi.parse_metrics_zip(body, symbol="BTCUSDT", date="2025-01-01")


# =========================================================================
# 3. publication lag: at least one 5-minute step
# =========================================================================


def _frame(ms: list[int]) -> pd.DataFrame:
    n = len(ms)
    return pd.DataFrame(
        {
            "create_time_ms": np.array(ms, dtype=np.int64),
            **{c: np.full(n, 10.0 + i, dtype=np.float64) for i, c in enumerate(VALUE_COLUMNS)},
        }
    )


def test_publication_lag_is_at_least_one_five_minute_step() -> None:
    assert METRICS_STEP_MS == 300_000
    assert PUBLICATION_LAG_MS == 300_000
    assert oi.PUBLICATION_LAG_STEPS >= 1
    assert PUBLICATION_LAG_MS >= METRICS_STEP_MS
    df = _frame([0])
    with pytest.raises(ValueError, match="at least one step"):
        oi.align_to_grid(df, 0, 2 * METRICS_STEP_MS, lag_ms=METRICS_STEP_MS - 1)
    with pytest.raises(ValueError, match="at least one step"):
        oi.align_to_grid(df, 0, 2 * METRICS_STEP_MS, lag_ms=0)
    with pytest.raises(ValueError):
        oi.align_to_grid(df, 0, 2 * METRICS_STEP_MS, lag_ms=True)  # type: ignore[arg-type]


def test_value_is_not_visible_at_its_own_timestamp() -> None:
    d0 = oi.date_bounds_ms("2024-12-31")[0]
    df = _frame([d0])  # snapshot stamped 2024-12-31 00:00:00
    g = oi.align_to_grid(df, d0, d0 + 3 * METRICS_STEP_MS)
    assert g["ts_ms"].tolist() == [d0, d0 + METRICS_STEP_MS, d0 + 2 * METRICS_STEP_MS]
    # at its own timestamp the value is NOT available
    assert bool(g.loc[0, "present"]) is False and bool(g.loc[0, "missing"]) is True
    assert g.loc[0, "obs_time_ms"] == -1
    assert float(g.loc[0, "sum_open_interest"]) != float(g.loc[0, "sum_open_interest"])  # NaN
    # one 5-minute step later it is
    assert bool(g.loc[1, "present"]) is True and bool(g.loc[1, "missing"]) is False
    assert int(g.loc[1, "obs_time_ms"]) == d0
    assert float(g.loc[1, "sum_open_interest"]) == 10.0
    assert int(g.loc[1, "n_values"]) == len(VALUE_COLUMNS)
    # and it stays visible exactly at the delayed slot (no re-timing)
    assert bool(g.loc[2, "missing"]) is True

    # a larger lag shifts availability further, never earlier
    g2 = oi.align_to_grid(df, d0, d0 + 4 * METRICS_STEP_MS, lag_ms=2 * METRICS_STEP_MS)
    assert g2["missing"].tolist()[:2] == [True, True]
    assert bool(g2.loc[2, "present"]) is True and int(g2.loc[2, "obs_time_ms"]) == d0


def test_align_rejects_bad_inputs() -> None:
    d0 = oi.date_bounds_ms("2024-12-31")[0]
    df = _frame([d0, d0])
    with pytest.raises(ValueError, match="duplicate"):
        oi.align_to_grid(df, d0, d0 + METRICS_STEP_MS)
    with pytest.raises(ValueError, match="5-minute"):
        oi.align_to_grid(_frame([d0 + 1]), d0, d0 + 2 * METRICS_STEP_MS)
    with pytest.raises(ValueError, match="empty grid"):
        oi.align_to_grid(_frame([d0]), d0, d0)
    with pytest.raises(ValueError, match="multiples"):
        oi.align_to_grid(_frame([d0]), d0 + 1, d0 + 2 * METRICS_STEP_MS)
    with pytest.raises(ValueError):
        oi.align_to_grid(pd.DataFrame({"create_time_ms": [d0]}), d0, d0 + METRICS_STEP_MS)


# =========================================================================
# 4. missing is a flag, never a zero (synthetic grid)
# =========================================================================


def test_pre_2021_12_slots_are_flagged_missing_not_zero() -> None:
    """Grid before 2021-12 (when most coins have no archive) -> missing=True, NaN."""
    # snapshot data exists only from 2021-12-01 00:00 onward (like most coins)
    first = oi.date_bounds_ms("2021-12-01")[0]
    ms = [first + i * METRICS_STEP_MS for i in range(EXPECTED_SLOTS_PER_DAY)]
    df = _frame(ms)
    start = oi.date_bounds_ms("2021-11-29")[0]
    end = first + 3 * METRICS_STEP_MS
    g = oi.align_to_grid(df, start, end)

    first_visible = first + PUBLICATION_LAG_MS
    pre = g[g["ts_ms"] < first_visible]
    # 2 days (Nov 29, Nov 30) + 2021-12-01 00:00 itself cannot see the 00:00 snapshot
    assert len(pre) == 2 * EXPECTED_SLOTS_PER_DAY + 1
    assert pre["present"].eq(False).all()
    assert pre["missing"].eq(True).all()
    assert (pre["obs_time_ms"] == -1).all()
    assert pre["n_values"].eq(0).all()
    assert pre[list(VALUE_COLUMNS)].isna().all().all()
    # explicitly: no zero was substituted anywhere in the missing region
    assert float(np.nansum(pre[list(VALUE_COLUMNS)].to_numpy(dtype=np.float64))) == 0.0

    at = g[g["ts_ms"] == first_visible].iloc[0]
    assert bool(at["present"]) is True and bool(at["missing"]) is False
    assert int(at["obs_time_ms"]) == first
    assert float(at["sum_open_interest"]) == 10.0
    assert g["missing"].sum() == len(pre)


def test_missing_slot_inside_day_is_nan_and_not_carried() -> None:
    d0 = oi.date_bounds_ms("2024-12-31")[0]
    # observations at 00:00 and 00:10; the 00:05 slot is absent from the archive
    df = _frame([d0, d0 + 2 * METRICS_STEP_MS])
    g = oi.align_to_grid(df, d0, d0 + 4 * METRICS_STEP_MS).set_index("ts_ms")
    # ts 00:00 -> source 23:55 missing
    assert bool(g.loc[d0, "missing"]) is True
    # ts 00:05 -> source 00:00 present
    assert bool(g.loc[d0 + METRICS_STEP_MS, "present"]) is True
    # ts 00:10 -> source 00:05 absent: missing, NaN, and NOT the 00:00 value
    assert bool(g.loc[d0 + 2 * METRICS_STEP_MS, "missing"]) is True
    assert np.isnan(g.loc[d0 + 2 * METRICS_STEP_MS, "sum_open_interest"])
    assert int(g.loc[d0 + 2 * METRICS_STEP_MS, "obs_time_ms"]) == -1
    # ts 00:15 -> source 00:10 present
    assert bool(g.loc[d0 + 3 * METRICS_STEP_MS, "present"]) is True
    assert int(g.loc[d0 + 3 * METRICS_STEP_MS, "obs_time_ms"]) == d0 + 2 * METRICS_STEP_MS


def test_empty_fields_in_a_present_row_are_nan_and_counted() -> None:
    first = oi.date_bounds_ms("2024-12-31")[0]
    raw = _day_csv(
        "2024-12-31",
        n=2,
        blank={0: ("count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio")},
        zero={1: ("sum_taker_long_short_vol_ratio",)},
    )
    df = oi.parse_metrics_csv(raw, symbol="BTCUSDT")
    g = oi.align_to_grid(df, first, first + 4 * METRICS_STEP_MS).set_index("ts_ms")
    row = g.loc[first + PUBLICATION_LAG_MS]  # source = slot 0
    assert bool(row["present"]) is True and bool(row["missing"]) is False
    assert int(row["n_values"]) == len(VALUE_COLUMNS) - 2
    assert np.isnan(row["count_toptrader_long_short_ratio"])
    assert np.isnan(row["sum_toptrader_long_short_ratio"])
    assert float(row["sum_open_interest"]) == 1000.0
    row1 = g.loc[first + METRICS_STEP_MS + PUBLICATION_LAG_MS]  # source = slot 1
    assert int(row1["n_values"]) == len(VALUE_COLUMNS)
    assert float(row1["sum_taker_long_short_vol_ratio"]) == 0.0  # explicit archive zero


# =========================================================================
# 5. download_month (injected fetch): checksum, 404, cache, empty, fields
# =========================================================================


def test_download_month_ok_and_cached_without_network(tmp_path: Path) -> None:
    dates = oi.month_dates("2024-02")
    files = _day_files("BTCUSDT", list(dates))
    fetch = FakeArchive(files)
    res = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=fetch)
    assert res.status == "ok"
    assert res.days_in_month == 29 and res.days_ok == 29
    assert res.days_http_404 == 0 and res.days_error == 0
    assert res.n_rows == 29 * EXPECTED_SLOTS_PER_DAY == res.expected_rows
    assert res.n_missing_rows == 0 and res.parquet_bytes > 0
    assert res.first_ms == oi.month_bounds_ms("2024-02")[0]
    assert res.last_ms == oi.month_bounds_ms("2024-02")[1] - METRICS_STEP_MS
    assert res.last_ms < SEALED_CUTOFF_MS

    stored = oi.read_month(tmp_path, "BTCUSDT", "2024-02")
    assert list(stored.columns) == list(STORED_COLUMNS)
    assert len(stored) == 29 * EXPECTED_SLOTS_PER_DAY
    assert int(stored["create_time_ms"].max()) < SEALED_CUTOFF_MS
    assert stored["create_time_ms"].is_monotonic_increasing

    n_calls = len(fetch.calls)

    def boom(url: str) -> tuple[bytes | None, int]:
        raise AssertionError(f"cached month must not touch the network: {url}")

    res2 = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=boom)
    assert res2.from_cache is True and res2.status == "ok"
    assert res2.n_rows == res.n_rows and res2.parquet_bytes == res.parquet_bytes
    assert res2.days_ok == 29
    assert len(fetch.calls) == n_calls  # nothing new was fetched


def test_download_month_records_404_without_filling(tmp_path: Path) -> None:
    dates = oi.month_dates("2024-02")
    files = _day_files("BTCUSDT", list(dates[:10]))
    res = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=FakeArchive(files))
    assert res.status == "partial"
    assert res.days_ok == 10 and res.days_http_404 == 19 and res.days_error == 0
    assert res.n_rows == 10 * EXPECTED_SLOTS_PER_DAY
    assert res.expected_rows == 29 * EXPECTED_SLOTS_PER_DAY
    assert res.n_missing_rows == 19 * EXPECTED_SLOTS_PER_DAY
    assert res.day_status["2024-02-11"] == "http_404"
    assert res.day_status["2024-02-10"] == "ok"
    stored = oi.read_month(tmp_path, "BTCUSDT", "2024-02")
    assert int(stored["create_time_ms"].max()) < oi.date_bounds_ms("2024-02-11")[0]
    # the 19 missing days are absent (no zero rows, no carried values)
    have_days = set(pd.to_datetime(stored["create_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d"))
    assert len(have_days) == 10 and "2024-02-11" not in have_days


def test_download_month_empty_archive_writes_no_parquet(tmp_path: Path) -> None:
    res = oi.download_month("ETHUSDT", "2021-11", tmp_path, fetch=FakeArchive({}))
    assert res.status == "empty"
    assert res.days_http_404 == 30 and res.days_ok == 0 and res.n_rows == 0
    assert res.n_missing_rows == 30 * EXPECTED_SLOTS_PER_DAY
    assert res.parquet_bytes == 0
    assert not oi.month_parquet_path(tmp_path, "ETHUSDT", "2021-11").exists()
    assert oi.month_meta_path(tmp_path, "ETHUSDT", "2021-11").exists()  # audit sidecar only


def test_download_month_checksum_mismatch_is_an_error_not_data(tmp_path: Path) -> None:
    dates = oi.month_dates("2024-02")
    files = _day_files("BTCUSDT", list(dates[:2]))
    bad = {oi.archive_url("BTCUSDT", dates[0])}
    fetch = FakeArchive(files, bad_checksum=bad)
    res = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=fetch)
    assert res.day_status[dates[0]] == "checksum_mismatch"
    assert res.day_status[dates[1]] == "ok"
    assert res.days_error == 1 and res.days_ok == 1 and res.days_http_404 == 27
    assert res.status == "partial"
    stored = oi.read_month(tmp_path, "BTCUSDT", "2024-02")
    # only the good day's rows are stored; the rejected file contributed nothing
    assert len(stored) == EXPECTED_SLOTS_PER_DAY
    assert int(stored["create_time_ms"].min()) == oi.date_bounds_ms(dates[1])[0]


def test_download_month_preserves_empty_fields_and_zeros(tmp_path: Path) -> None:
    dates = oi.month_dates("2024-02")
    files: dict[str, bytes] = {}
    for d in dates:
        blank = {3: ("count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio")} if d == "2024-02-01" else {}
        zero = {4: ("sum_taker_long_short_vol_ratio",)} if d == "2024-02-01" else {}
        files[oi.archive_url("BTCUSDT", d)] = _zip_of(
            _day_csv(d, "BTCUSDT", blank=blank, zero=zero), f"BTCUSDT-metrics-{d}.csv"
        )
    res = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=FakeArchive(files))
    assert res.status == "ok"
    assert res.n_field_missing["count_toptrader_long_short_ratio"] == 1
    assert res.n_field_missing["sum_toptrader_long_short_ratio"] == 1
    assert res.n_field_missing["sum_open_interest"] == 0
    assert res.n_zero_values == 1
    assert res.n_rows == 29 * EXPECTED_SLOTS_PER_DAY  # rows kept even when a field is empty

    stored = oi.read_month(tmp_path, "BTCUSDT", "2024-02")
    d0 = oi.date_bounds_ms("2024-02-01")[0]
    r3 = stored[stored["create_time_ms"] == d0 + 3 * METRICS_STEP_MS].iloc[0]
    assert np.isnan(r3["count_toptrader_long_short_ratio"])
    assert np.isnan(r3["sum_toptrader_long_short_ratio"])
    assert float(r3["sum_open_interest"]) == 1003.0
    r4 = stored[stored["create_time_ms"] == d0 + 4 * METRICS_STEP_MS].iloc[0]
    assert float(r4["sum_taker_long_short_vol_ratio"]) == 0.0
    assert not np.isnan(r4["sum_taker_long_short_vol_ratio"])

    # aligned grid keeps the field NaN and shows 5 of 6 values for that slot
    g = oi.align_to_grid(stored, d0, d0 + 6 * METRICS_STEP_MS).set_index("ts_ms")
    row = g.loc[d0 + 3 * METRICS_STEP_MS + PUBLICATION_LAG_MS]
    assert bool(row["present"]) is True and int(row["n_values"]) == len(VALUE_COLUMNS) - 2


def test_download_month_dedupes_identical_duplicate_rows(tmp_path: Path) -> None:
    """Early archives list each slot twice: identical duplicates are dropped + counted."""
    dates = oi.month_dates("2024-02")

    def dup_csv(date: str) -> bytes:
        base = _day_csv(date, "BTCUSDT").decode()
        header, body = base.split("\n", 1)
        lines = [ln for ln in body.split("\n") if ln]
        return (header + "\n" + "\n".join(ln + "\n" + ln for ln in lines) + "\n").encode()

    files = {
        oi.archive_url("BTCUSDT", d): _zip_of(dup_csv(d), f"BTCUSDT-metrics-{d}.csv") for d in dates
    }
    res = oi.download_month("BTCUSDT", "2024-02", tmp_path, fetch=FakeArchive(files))
    assert res.status == "ok"
    assert res.n_rows == 29 * EXPECTED_SLOTS_PER_DAY
    assert res.n_duplicate_rows_removed == 29 * EXPECTED_SLOTS_PER_DAY
    assert res.n_missing_rows == 0 and res.days_error == 0
    assert res.n_zero_values == 0
    stored = oi.read_month(tmp_path, "BTCUSDT", "2024-02")
    assert len(stored) == 29 * EXPECTED_SLOTS_PER_DAY
    assert stored["create_time_ms"].is_unique

    # a conflicting duplicate (same timestamp, different value) fails the day instead
    bad_lines = _day_csv(dates[0], "BTCUSDT").decode().split("\n")
    bad_lines.insert(2, bad_lines[1].replace("1000.00000000", "9999.00000000"))
    files_bad = {
        oi.archive_url("BTCUSDT", dates[0]): _zip_of(("\n".join(bad_lines)).encode(), "x.csv"),
        oi.archive_url("BTCUSDT", dates[1]): _zip_of(_day_csv(dates[1], "BTCUSDT"), "y.csv"),
    }
    res_bad = oi.download_month("BTCUSDT", "2024-02", tmp_path / "bad", fetch=FakeArchive(files_bad))
    assert res_bad.day_status[dates[0]] == "bad_file"
    assert res_bad.day_status[dates[1]] == "ok"
    assert res_bad.days_error == 1 and res_bad.days_ok == 1


def test_measured_coverage_table_columns() -> None:
    res = oi.MonthResult(symbol="BTCUSDT", ym="2024-02", status="partial", days_in_month=29, days_ok=10,
                         days_http_404=19, n_rows=2880, expected_rows=8352, n_missing_rows=5472)
    tbl = oi.measured_coverage_table([res])
    assert list(tbl.columns)[:8] == [
        "symbol", "month", "status", "days_in_month", "days_ok", "days_http_404", "days_error", "n_rows"
    ]
    for c in VALUE_COLUMNS:
        assert f"nan_{c}" in tbl.columns
    assert tbl.loc[0, "n_missing_rows"] == 5472


# =========================================================================
# 6. S3 listing scan (injected listing) + coverage tables
# =========================================================================

_S3 = "http://s3.amazonaws.com/doc/2006-03-01/"


def _listing_xml(entries: list[tuple[str, int]], *, next_token: str | None = None) -> bytes:
    parts = [f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="{_S3}">']
    for key, size in entries:
        parts.append(f"<Contents><Key>{key}</Key><Size>{size}</Size></Contents>")
    if next_token:
        parts.append("<IsTruncated>true</IsTruncated>")
        parts.append(f"<NextContinuationToken>{next_token}</NextContinuationToken>")
    else:
        parts.append("<IsTruncated>false</IsTruncated>")
    parts.append("</ListBucketResult>")
    return "".join(parts).encode()


class FakeS3:
    def __init__(self, objects: list[tuple[str, int]], *, paginate: bool = False) -> None:
        self.objects = objects
        self.paginate = paginate
        self.calls: list[str] = []

    def __call__(self, url: str) -> tuple[bytes | None, int]:
        from urllib.parse import parse_qs, urlparse

        self.calls.append(url)
        q = parse_qs(urlparse(url).query)
        prefix = q.get("prefix", [""])[0]
        token = q.get("continuation-token", [None])[0]
        hits = [(k, s) for k, s in self.objects if k.startswith(prefix)]
        if self.paginate and token is None and len(hits) > 1:
            return _listing_xml(hits[:1], next_token="tok1"), 200
        if self.paginate and token == "tok1":
            return _listing_xml(hits[1:]), 200
        return _listing_xml(hits), 200


def _key(sym: str, date: str) -> str:
    return f"data/futures/um/daily/metrics/{sym}/{sym}-metrics-{date}.zip"


def test_scan_archive_never_requests_or_returns_2025() -> None:
    objects = [
        (_key("BTCUSDT", "2020-09-01"), 100),
        (_key("BTCUSDT", "2020-09-02"), 100),
        (_key("BTCUSDT", "2023-01-01") + ".CHECKSUM", 97),
        (_key("BTCUSDT", "2023-01-01"), 120),
        # a key from the sealed period: it cannot match a <=2024 prefix, and if it
        # ever reached parse_listing_keys it must raise.
        (_key("BTCUSDT", "2025-01-01"), 130),
    ]
    fetch = FakeS3(objects)
    scan = oi.scan_archive(["BTCUSDT"], years=(2020, 2023), fetch=fetch, max_workers=2)
    assert scan["date"].tolist() == ["2020-09-01", "2020-09-02", "2023-01-01"]
    assert scan["zip_bytes"].tolist() == [100, 100, 120]
    assert fetch.calls and all(
        ("BTCUSDT-metrics-2020" in u or "BTCUSDT-metrics-2023" in u) and "2025" not in u
        for u in fetch.calls
    )
    assert all("metrics-2025" not in u for u in fetch.calls)
    assert (scan["date"] < "2025-01-01").all()

    with pytest.raises(SealedDateError):
        oi.parse_listing_keys([(_key("BTCUSDT", "2025-01-01"), 130)], "BTCUSDT")
    with pytest.raises(SealedDateError):
        oi.scan_archive(["BTCUSDT"], years=(2025,), fetch=fetch)


def test_scan_archive_paginates() -> None:
    objects = [(_key("BTCUSDT", "2023-01-01"), 1), (_key("BTCUSDT", "2023-01-02"), 2), (_key("BTCUSDT", "2023-01-03"), 3)]
    fetch = FakeS3(objects, paginate=True)
    scan = oi.scan_archive(["BTCUSDT"], years=(2023,), fetch=fetch, max_workers=1)
    assert scan["date"].tolist() == ["2023-01-01", "2023-01-02", "2023-01-03"]
    assert len(fetch.calls) == 2


def test_coverage_tables_by_symbol_and_month() -> None:
    scan = pd.DataFrame(
        {
            "symbol": ["AAAUSDT"] * 31 + ["BBBUSDT"] * 28 + ["ZZZUSDT"] * 1,
            "date": list(oi.month_dates("2024-01")) + list(oi.month_dates("2024-02"))[:28] + ["2024-04-05"],
            "zip_bytes": [100] * 31 + [10] * 28 + [1],
        }
    )
    universe = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "BBBUSDT", "CCCUSDT"],
            "month": ["2024-01", "2024-02", "2024-03"],
        }
    )
    sm = oi.coverage_by_symbol_month(scan, universe)
    idx = sm.set_index(["symbol", "month"])
    assert idx.loc[("AAAUSDT", "2024-01"), "status"] == "complete"
    assert int(idx.loc[("AAAUSDT", "2024-01"), "days_with_file"]) == 31
    assert bool(idx.loc[("AAAUSDT", "2024-01"), "in_universe"]) is True
    assert idx.loc[("BBBUSDT", "2024-02"), "status"] == "partial"  # 28 of 29 (leap year)
    assert int(idx.loc[("BBBUSDT", "2024-02"), "days_in_month"]) == 29
    assert idx.loc[("CCCUSDT", "2024-03"), "status"] == "missing"
    assert int(idx.loc[("CCCUSDT", "2024-03"), "days_with_file"]) == 0
    assert pd.isna(idx.loc[("CCCUSDT", "2024-03"), "first_date"])
    assert idx.loc[("ZZZUSDT", "2024-04"), "status"] == "partial"
    assert bool(idx.loc[("ZZZUSDT", "2024-04"), "in_universe"]) is False

    bm = oi.coverage_by_month(sm).set_index("month")
    assert int(bm.loc["2024-01", "symbol_months_complete"]) == 1
    assert int(bm.loc["2024-02", "symbol_months_partial"]) == 1
    assert int(bm.loc["2024-03", "symbol_months_missing"]) == 1
    assert int(bm.loc["2024-04", "symbol_months"]) == 1

    bs = oi.coverage_by_symbol(sm).set_index("symbol")
    assert bs.loc["AAAUSDT", "first_date"] == "2024-01-01"
    assert bs.loc["AAAUSDT", "last_date"] == "2024-01-31"
    assert int(bs.loc["CCCUSDT", "months_missing"]) == 1
    assert pd.isna(bs.loc["CCCUSDT", "first_date"])
    assert int(bs.loc["AAAUSDT", "days_with_file"]) == 31


# =========================================================================
# 7. committed archive coverage tables (always run, no local data needed)
# =========================================================================


def _read_coverage() -> pd.DataFrame:
    cov = pd.read_csv(COVERAGE_GZ, dtype={"symbol": str, "month": str})
    cov["in_universe"] = cov["in_universe"].astype(bool)
    return cov


def test_committed_coverage_table_shape_and_totals() -> None:
    assert COVERAGE_GZ.exists() and BY_MONTH_CSV.exists() and BY_SYMBOL_CSV.exists()
    cov = _read_coverage()
    assert len(cov) == 8873  # 8,058 universe pairs + 815 archive-only pairs
    assert int(cov["in_universe"].sum()) == 8058
    assert set(cov["status"]) <= {"complete", "partial", "missing"}
    assert int(cov["days_with_file"].sum()) == 223_518  # measured S3 listing
    assert int(cov["zip_bytes"].sum()) == 2_520_875_975  # measured S3 sizes (bytes)
    assert int((cov["status"] == "complete").sum()) == 7157
    assert int((cov["status"] == "partial").sum()) == 430
    assert int((cov["status"] == "missing").sum()) == 1286
    assert cov["month"].min() == "2020-07" and cov["month"].max() == "2024-12"
    assert cov["first_date"].dropna().min() == "2020-09-01"
    assert cov["last_date"].dropna().max() == "2024-12-31"
    # the seal: nothing at/after 2025-01-01 in the coverage table
    assert (cov["last_date"].dropna() < "2025-01-01").all()
    assert (cov["month"] < "2025-01").all()


def test_committed_coverage_marks_pre_2021_12_missing() -> None:
    cov = _read_coverage()
    pre = cov[(cov["month"] < "2021-12") & (cov["in_universe"])]
    assert len(pre) == 1295  # universe coin-months before 2021-12
    non_btc = pre[pre["symbol"] != "BTCUSDT"]
    assert len(non_btc) == 1295 - 17  # BTC has 17 universe months before 2021-12
    assert non_btc["status"].eq("missing").all()
    assert non_btc["days_with_file"].eq(0).all()
    assert non_btc["first_date"].isna().all()
    # BTCUSDT is the only coin with an archive before 2021-12 (from 2020-09-01)
    btc = pre[pre["symbol"] == "BTCUSDT"].set_index("month")
    assert btc.loc["2020-07", "status"] == "missing"
    assert btc.loc["2020-08", "status"] == "missing"
    assert btc.loc["2020-09", "status"] == "complete"  # 30 / 30 days
    assert int(btc.loc["2020-09", "days_with_file"]) == 30
    assert btc.loc["2020-10", "days_with_file"] >= 30
    assert btc.loc["2021-11", "status"] != "missing"
    # every symbol with any file before 2021-12 is BTCUSDT
    with_files = cov[(cov["month"] < "2021-12") & (cov["days_with_file"] > 0)]
    assert set(with_files["symbol"]) == {"BTCUSDT"}
    assert with_files["month"].min() == "2020-09" and with_files["month"].max() == "2021-11"


def test_committed_coverage_testable_years_2023_and_2024_are_covered() -> None:
    cov = _read_coverage()
    assert TESTABLE_YEARS == (2023, 2024)
    assert oi.TESTABLE_YEARS == (2023, 2024)
    for year in TESTABLE_YEARS:
        sub = cov[(cov["month"].str[:4] == str(year)) & cov["in_universe"]]
        assert len(sub) == (2014 if year == 2023 else 3018)
        assert (sub["days_with_file"] > 0).all()  # every universe coin-month has files
        assert sub["status"].isin(["complete", "partial"]).all()
        assert int((sub["status"] == "missing").sum()) == 0
    # counts stated in the report
    y23 = cov[(cov["month"].str[:4] == "2023") & cov["in_universe"]]
    y24 = cov[(cov["month"].str[:4] == "2024") & cov["in_universe"]]
    assert int(y23["days_with_file"].sum()) == 61_269
    assert int(y24["days_with_file"].sum()) == 92_030
    assert int(y23["status"].eq("partial").sum()) == 30
    assert int(y24["status"].eq("partial").sum()) == 4
    # 2022 holds the last archive hole: ICPUSDT 2022-01..06 has zero files
    icp = cov[(cov["symbol"] == "ICPUSDT") & (cov["month"] >= "2022-01") & (cov["month"] <= "2022-06")]
    assert len(icp) == 6 and icp["status"].eq("missing").all()
    assert cov[cov["symbol"] == "LENDUSDT"]["status"].eq("missing").all()  # no archive ever


def test_committed_coverage_preview_matches_full_table() -> None:
    """The small CSV preview is a verbatim subset of the full gzip table."""
    assert COVERAGE_PREVIEW_CSV.exists()
    cov = _read_coverage()
    prev = pd.read_csv(COVERAGE_PREVIEW_CSV, dtype={"symbol": str, "month": str})
    prev["in_universe"] = prev["in_universe"].astype(bool)
    assert len(prev) == 16
    keys = pd.MultiIndex.from_frame(prev[["symbol", "month"]])
    assert keys.is_unique
    sub = cov.set_index(["symbol", "month"]).loc[keys].reset_index()
    pd.testing.assert_frame_equal(sub, prev, check_dtype=False)
    # the preview shows the pre-2021-12 'missing' rows and both testable years
    assert ((prev["month"] < "2021-12") & (prev["status"] == "missing")).any()
    assert {"2023", "2024"} <= set(prev["month"].str[:4])


def test_committed_summary_tables_match_coin_month_table() -> None:
    cov = _read_coverage()
    bm = pd.read_csv(BY_MONTH_CSV, dtype={"month": str})
    bs = pd.read_csv(BY_SYMBOL_CSV, dtype={"symbol": str})
    re_bm = oi.coverage_by_month(cov)
    re_bs = oi.coverage_by_symbol(cov)
    pd.testing.assert_frame_equal(bm.reset_index(drop=True), re_bm.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(bs.reset_index(drop=True), re_bs.reset_index(drop=True), check_dtype=False)
    assert len(bm) == 54  # 2020-07 .. 2024-12
    assert len(bs) == 334
    assert int(bm["days_with_file"].sum()) == 223_518
    assert int(bs["days_with_file"].sum()) == 223_518


# =========================================================================
# 8. local pilot store (skipped with a visible reason when absent)
# =========================================================================


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"local metrics pilot store missing {path}; run scripts/download_metrics.py --pilot")
    return path


def test_real_pilot_store_is_sealed_and_matches_measured_table() -> None:
    _need(STORE)
    if not MEASURED_CSV.exists():
        pytest.skip(f"measured pilot table missing: {MEASURED_CSV}")
    # The measured table and its summary pin the #5 pilot scope (58
    # coin-months). The whole local store was later extended to the full
    # archive for the #9 OI branch, so "every file in the store" (and hence
    # the store-wide max timestamp) no longer has to equal the pilot table's
    # max. What's still pinned: every pilot file is present, sealed-past,
    # and matches the table exactly -- and every other file in the store is
    # sealed-past too (the seal check itself is unweakened).
    measured = pd.read_csv(MEASURED_CSV, dtype={"symbol": str, "month": str})
    assert len(measured) == 58
    pilot_files = {
        oi.month_parquet_path(STORE, row.symbol, row.month)
        for row in measured.itertuples(index=False)
        if int(row.n_rows) > 0
    }
    month_files = [f for f in STORE.rglob("*.parquet") if f.parent != STORE]
    assert len(month_files) > 40
    assert pilot_files <= set(month_files)
    pilot_max_seen = 0
    for f in month_files:
        df = pd.read_parquet(f, columns=["create_time_ms"])
        if len(df):
            mx = int(df["create_time_ms"].max())
            assert mx < SEALED_CUTOFF_MS, f
            if f in pilot_files:
                pilot_max_seen = max(pilot_max_seen, mx)
    assert 0 < pilot_max_seen < SEALED_CUTOFF_MS
    assert int(measured["last_ms"].dropna().max()) == pilot_max_seen
    assert int(measured["n_rows"].sum()) > 400_000
    assert set(measured["status"]) <= {"ok", "partial", "empty", "cached"}
    assert int((measured["status"] == "empty").sum()) >= 3  # pre-archive months + ICP hole
    assert int((measured["status"] == "ok").sum()) >= 42
    # every measured file-backed month has a parquet and a sidecar meta
    for row in measured.itertuples(index=False):
        if int(row.n_rows) > 0:
            assert oi.month_parquet_path(STORE, row.symbol, row.month).exists()
            assert oi.month_meta_path(STORE, row.symbol, row.month).exists()


def test_real_pre_2021_12_eth_month_yields_missing_flag() -> None:
    """ETHUSDT 2021-12 is the first archive month -> grid before 2021-12-01 is 'missing'."""
    path = _need(STORE / "ETHUSDT" / "ETHUSDT-metrics-2021-12.parquet")
    assert path.exists()
    df = oi.read_month(STORE, "ETHUSDT", "2021-12")
    first_ms = oi.date_bounds_ms("2021-12-01")[0]
    assert int(df["create_time_ms"].min()) == first_ms
    assert int(df["create_time_ms"].max()) == oi.date_bounds_ms("2021-12-31")[0] + 23 * 3_600_000 + 55 * 60_000
    # measured: 8,921 of 8,928 slots (7 archive slots absent, kept missing not zero)
    assert len(df) == 8921
    assert 31 * EXPECTED_SLOTS_PER_DAY - len(df) == 7

    start = oi.date_bounds_ms("2021-11-30")[0]
    end = first_ms + 3 * METRICS_STEP_MS
    g = oi.align_to_grid(df, start, end)
    first_visible = first_ms + PUBLICATION_LAG_MS
    pre = g[g["ts_ms"] < first_visible]
    assert len(pre) == EXPECTED_SLOTS_PER_DAY + 1  # 2021-11-30 + 2021-12-01 00:00
    assert pre["missing"].eq(True).all() and pre["present"].eq(False).all()
    assert pre[list(VALUE_COLUMNS)].isna().all().all()
    assert (pre["obs_time_ms"] == -1).all()
    at = g[g["ts_ms"] == first_visible].iloc[0]
    assert bool(at["present"]) is True and int(at["obs_time_ms"]) == first_ms

    # the archive coverage table agrees: ETHUSDT 2021-11 is missing, 2021-12 present
    cov = _read_coverage().set_index(["symbol", "month"])
    assert cov.loc[("ETHUSDT", "2021-11"), "status"] == "missing"
    assert int(cov.loc[("ETHUSDT", "2021-12"), "days_with_file"]) == 31
    assert int(cov.loc[("ETHUSDT", "2021-12"), "days_with_file"]) == int(
        cov.loc[("ETHUSDT", "2021-12"), "days_in_month"]
    )


def test_real_btc_archive_starts_2020_09_and_pre_slots_are_missing() -> None:
    path = _need(STORE / "BTCUSDT" / "BTCUSDT-metrics-2020-09.parquet")
    assert path.exists()
    assert not (STORE / "BTCUSDT" / "BTCUSDT-metrics-2020-08.parquet").exists()
    df = oi.read_month(STORE, "BTCUSDT", "2020-09")
    assert int(df["create_time_ms"].min()) == oi.date_bounds_ms("2020-09-01")[0]
    start = oi.date_bounds_ms("2020-08-31")[0]
    g = oi.align_to_grid(df, start, oi.date_bounds_ms("2020-09-01")[0] + 2 * METRICS_STEP_MS)
    pre = g[g["ts_ms"] < oi.date_bounds_ms("2020-09-01")[0] + PUBLICATION_LAG_MS]
    assert len(pre) == EXPECTED_SLOTS_PER_DAY + 1
    assert pre["missing"].eq(True).all()
    assert pre[list(VALUE_COLUMNS)].isna().all().all()
    cov = _read_coverage().set_index(["symbol", "month"])
    assert cov.loc[("BTCUSDT", "2020-08"), "status"] == "missing"
    assert cov.loc[("BTCUSDT", "2020-09"), "status"] == "complete"


def test_real_edge_case_months_measured() -> None:
    """Measured archive anomalies: one-day hole, empty fields, stub day, delistings."""
    if not MEASURED_CSV.exists():
        pytest.skip(f"measured pilot table missing: {MEASURED_CSV}")
    measured = pd.read_csv(MEASURED_CSV, dtype={"symbol": str, "month": str}).set_index(["symbol", "month"])
    # EDU 2023-12: exactly one missing day (2023-12-17) -> 30 of 31 days, partial
    r = measured.loc[("EDUUSDT", "2023-12")]
    assert r["status"] == "partial" and int(r["days_ok"]) == 30 and int(r["days_http_404"]) == 1
    # measured rows: 8,622 = 30 * 288 - 18 absent 5-minute slots inside the present days
    assert int(r["n_rows"]) == 8622 == 30 * EXPECTED_SLOTS_PER_DAY - 18
    assert int(r["n_missing_rows"]) == EXPECTED_SLOTS_PER_DAY + 18
    # ETHUSDT 2021-11: empty before archive onset (all 404), no rows, no zero fill
    r = measured.loc[("ETHUSDT", "2021-11")]
    assert r["status"] == "empty" and int(r["n_rows"]) == 0
    assert int(r["n_missing_rows"]) == 30 * EXPECTED_SLOTS_PER_DAY
    # SFP 2023-11: 6 rows with an empty CSV field -> NaN counted, never zero
    r = measured.loc[("SFPUSDT", "2023-11")]
    assert int(r["nan_sum_taker_long_short_vol_ratio"]) >= 6
    # AUDIOUSDT 2024-06: one-row stub day -> far fewer rows than days*288
    r = measured.loc[("AUDIOUSDT", "2024-06")]
    assert int(r["n_rows"]) < 26 * EXPECTED_SLOTS_PER_DAY
    # MATICUSDT 2024-09: stops mid-month (13 / 30 days)
    r = measured.loc[("MATICUSDT", "2024-09")]
    assert r["status"] == "partial" and int(r["days_ok"]) == 13


def test_real_empty_field_rows_are_nan_in_store() -> None:
    path = _need(STORE / "SFPUSDT" / "SFPUSDT-metrics-2023-11.parquet")
    if not path.exists():
        pytest.skip(f"pilot month missing: {path}")
    df = oi.read_month(STORE, "SFPUSDT", "2023-11")
    nan_counts = df[list(VALUE_COLUMNS)].isna().sum().to_dict()
    assert sum(nan_counts.values()) >= 6
    bad = df[df[list(VALUE_COLUMNS)].isna().any(axis=1)]
    assert len(bad) >= 1
    # the row exists with its other values, is not zeroed, and has <6 finite values
    assert bad["sum_open_interest"].notna().all()
    g = oi.align_to_grid(df, int(df["create_time_ms"].min()), int(df["create_time_ms"].min()) + 7 * 86_400_000)
    assert (g["n_values"] < len(VALUE_COLUMNS)).any()
    assert int((g["n_values"] == 0).sum()) > 0  # missing slots are 0-valued count, not zeros
    # no NaN inside the missing-slot region was replaced with 0
    miss = g[g["missing"]]
    assert miss[list(VALUE_COLUMNS)].isna().all().all()


def test_real_pilot_measured_summary_json() -> None:
    if not MEASURED_SUMMARY.exists():
        pytest.skip(f"measured summary missing: {MEASURED_SUMMARY}")
    import json

    s = json.loads(MEASURED_SUMMARY.read_text(encoding="utf-8"))
    assert s["sealed_cutoff_ms"] == SEALED_CUTOFF_MS
    assert int(s["max_create_time_ms"]) < SEALED_CUTOFF_MS
    measured = pd.read_csv(MEASURED_CSV, dtype={"symbol": str, "month": str})
    assert int(s["max_create_time_ms"]) == int(measured["last_ms"].dropna().max())
    assert s["max_create_time_utc"] < "2025-01-01T00:00:00+00:00"
    assert int(s["n_rows_total"]) == int(s["expected_rows_total"] - s["n_missing_rows_total"])
    assert s["nan_total_by_column"]["sum_open_interest"] == 0  # OI itself never empty in pilot
    assert int(s["n_zero_values_total"]) > 0  # archive zeros exist and were kept
    assert int(s["n_duplicate_rows_removed_total"]) > 0  # early duplicate rows dropped + counted
    assert int(s["n_sealed_rows_dropped_total"]) == 0
