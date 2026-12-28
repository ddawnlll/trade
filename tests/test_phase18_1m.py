"""Tests for Phase-18 issue #3: 1-minute USDT-M ingestion (offline + synthetic).

Network is never touched here: ``fetch`` is injected.  The real-network pilot and
the full download are exercised by ``scripts/download_1m.py --limit/--verify-panel``
and reported in ``research/phase18/DATA_1M.md``.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.data.minute_klines import (
    FIRST_1M_YM,
    LAST_1M_YM,
    CoinMonthPlan,
    SealedMonthError,
    aggregate_hourly,
    assert_unsealed_inclusive,
    compare_hourly,
    coverage_table,
    download_coin_month,
    expected_minutes,
    month_bounds_ms,
    month_gap_report,
    parse_kline_csv,
    parse_kline_zip,
    plan_from_universe,
    read_parquet,
    verify_checksum,
    write_parquet,
    ym_range,
)

SEALED_MS = 1735689600000  # 2025-01-01T00:00:00Z


def _csv_bytes(rows: list[list], *, header: bool = True) -> bytes:
    lines = []
    if header:
        lines.append("open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore")
    for r in rows:
        lines.append(",".join(str(x) for x in r))
    return ("\n".join(lines) + "\n").encode()


def _zip(csv: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("X-1m-2020-07.csv", csv)
    return buf.getvalue()


def _minute_rows(start_ms: int, n: int, *, gap_at: int | None = None) -> list[list]:
    rows = []
    for i in range(n):
        if gap_at is not None and i == gap_at:
            continue
        t = start_ms + i * 60_000
        rows.append([t, 100 + i, 101 + i, 99 + i, 100.5 + i, 10 + i, t + 59_999, 1000 + i, 5, 4, 400, 0])
    return rows


# ---------- seal guards ----------

def test_ym_range_bounds_and_sealed_refusal() -> None:
    months = ym_range()
    assert months[0] == FIRST_1M_YM and months[-1] == LAST_1M_YM and len(months) == 54
    with pytest.raises(SealedMonthError):
        ym_range("2024-12", "2025-01")
    with pytest.raises(SealedMonthError):
        ym_range("2020-06", "2020-07")
    with pytest.raises(SealedMonthError):
        month_bounds_ms("2025-01")
    with pytest.raises(ValueError):
        ym_range("2024-13", "2024-12")


def test_sealed_cutoff_assertion() -> None:
    assert_unsealed_inclusive(SEALED_MS - 60_000)
    with pytest.raises(AssertionError, match="Sealed data rejected"):
        assert_unsealed_inclusive(SEALED_MS)
    with pytest.raises(AssertionError):
        assert_unsealed_inclusive(pd.Series([SEALED_MS - 60_000, SEALED_MS]))


def test_expected_minutes() -> None:
    assert expected_minutes("2024-02") == 29 * 1440  # leap year
    assert expected_minutes("2023-02") == 28 * 1440
    assert expected_minutes("2024-12") == 31 * 1440


# ---------- parsing ----------

def test_parse_headered_and_headerless() -> None:
    start, _ = month_bounds_ms("2020-07")
    rows = _minute_rows(start, 3)
    a = parse_kline_csv(_csv_bytes(rows, header=True))
    b = parse_kline_csv(_csv_bytes(rows, header=False))
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["open_time_ms", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"]
    assert a["open_time_ms"].tolist() == [start, start + 60_000, start + 120_000]
    assert a["trades"].dtype.kind == "i" and a["open"].dtype.kind == "f"


def test_parse_drops_sealed_rows() -> None:
    rows = _minute_rows(SEALED_MS - 120_000, 3)  # last row at/after cutoff
    df = parse_kline_csv(_csv_bytes(rows))
    assert df["open_time_ms"].max() < SEALED_MS
    assert len(df) == 2


def test_parse_zip_and_checksum() -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 2)))
    df = parse_kline_zip(body)
    assert len(df) == 2
    chk = f"{hashlib.sha256(body).hexdigest()}  X-1m-2020-07.zip\n".encode()
    assert verify_checksum(body, chk)
    assert not verify_checksum(body + b"x", chk)


# ---------- hourly aggregation & panel comparison ----------

def test_aggregate_hourly_exact() -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 120)))
    h = aggregate_hourly(df)
    assert len(h) == 2 and h["n_minutes"].tolist() == [60, 60]
    assert h.loc[0, "open"] == 100 and h.loc[0, "close"] == 159.5
    assert h.loc[0, "high"] == 160 and h.loc[0, "low"] == 99
    assert h.loc[0, "trades"] == 60 * 5
    assert h.loc[0, "volume"] == float(sum(10 + i for i in range(60)))


def test_compare_hourly_matches_and_flags_gaps() -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 180, gap_at=70)))
    agg = aggregate_hourly(df)
    panel = agg.drop(columns=["n_minutes"]).copy()
    panel.loc[panel["open_time_ms"] == start + 3_600_000, "close"] += 1.0  # planted mismatch
    m = compare_hourly(df, panel)
    assert m["in_both"].sum() == 3
    bad = m[m["open_time_ms"] == start + 3_600_000].iloc[0]
    assert not bool(bad["close_match"])
    good = m[m["open_time_ms"] == start].iloc[0]
    assert bool(good["close_match"]) and bool(good["trades_match"])


def test_month_gap_report_counts_missing() -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 44640, gap_at=100)))
    # _minute_rows with gap skips index 100 -> 44639 rows, 1 missing inside span
    rep = month_gap_report(df, "2020-07")
    assert rep["n_rows"] == 44639
    assert rep["missing_inside_span"] == 1
    assert rep["n_missing_minutes"] == 1
    assert rep["max_gap_minutes"] == 2


# ---------- download (injected fetch, no network) ----------

def _fake_fetch(body: bytes, ym_url_month: str = "2020-07"):
    chk = f"{hashlib.sha256(body).hexdigest()}  f.zip\n".encode()

    def fetch(url: str):
        if url.endswith(".CHECKSUM"):
            return chk, 200
        return body, 200

    return fetch


def test_download_writes_lossless_parquet_and_is_idempotent(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 44640)))
    plan = CoinMonthPlan("BTCUSDT", "2020-07")
    r1 = download_coin_month(plan, tmp_path, fetch=_fake_fetch(body))
    assert r1.status == "ok" and r1.n_rows == 44640 and r1.n_missing_minutes == 0
    dest = tmp_path / "BTCUSDT" / "BTCUSDT-1m-2020-07.parquet"
    df = read_parquet(dest)
    assert df["open"].iloc[0] == 100.0 and df["close"].iloc[-1] == 100.5 + 44639
    assert r1.parquet_bytes == dest.stat().st_size > 0
    r2 = download_coin_month(plan, tmp_path, fetch=_fake_fetch(b"garbage"))
    assert r2.status == "cached" and r2.n_rows == 44640


def test_download_404_is_reported_not_filled(tmp_path: Path) -> None:
    def fetch(url: str):
        return None, 404

    r = download_coin_month(CoinMonthPlan("LUNCUSDT", "2022-12"), tmp_path, fetch=fetch)
    assert r.status == "http_404" and r.n_rows == 0
    assert not list(tmp_path.rglob("*.parquet"))


def test_download_checksum_mismatch_rejected(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 10)))

    def fetch(url: str):
        if url.endswith(".CHECKSUM"):
            return b"0" * 64 + b"  f.zip\n", 200
        return body, 200

    r = download_coin_month(CoinMonthPlan("BTCUSDT", "2020-07"), tmp_path, fetch=fetch)
    assert r.status == "checksum_mismatch"
    assert not list(tmp_path.rglob("*.parquet"))


def test_download_refuses_sealed_month(tmp_path: Path) -> None:
    with pytest.raises(SealedMonthError):
        download_coin_month(CoinMonthPlan("BTCUSDT", "2025-01"), tmp_path, fetch=lambda u: (b"", 200))


# ---------- universe plan ----------

def test_plan_from_universe_dedupes_and_guards() -> None:
    uni = pd.DataFrame({
        "symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT", "LUNCUSDT"],
        "month": ["2020-07", "2020-07", "2020-07", "2022-12"],
    })
    plans = plan_from_universe(uni)
    assert [(p.symbol, p.ym) for p in plans] == [("BTCUSDT", "2020-07"), ("ETHUSDT", "2020-07"), ("LUNCUSDT", "2022-12")]
    with pytest.raises(SealedMonthError):
        plan_from_universe(pd.DataFrame({"symbol": ["BTCUSDT"], "month": ["2025-01"]}))
    with pytest.raises(ValueError):
        plan_from_universe(pd.DataFrame({"symbol": ["BTCUSDT"]}))


def test_write_read_roundtrip_lossless(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 100)))
    p = tmp_path / "x.parquet"
    write_parquet(df, p)
    back = read_parquet(p)
    pd.testing.assert_frame_equal(df, back)
    assert back["open_time_ms"].max() < SEALED_MS


def test_coverage_table_shape() -> None:
    from trade.data.minute_klines import DownloadResult

    cov = coverage_table([DownloadResult("BTCUSDT", "2020-07", "ok", 44640, 0, 100, 200, 1, 2)])
    assert list(cov.columns) == ["symbol", "month", "status", "n_rows", "n_missing_minutes", "zip_bytes", "parquet_bytes", "first_ms", "last_ms"]
    assert cov.loc[0, "n_rows"] == 44640


def test_real_v3_universe_shape_if_present() -> None:
    """If the local v3 panel is present, the plan must be 8,058 pairs / 334 symbols / 353.6M min."""
    root = Path(__file__).resolve().parents[1]
    uni_path = root / "data" / "panel_v3" / "monthly_universe.parquet"
    if not uni_path.exists():
        pytest.skip("v3 panel not in this checkout")
    from trade.data.minute_klines import load_universe

    uni = load_universe(uni_path)
    plans = plan_from_universe(uni)
    assert len(plans) == 8058
    assert len({p.symbol for p in plans}) == 334
    assert sum(expected_minutes(p.ym) for p in plans) == 353_573_280
