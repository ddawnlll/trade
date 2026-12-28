"""Tests for Phase-18 issue #4: spot 1-minute ingestion (offline + synthetic).

Network is never touched here: ``fetch`` is injected.  The real-network pilot,
the size measurement and any full download are exercised by
``scripts/download_spot_1m.py`` and reported in ``research/phase18/DATA_SPOT_1M.md``.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.data.spot_minute_klines import (
    FIRST_SPOT_YM,
    LAST_SPOT_YM,
    PHASE18_ROUNDS,
    DownloadResult,
    SealedMonthError,
    SpotCoinMonthPlan,
    aggregate_hourly,
    assert_unsealed_inclusive,
    build_mapping,
    classify_spot_symbol,
    compare_hourly,
    count_rows_before_cutoffs,
    coverage_table,
    download_coin_month,
    expected_minutes,
    is_leveraged_token,
    map_futures_symbol,
    month_bounds_ms,
    month_gap_report,
    parse_kline_csv,
    parse_kline_zip,
    plan_from_mapping,
    read_parquet,
    round_training_counts,
    scan_open_times,
    spot_candidates,
    verify_checksum,
    write_parquet,
    ym_range,
)

SEALED_MS = 1735689600000  # 2025-01-01T00:00:00Z
HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_base_asset_volume,taker_buy_quote_asset_volume,ignore"
)


def _csv_bytes(rows: list[list], *, header: bool = True, spot_header: bool = True) -> bytes:
    lines = []
    if header:
        lines.append(HEADER if spot_header else
                     "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                     "taker_buy_volume,taker_buy_quote_volume,ignore")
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
    assert months[0] == FIRST_SPOT_YM == "2017-08"
    assert months[-1] == LAST_SPOT_YM == "2024-12"
    assert len(months) == 89  # 2017-08..2024-12 inclusive
    with pytest.raises(SealedMonthError):
        ym_range("2024-12", "2025-01")
    with pytest.raises(SealedMonthError):
        ym_range("2017-07", "2017-08")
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
    assert expected_minutes("2024-02") == 29 * 1440
    assert expected_minutes("2023-02") == 28 * 1440
    assert expected_minutes("2017-08") == 31 * 1440


# ---------- symbol mapping / classification ----------

def test_spot_candidates_1000_stripped_first() -> None:
    assert spot_candidates("1000SHIBUSDT") == ("SHIBUSDT", "1000SHIBUSDT")
    assert spot_candidates("1000PEPEUSDT") == ("PEPEUSDT", "1000PEPEUSDT")
    assert spot_candidates("BTCUSDT") == ("BTCUSDT",)
    assert spot_candidates("1INCHUSDT") == ("1INCHUSDT",)  # leading 1 is not 1000*


def test_map_with_availability_prefers_stripped() -> None:
    avail = {"SHIBUSDT", "1000SHIBUSDT", "BTCUSDT", "PEPEUSDT"}
    m = map_futures_symbol("1000SHIBUSDT", avail)
    assert (m.spot_symbol, m.reason) == ("SHIBUSDT", "mapped_stripped_1000")
    m = map_futures_symbol("1000PEPEUSDT", avail)
    assert (m.spot_symbol, m.reason) == ("PEPEUSDT", "mapped_stripped_1000")
    m = map_futures_symbol("BTCUSDT", avail)
    assert (m.spot_symbol, m.reason) == ("BTCUSDT", "mapped_exact")
    m = map_futures_symbol("SOLUSDT", avail)
    assert m.spot_symbol is None and m.reason == "no_spot"


@pytest.mark.parametrize("sym,cls", [
    ("BTCUSDT", "keep"),
    ("ETHUSDT", "keep"),
    ("SHIBUSDT", "keep"),
    ("1000SHIBUSDT", "keep"),
    ("USDCUSDT", "stablecoin"),
    ("BUSDUSDT", "stablecoin"),
    ("FDUSDUSDT", "stablecoin"),
    ("BTCUPUSDT", "leveraged"),
    ("BTCDOWNUSDT", "leveraged"),
    ("ETHBULLUSDT", "leveraged"),
    ("BTCFDUSD", "non_usdt_quote"),
    ("ETHUSDC", "non_usdt_quote"),
])
def test_classify(sym: str, cls: str) -> None:
    assert classify_spot_symbol(sym) == cls


def test_leveraged_and_bad_symbols() -> None:
    assert is_leveraged_token("BTCUPUSDT")
    assert is_leveraged_token("SOLBEARUSDT")
    assert not is_leveraged_token("BTCUSDT")
    # regression: Jupiter (JUP) must not be read as a leveraged token
    assert not is_leveraged_token("JUPUSDT")
    assert classify_spot_symbol("JUPUSDT") == "keep"
    assert classify_spot_symbol("BTC_USDT") == "bad"
    assert classify_spot_symbol("") == "bad"
    m = map_futures_symbol("BTCUPUSDT", {"BTCUPUSDT"})
    assert m.reason == "leveraged" and m.spot_symbol is None


def test_build_mapping_excludes_stablecoins() -> None:
    fut = ["BTCUSDT", "1000SHIBUSDT", "USDCUSDT", "BTCUPUSDT"]
    df = build_mapping(fut, {"BTCUSDT", "SHIBUSDT", "USDCUSDT", "BTCUPUSDT"})
    got = dict(zip(df["futures_symbol"], zip(df["spot_symbol"], df["reason"])))
    assert got["BTCUSDT"][0] == "BTCUSDT"
    assert got["1000SHIBUSDT"][0] == "SHIBUSDT"
    assert got["USDCUSDT"][1] == "stablecoin" and pd.isna(got["USDCUSDT"][0])
    assert got["BTCUPUSDT"][1] == "leveraged"


def test_plan_from_mapping_filters_and_guards() -> None:
    mapping = build_mapping(["BTCUSDT", "USDCUSDT"], {"BTCUSDT", "USDCUSDT"})
    avail = {"BTCUSDT": ["2020-07", "2020-08"]}
    plans = plan_from_mapping(mapping, avail)
    assert [(p.spot_symbol, p.ym, p.futures_symbol) for p in plans] == [
        ("BTCUSDT", "2020-07", "BTCUSDT"), ("BTCUSDT", "2020-08", "BTCUSDT"),
    ]
    with pytest.raises(SealedMonthError):
        plan_from_mapping(mapping, {"BTCUSDT": ["2025-01"]})
    with pytest.raises(ValueError):
        plan_from_mapping(pd.DataFrame({"spot_symbol": ["BTCUSDT"]}), avail)


# ---------- parsing ----------

def test_parse_spot_header_and_futures_header_and_headerless() -> None:
    start, _ = month_bounds_ms("2017-08")
    rows = _minute_rows(start, 3)
    a = parse_kline_csv(_csv_bytes(rows, header=True, spot_header=True))
    b = parse_kline_csv(_csv_bytes(rows, header=True, spot_header=False))
    c = parse_kline_csv(_csv_bytes(rows, header=False))
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)
    assert list(a.columns) == ["open_time_ms", "open", "high", "low", "close", "volume",
                               "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"]
    assert a["open_time_ms"].tolist() == [start, start + 60_000, start + 120_000]
    assert a["trades"].dtype.kind == "i" and a["open"].dtype.kind == "f"


def test_parse_drops_sealed_rows() -> None:
    rows = _minute_rows(SEALED_MS - 120_000, 3)
    df = parse_kline_csv(_csv_bytes(rows))
    assert df["open_time_ms"].max() < SEALED_MS
    assert len(df) == 2


def test_parse_zip_and_checksum() -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 2)))
    assert len(parse_kline_zip(body)) == 2
    chk = f"{hashlib.sha256(body).hexdigest()}  X-1m-2020-07.zip\n".encode()
    assert verify_checksum(body, chk)
    assert not verify_checksum(body + b"x", chk)


def test_microsecond_epoch_normalised() -> None:
    start, _ = month_bounds_ms("2020-07")
    # microsecond epochs: open_time in us, 1-minute steps in us
    rows = []
    for i in range(2):
        t_us = (start + i * 60_000) * 1000
        rows.append([t_us, 100 + i, 101 + i, 99 + i, 100.5 + i, 1, t_us + 59_999_000, 1000, 5, 4, 400, 0])
    df = parse_kline_csv(_csv_bytes(rows))
    assert df["open_time_ms"].tolist() == [start, start + 60_000]


# ---------- hourly aggregation ----------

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
    panel.loc[panel["open_time_ms"] == start + 3_600_000, "close"] += 1.0
    m = compare_hourly(df, panel)
    assert m["in_both"].sum() == 3
    bad = m[m["open_time_ms"] == start + 3_600_000].iloc[0]
    assert not bool(bad["close_match"])
    good = m[m["open_time_ms"] == start].iloc[0]
    assert bool(good["close_match"]) and bool(good["trades_match"])


def test_month_gap_report_counts_missing() -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 44640, gap_at=100)))
    rep = month_gap_report(df, "2020-07")
    assert rep["n_rows"] == 44639
    assert rep["missing_inside_span"] == 1
    assert rep["n_missing_minutes"] == 1
    assert rep["max_gap_minutes"] == 2


# ---------- download (injected fetch, no network) ----------

def _fake_fetch(body: bytes):
    chk = f"{hashlib.sha256(body).hexdigest()}  f.zip\n".encode()

    def fetch(url: str):
        if "2025-01" in url or "2025-02" in url:
            raise AssertionError(f"sealed URL requested: {url}")
        if url.endswith(".CHECKSUM"):
            return chk, 200
        return body, 200

    return fetch


def test_download_writes_lossless_parquet_and_is_idempotent(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 44640)))
    plan = SpotCoinMonthPlan("BTCUSDT", "2020-07", "BTCUSDT")
    r1 = download_coin_month(plan, tmp_path, fetch=_fake_fetch(body))
    assert r1.status == "ok" and r1.n_rows == 44640 and r1.n_missing_minutes == 0
    dest = tmp_path / "BTCUSDT" / "BTCUSDT-1m-2020-07.parquet"
    df = read_parquet(dest)
    assert df["open"].iloc[0] == 100.0 and df["close"].iloc[-1] == 100.5 + 44639
    assert r1.parquet_bytes == dest.stat().st_size > 0
    r2 = download_coin_month(plan, tmp_path, fetch=_fake_fetch(b"garbage"))
    assert r2.status == "cached" and r2.n_rows == 44640


def test_download_404_is_reported_not_filled(tmp_path: Path) -> None:
    r = download_coin_month(
        SpotCoinMonthPlan("FOOUSDT", "2022-12", "FOOUSDT"), tmp_path,
        fetch=lambda u: (None, 404))
    assert r.status == "http_404" and r.n_rows == 0
    assert not list(tmp_path.rglob("*.parquet"))


def test_download_checksum_mismatch_rejected(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 10)))

    def fetch(url: str):
        if url.endswith(".CHECKSUM"):
            return b"0" * 64 + b"  f.zip\n", 200
        return body, 200

    r = download_coin_month(SpotCoinMonthPlan("BTCUSDT", "2020-07"), tmp_path, fetch=fetch)
    assert r.status == "checksum_mismatch"
    assert not list(tmp_path.rglob("*.parquet"))


def test_download_refuses_sealed_month_and_excluded_symbol(tmp_path: Path) -> None:
    with pytest.raises(SealedMonthError):
        download_coin_month(SpotCoinMonthPlan("BTCUSDT", "2025-01"), tmp_path,
                            fetch=lambda u: (b"", 200))
    with pytest.raises(ValueError, match="excluded"):
        download_coin_month(SpotCoinMonthPlan("USDCUSDT", "2020-07"), tmp_path,
                            fetch=lambda u: (b"", 200))
    with pytest.raises(ValueError, match="excluded"):
        download_coin_month(SpotCoinMonthPlan("BTCUPUSDT", "2020-07"), tmp_path,
                            fetch=lambda u: (b"", 200))


def test_write_read_roundtrip_lossless(tmp_path: Path) -> None:
    start, _ = month_bounds_ms("2020-07")
    df = parse_kline_csv(_csv_bytes(_minute_rows(start, 100)))
    p = tmp_path / "x.parquet"
    write_parquet(df, p)
    back = read_parquet(p)
    pd.testing.assert_frame_equal(df, back)
    assert back["open_time_ms"].max() < SEALED_MS


def test_coverage_table_shape() -> None:
    cov = coverage_table([DownloadResult("BTCUSDT", "2020-07", "ok", "BTCUSDT", 44640, 0, 100, 200, 1, 2)])
    assert list(cov.columns) == ["spot_symbol", "futures_symbol", "month", "status", "n_rows",
                                 "n_missing_minutes", "zip_bytes", "parquet_bytes", "first_ms", "last_ms"]
    assert cov.loc[0, "n_rows"] == 44640


# ---------- per-round training counts ----------

def test_round_training_counts_exact(tmp_path: Path) -> None:
    # Independent literals (NOT PHASE18_ROUNDS): DESIGN.md section 6 says
    # "2021-12-24'e kadar" train, 2022 test, i.e. 2021-12-25T00:00Z exclusive.
    tur1_cut, tur2_cut, tur3_cut = 1640390400000, 1671926400000, 1703462400000
    # One file spanning 2021-12-24T23:59 (tur1 cutoff 2021-12-25T00:00Z) etc.
    rows = []
    for ms in (tur1_cut - 60_000, tur1_cut,
               tur2_cut - 60_000, tur3_cut - 60_000):
        rows.append([ms, 1, 1, 1, 1, 1, ms + 59_999, 1, 1, 1, 1, 0])
    df = parse_kline_csv(_csv_bytes(rows))
    p = tmp_path / "BTCUSDT-1m-x.parquet"
    write_parquet(df, p)
    counts = round_training_counts([p])
    assert counts["tur1_test2022"] == 1  # only the minute before 2021-12-25
    assert counts["tur2_test2023"] == 3  # + cutoff row itself + 2022-12-24T23:59 row
    assert counts["tur3_test2024"] == 4
    by_cut = count_rows_before_cutoffs([p], [tur1_cut])
    assert by_cut[tur1_cut] == 1


def test_phase18_round_cutoffs_match_design_table() -> None:
    """Pin PHASE18_ROUNDS to DESIGN.md section 6 with independent literals.

    DESIGN: tur1 train "2021-12-24'e kadar", test 2022 -> exclusive cutoff
    2021-12-25T00:00Z = 1640390400000 (NOT 1639785600000 = 2021-12-18; the
    earlier 7-days-early tur1 value was the auditor's KRITIK finding).
    Tur2/tur3 follow the same rule (2022/2023-12-25T00:00Z exclusive).
    """
    assert PHASE18_ROUNDS == (
        ("tur1_test2022", 1640390400000),  # 2021-12-25T00:00:00Z
        ("tur2_test2023", 1671926400000),  # 2022-12-25T00:00:00Z
        ("tur3_test2024", 1703462400000),  # 2023-12-25T00:00:00Z
    )
    # Independent calendar cross-check (no PHASE18_ROUNDS reference).
    for ms, day in ((1640390400000, "2021-12-25"), (1671926400000, "2022-12-25"),
                    (1703462400000, "2023-12-25")):
        assert int(pd.Timestamp(day, tz="UTC").timestamp() * 1000) == ms
    # The 7-day gap before each test year must start exactly at the cutoff:
    # 2021-12-18T00:00Z (1639785600000) is NOT a round cutoff.
    assert 1639785600000 not in [c for _, c in PHASE18_ROUNDS]
    # Boundary behaviour at the corrected tur1 edge: 2021-12-18..24 rows ARE
    # training rows for tur1 (they were wrongly excluded before the fix).
    assert round_training_counts([]) == {
        "tur1_test2022": 0, "tur2_test2023": 0, "tur3_test2024": 0}


def test_real_v3_universe_mapping_if_present() -> None:
    """If the local v3 panel is present, mapping covers all 334 futures symbols."""
    root = Path(__file__).resolve().parents[1]
    uni_path = root / "data" / "panel_v3" / "monthly_universe.parquet"
    if not uni_path.exists():
        pytest.skip("v3 panel not in this checkout")
    uni = pd.read_parquet(uni_path, columns=["symbol", "month"])
    assert uni["month"].max() <= "2024-12"
    fut = sorted(uni["symbol"].unique())
    assert len(fut) == 334
    # Naming-rule mapping (availability=None): every v3 futures symbol is a
    # 'keep' USDT pair, so a candidate always exists and is never null.
    naming = build_mapping(fut, None)
    assert len(naming) == 334
    assert naming["spot_symbol"].notna().all()
    assert naming["reason"].value_counts().to_dict() == {
        "mapped_exact": 325, "mapped_stripped_1000": 9}
    assert int(naming["spot_symbol"].nunique()) == 334
    # Every 1000* futures symbol maps to the stripped spot name under the
    # pure naming rule (availability can only override this, see below).
    k1000 = naming[naming["futures_symbol"].str.startswith("1000")]
    assert len(k1000) == 9
    assert (k1000["spot_symbol"] == k1000["futures_symbol"].str[4:]).all()
    # No v3 futures symbol is itself a stablecoin/leveraged exclusion.
    for sym in fut:
        assert classify_spot_symbol(sym) == "keep", sym
    # Availability mapping (the production rule): a spot name is chosen only
    # when present on Vision. 1000SATSUSDT exists only unstripped, so it maps
    # exactly; 1000RATSUSDT has no spot pair at all -> no_spot.
    avail = set(naming["spot_symbol"])
    avail.discard("SATSUSDT")   # only 1000SATSUSDT is on Vision
    avail.discard("RATSUSDT")   # neither form is on Vision
    avail.add("1000SATSUSDT")
    prod = build_mapping(fut, avail)
    by_fut = dict(zip(prod["futures_symbol"], zip(prod["spot_symbol"], prod["reason"])))
    assert by_fut["1000SATSUSDT"] == ("1000SATSUSDT", "mapped_exact")
    assert by_fut["1000RATSUSDT"][1] == "no_spot"
    assert pd.isna(by_fut["1000RATSUSDT"][0])
    for sym in ("1000SHIBUSDT", "1000PEPEUSDT", "BTCUSDT"):
        assert by_fut[sym][0] is not None and by_fut[sym][1] != "no_spot"


# ---------- auditor notes: verify-only never fetches; one-pass scan ----------

def test_verify_only_reports_missing_without_any_fetch(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str):
        calls.append(url)
        raise AssertionError("verify-only must not touch the network")

    plan = SpotCoinMonthPlan("BTCUSDT", "2020-07", "BTCUSDT")
    missing = download_coin_month(plan, tmp_path, fetch=fetch, fetch_missing=False)
    assert missing.status == "missing" and missing.n_rows == 0
    assert missing.n_missing_minutes == expected_minutes("2020-07")
    assert not calls and not list(tmp_path.rglob("*.parquet"))
    # An existing file is read back and counted as 'cached', still no fetch.
    start, _ = month_bounds_ms("2020-07")
    body = _zip(_csv_bytes(_minute_rows(start, 10)))
    ok = download_coin_month(plan, tmp_path, fetch=_fake_fetch(body))
    assert ok.status == "ok" and ok.n_rows == 10
    cached = download_coin_month(plan, tmp_path, fetch=fetch, fetch_missing=False)
    assert cached.status == "cached" and cached.n_rows == 10
    assert not calls


def test_scan_open_times_one_pass_total_and_cutoffs(tmp_path: Path) -> None:
    tur1_cut, tur2_cut, tur3_cut = 1640390400000, 1671926400000, 1703462400000
    rows = [[ms, 1, 1, 1, 1, 1, ms + 59_999, 1, 1, 1, 1, 0]
            for ms in (tur1_cut - 60_000, tur1_cut, tur2_cut - 60_000, tur3_cut - 60_000)]
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    write_parquet(parse_kline_csv(_csv_bytes(rows)), p1)
    write_parquet(parse_kline_csv(_csv_bytes(rows[:2])), p2)
    scan = scan_open_times([p1, p2])
    assert scan["n_files"] == 2
    assert scan["n_rows_total"] == 6
    assert scan["counts"] == {tur1_cut: 2, tur2_cut: 5, tur3_cut: 6}
    # The cutoff counts and the row total come from the same files.
    assert scan["counts"] == count_rows_before_cutoffs([p1, p2])
    assert round_training_counts([p1, p2]) == {
        "tur1_test2022": 2, "tur2_test2023": 5, "tur3_test2024": 6}


# ---------- committed full-run coverage summary (issue #4) ----------

ROOT = Path(__file__).resolve().parents[1]
PHASE18 = ROOT / "research" / "phase18"
TOTAL_CANDLES = 554_377_192
ROUNDS = {"tur1_test2022": 160_057_424, "tur2_test2023": 274_266_839,
          "tur3_test2024": 402_656_632}


def _committed_summary() -> dict:
    import json

    return json.loads((PHASE18 / "spot_1m_summary.json").read_text(encoding="utf-8"))


def test_committed_spot_1m_coverage_matches_summary_and_seal() -> None:
    s = _committed_summary()
    cov = pd.read_csv(PHASE18 / "spot_1m_coverage.csv.gz", dtype={"month": str})
    assert len(cov) == 12_824 == s["totals"]["coin_months"]
    assert cov["spot_symbol"].nunique() == 316 == s["totals"]["spot_symbols"]
    assert (cov["status"] == "cached").all()
    assert int(cov["n_rows"].sum()) == TOTAL_CANDLES == s["totals"]["candles"]
    assert int(cov["n_rows"].sum() + cov["n_missing_minutes"].sum()) == 562_511_520
    assert int(cov["parquet_bytes"].sum()) == 18_188_554_273 == s["totals"]["parquet_bytes"]
    assert cov["month"].min() == "2017-08" and cov["month"].max() == "2024-12"
    assert cov["month"].nunique() == 89 == s["period"]["n_months"]
    assert not cov.duplicated(["spot_symbol", "month"]).any()
    # Seal: nothing at or after 2025-01-01 was stored or counted.
    assert int(cov["last_ms"].max()) == 1_735_689_540_000 == s["seal"]["max_open_time_ms"]
    assert int(cov["last_ms"].max()) < SEALED_MS
    assert cov["month"].max() < "2025-01"
    assert int(cov["first_ms"].min()) == 1_502_942_400_000  # 2017-08-17T04:00Z
    assert s["seal"]["sealed_rows"] == 0 and s["seal"]["cutoff_ms"] == SEALED_MS
    # Per-round training candles are part of the same table: monotonic, inside
    # the before/through month bounds, and the December fraction is ~24/31.
    rounds = s["rounds"]["training_candles"]
    assert rounds == ROUNDS
    assert rounds["tur1_test2022"] < rounds["tur2_test2023"] < rounds["tur3_test2024"] < TOTAL_CANDLES
    for name, cutoff in s["rounds"]["cutoffs_ms"].items():
        ym = pd.Timestamp(cutoff, unit="ms", tz="UTC").strftime("%Y-%m")
        before = int(cov.loc[cov["month"] < ym, "n_rows"].sum())
        through = int(cov.loc[cov["month"] <= ym, "n_rows"].sum())
        assert before < rounds[name] <= through
        assert 0.70 < (rounds[name] - before) / (through - before) < 0.85
    # Summary tables add up to the same totals.
    bm = pd.read_csv(PHASE18 / "spot_1m_coverage_by_month.csv", dtype={"month": str})
    by = pd.read_csv(PHASE18 / "spot_1m_coverage_by_year.csv", dtype={"year": str})
    bs = pd.read_csv(PHASE18 / "spot_1m_coverage_by_symbol.csv")
    assert len(bm) == 89 and int(bm["candles"].sum()) == TOTAL_CANDLES
    assert int(bm["coin_months"].sum()) == 12_824
    assert len(by) == 8 and int(by["candles"].sum()) == TOTAL_CANDLES
    assert len(bs) == 316 and int(bs["candles"].sum()) == TOTAL_CANDLES
    assert {r["year"]: r["candles"] for r in s["by_year"]} == dict(zip(by["year"], by["candles"]))


def test_committed_spot_1m_mapping_matches_code() -> None:
    s = _committed_summary()
    mp = pd.read_csv(PHASE18 / "spot_1m_mapping.csv")
    assert len(mp) == 334 == s["totals"]["futures_symbols"]
    assert mp["reason"].value_counts().to_dict() == {
        "mapped_exact": 309, "mapped_stripped_1000": 7, "no_spot": 18}
    covered = set(pd.read_csv(PHASE18 / "spot_1m_coverage.csv.gz", usecols=["spot_symbol"])["spot_symbol"])
    assert len(covered) == 316
    assert set(mp["spot_symbol"].dropna()) == covered
    assert all(classify_spot_symbol(sym) == "keep" for sym in covered)
    assert s["mapping"]["no_spot_symbols"] == sorted(
        mp.loc[mp["reason"] == "no_spot", "futures_symbol"].tolist())
    stripped = mp[mp["reason"] == "mapped_stripped_1000"]
    assert sorted(stripped["futures_symbol"]) == sorted(
        ["1000BONKUSDT", "1000BTTCUSDT", "1000FLOKIUSDT", "1000LUNCUSDT",
         "1000PEPEUSDT", "1000SHIBUSDT", "1000XECUSDT"])
    assert all(f.startswith("1000") and f[4:] == sp
               for f, sp in zip(stripped["futures_symbol"], stripped["spot_symbol"]))
    one = stripped[stripped["futures_symbol"] == "1000SHIBUSDT"].iloc[0]
    assert one["spot_symbol"] == "SHIBUSDT"
    # The code reproduces the committed mapping from the covered spot names.
    uni = ROOT / "data" / "panel_v3" / "monthly_universe.parquet"
    if uni.exists():
        fut = sorted(pd.read_parquet(uni, columns=["symbol"])["symbol"].astype(str).unique())
        again = build_mapping(fut, covered)
        merged = again.merge(mp, on="futures_symbol", suffixes=("_code", "_committed"),
                             how="outer", indicator=True)
        assert (merged["_merge"] == "both").all()
        assert (merged["spot_symbol_code"].fillna("") ==
                merged["spot_symbol_committed"].fillna("")).all()
        assert (merged["reason_code"] == merged["reason_committed"]).all()
