"""Tests for Phase-18 issue #6: daily internet data (sentiment / stablecoin /
on-chain / attention / macro) with event-time vs publication-time separation,
first-vintage rule, license gate and the 2025-01-01 seal.

Offline by default: every network call is injected as ``fetch``.  The
committed source/measured tables under ``research/phase18/`` are always
tested.  A few tests read the local measured store
(``/home/quant/data/phase18_internet``) and skip with a visible reason when
it is absent.

Acceptance items (issue #6):
  * source / start / lag / license table;
  * a record published after the decision instant cannot enter the model
    (``visible_at`` / ``align_daily`` tests);
  * seal: 2025-01-01+ is never requested, read or returned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trade.data import internet_daily as itd
from trade.data.internet_daily import (
    DAILY_COLUMNS,
    DAY_MS,
    FRED_SERIES,
    LAG_ONE_DAY_MS,
    LAG_SEVEN_DAYS_MS,
    SEALED_CUTOFF_MS,
    SOURCES,
    InternetDataError,
    SealedDateError,
)

REPO = Path(__file__).resolve().parents[1]
PHASE18 = REPO / "research" / "phase18"
SOURCE_CSV = PHASE18 / "internet_sources.csv"
MEASURED_CSV = PHASE18 / "internet_measured.csv"
STORE = Path("/home/quant/data/phase18_internet")


def _fetch_ok(body: bytes, code: int = 200):
    def _f(url: str) -> tuple[bytes | None, int]:
        return body, code

    return _f


def _fng_json(rows: list[tuple[str, str]]) -> bytes:
    # rows: (timestamp US MM/DD/YYYY, value)
    payload = {
        "name": "Fear and Greed Index",
        "data": [
            {"value": v, "value_classification": "X", "timestamp": t} for t, v in rows
        ],
        "metadata": {"error": None},
    }
    return json.dumps(payload).encode()


FNG_BODY = _fng_json(
    [
        ("01/01/2024", "28"),
        ("01/02/2024", "30"),
        ("01/03/2024", "33"),
        ("12/31/2024", "73"),
        ("01/01/2025", "80"),  # sealed — must be dropped everywhere
        ("01/02/2025", "81"),  # sealed
    ]
)

WIKI_BODY = json.dumps(
    {
        "items": [
            {"project": "en.wikipedia", "article": "Bitcoin", "granularity": "daily",
             "timestamp": "2024120100", "access": "all-access", "agent": "all-agents", "views": 10402},
            {"project": "en.wikipedia", "article": "Bitcoin", "granularity": "daily",
             "timestamp": "2024120200", "access": "all-access", "agent": "all-agents", "views": 13103},
            {"project": "en.wikipedia", "article": "Bitcoin", "granularity": "daily",
             "timestamp": "2025010100", "access": "all-access", "agent": "all-agents", "views": 99999},
        ]
    }
).encode()

FRED_BODY = b"observation_date,DGS10\n2024-12-30,4.55\n2024-12-31,4.58\n2025-01-02,4.60\n"
FRED_BLANK = b"observation_date,DGS10\n2024-12-25,\n2024-12-26,4.58\n"
CPI_BODY = b"observation_date,CPIAUCSL\n2024-11-01,316.528\n2024-12-01,317.604\n"
ALFRED_CPI = b"observation_date,CPIAUCSL_20241231\n2024-11-01,316.528\n"


# ---------------------------------------------------------------------------
# 1. Source table: source, start, lag, license (+ gate)
# ---------------------------------------------------------------------------


def test_source_table_has_all_five_families() -> None:
    tab = itd.source_table()
    assert set(tab["family"]) == {"sentiment", "stablecoin", "onchain", "attention", "macro"}
    assert set(tab["source"]) == set(SOURCES)
    for _, r in tab.iterrows():
        assert r["start"] <= "2024-12-31"
        assert int(r["lag_ms"]) >= DAY_MS  # at least one day when release unknown
        assert str(r["license"]).strip()
        assert str(r["license_url"]).startswith("https://")


def test_committed_source_table_matches_registry() -> None:
    assert SOURCE_CSV.exists(), "internet_sources.csv missing"
    tab = pd.read_csv(SOURCE_CSV, dtype=str, keep_default_na=False)
    reg = itd.source_table().astype(str)
    assert list(tab.columns) == list(reg.columns)
    assert len(tab) == len(reg)
    # Compare on the stable key columns (exact license text may wrap).
    for col in ["source", "family", "start", "lag_ms", "lag_days", "commercial_use", "model_allowed"]:
        assert tab[col].tolist() == reg[col].tolist(), col
    assert tab["license_url"].str.startswith("https://").all()


def test_license_gate_allows_only_cleared_sources() -> None:
    assert itd.assert_model_allowed("fear_greed").key == "fear_greed"
    assert itd.assert_model_allowed("wikipedia_attention").key == "wikipedia_attention"
    assert itd.assert_model_allowed("fred_macro").key == "fred_macro"
    for blocked, why in [
        ("defillama_stablecoins", "prohibited"),
        ("coinmetrics_onchain", "prohibited"),
        ("blockchain_onchain", "ambiguous"),
    ]:
        with pytest.raises(InternetDataError, match=why):
            itd.assert_model_allowed(blocked)
        assert SOURCES[blocked].model_allowed is False


def test_coinmetrics_is_cc_by_nc_and_model_blocked() -> None:
    spec = SOURCES["coinmetrics_onchain"]
    assert "BY-NC" in spec.license_name
    assert spec.commercial_use == "prohibited"
    assert spec.model_allowed is False


def test_fred_series_registry() -> None:
    assert set(FRED_SERIES) == {"DGS10", "T10Y2Y", "VIXCLS", "CPIAUCSL", "UNRATE"}
    assert FRED_SERIES["CPIAUCSL"]["revised"] is True
    assert FRED_SERIES["UNRATE"]["revised"] is True
    assert FRED_SERIES["DGS10"]["revised"] is False
    assert itd.source_table().set_index("source").loc["fred_macro", "model_allowed"] in (True, "True")


# ---------------------------------------------------------------------------
# 2. Seal: 2025-01-01+ never requested / read / returned
# ---------------------------------------------------------------------------


def test_window_refuses_sealed_endpoints_before_url() -> None:
    called: list[str] = []

    def spy(url: str) -> tuple[bytes | None, int]:
        called.append(url)
        return b"", 200

    with pytest.raises(SealedDateError):
        itd.fear_greed_url("2024-12-01", "2025-01-01")
    with pytest.raises(SealedDateError):
        itd.wikipedia_url("Bitcoin", "2024-12-01", "2025-01-31")
    with pytest.raises(SealedDateError):
        itd.fred_url("DGS10", "2024-12-01", "2025-01-01")
    with pytest.raises(SealedDateError):
        itd.fred_url("CPIAUCSL", "2024-01-01", "2024-12-31", vintage_date="2025-01-15")
    with pytest.raises(SealedDateError):
        itd.coinmetrics_url("btc", "AdrActCnt", "2025-01-01", "2025-01-31")
    # Nothing was fetched at all.
    assert called == []


@pytest.mark.parametrize(
    "bad", ["2025-01-01", "2025-12-31", "2026-06-01"]
)
def test_assert_date_allowed_refuses_sealed(bad: str) -> None:
    with pytest.raises(SealedDateError):
        itd.assert_date_allowed(bad)
    assert itd.assert_date_allowed("2024-12-31") == "2024-12-31"


def test_parsers_drop_sealed_rows() -> None:
    fng = itd.parse_fear_greed(FNG_BODY)
    assert fng["date"].max() == "2024-12-31"
    assert int(fng["event_ms"].max()) < SEALED_CUTOFF_MS
    wiki = itd.parse_wikipedia(WIKI_BODY, "Bitcoin")
    assert wiki["date"].tolist() == ["2024-12-01", "2024-12-02"]
    fred = itd.parse_fred_csv(FRED_BODY, "DGS10")
    assert fred["date"].tolist() == ["2024-12-30", "2024-12-31"]
    cm = itd.parse_coinmetrics(
        json.dumps({"data": [
            {"asset": "btc", "time": "2024-12-31T00:00:00.000000000Z", "AdrActCnt": "1"},
            {"asset": "btc", "time": "2025-01-01T00:00:00.000000000Z", "AdrActCnt": "2"},
        ]}).encode()
    )
    assert cm["date"].tolist() == ["2024-12-31"]


def test_download_refuses_sealed_window_before_any_fetch(tmp_path: Path) -> None:
    called: list[str] = []

    def spy(url: str) -> tuple[bytes | None, int]:
        called.append(url)
        return b"", 200

    with pytest.raises(SealedDateError):
        itd.download_wikipedia("Bitcoin", tmp_path, "2024-12-01", "2025-01-02", fetch=spy)
    with pytest.raises(SealedDateError):
        itd.download_fred_series("DGS10", tmp_path, "2025-01-01", "2025-01-31", fetch=spy)
    with pytest.raises(SealedDateError):
        itd.download_fear_greed(tmp_path, "2025-01-01", "2025-01-31", fetch=spy)
    assert called == []


def test_align_daily_refuses_sealed_grid() -> None:
    frame = itd.make_daily_frame("fear_greed", "fear_greed_value", itd.parse_fear_greed(FNG_BODY))
    # A grid end beyond the seal (2025-01-02) is refused.  (End exactly at
    # the 2025-01-01 cutoff is the legal exclusive bound: the last grid day
    # is then 2024-12-31 of pre-seal data.)
    end = itd.date_ms("2024-12-31") + 2 * DAY_MS  # 2025-01-02T00:00Z
    with pytest.raises(SealedDateError):
        itd.align_daily(frame, itd.date_ms("2024-12-30"), end, source_key="fear_greed")


# ---------------------------------------------------------------------------
# 3. Event time != publication time; post-decision records cannot enter
# ---------------------------------------------------------------------------


def test_daily_frame_separates_event_and_available() -> None:
    parsed = itd.parse_fear_greed(_fng_json([("01/01/2024", "28"), ("01/02/2024", "30")]))
    daily = itd.make_daily_frame("fear_greed", "fear_greed_value", parsed)
    assert list(daily.columns) == list(DAILY_COLUMNS)
    ev = daily["event_ms"].to_numpy()
    av = daily["available_ms"].to_numpy()
    assert (av - ev == LAG_ONE_DAY_MS).all()
    assert daily["event_ms"].iloc[0] == itd.date_ms("2024-01-01")
    assert daily["available_ms"].iloc[0] == itd.date_ms("2024-01-02")
    # Lag cannot be weakened below the registry minimum.
    with pytest.raises(InternetDataError, match="below the registry minimum"):
        itd.make_daily_frame("fear_greed", "fear_greed_value", parsed, lag_ms=0)
    with pytest.raises(InternetDataError, match="below the registry minimum"):
        itd.make_daily_frame("fear_greed", "fear_greed_value", parsed, lag_ms=DAY_MS - 1)


def test_record_published_after_decision_cannot_enter() -> None:
    """Acceptance: a record available after decision t is invisible at t."""
    parsed = itd.parse_fear_greed(_fng_json([("01/01/2024", "28"), ("01/02/2024", "30"), ("01/03/2024", "33")]))
    daily = itd.make_daily_frame("fear_greed", "fear_greed_value", parsed)
    # Decision at 2024-01-02 00:00 UTC: only the 01-01 record (available 01-02) is in.
    t2 = itd.date_ms("2024-01-02")
    vis = itd.visible_at(daily, t2)
    assert vis["value"].tolist() == [28.0]
    # Decision at 2024-01-01 00:00: nothing yet (value never visible same-day).
    assert len(itd.visible_at(daily, itd.date_ms("2024-01-01"))) == 0
    # Decision at 2024-01-03: the 01-03 record (available 01-04) is still out.
    vis3 = itd.visible_at(daily, itd.date_ms("2024-01-03"))
    assert vis3["value"].tolist() == [28.0, 30.0]
    assert 33.0 not in vis3["value"].tolist()


def test_align_daily_value_never_visible_at_event_day() -> None:
    parsed = itd.parse_fear_greed(_fng_json([("01/01/2024", "28"), ("01/02/2024", "30")]))
    daily = itd.make_daily_frame("fear_greed", "fear_greed_value", parsed)
    g = itd.align_daily(daily, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"), source_key="fear_greed")
    by_ts = g.set_index("ts_ms")
    # 01-01: the 01-01 record is not yet published -> missing, not 28.
    r1 = by_ts.loc[itd.date_ms("2024-01-01")]
    assert bool(r1["missing"]) is True and np.isnan(float(r1["value"]))
    # 01-02: the 01-01 record (28) is the latest available; 01-02's 30 is not yet.
    r2 = by_ts.loc[itd.date_ms("2024-01-02")]
    assert float(r2["value"]) == 28.0 and float(r2["event_ms"]) == itd.date_ms("2024-01-01")
    # 01-03: now 30 (event 01-02) shows.
    r3 = by_ts.loc[itd.date_ms("2024-01-03")]
    assert float(r3["value"]) == 30.0


def test_align_daily_rejects_weakened_lag_and_bad_rows() -> None:
    parsed = itd.parse_fear_greed(_fng_json([("01/01/2024", "28")]))
    daily = itd.make_daily_frame("fear_greed", "fear_greed_value", parsed)
    with pytest.raises(InternetDataError, match="cannot be weakened"):
        itd.align_daily(daily, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-03"),
                        source_key="fear_greed", lag_ms=0)
    # A hand-built frame that violates the minimum lag is refused.
    bad = daily.copy()
    bad.loc[0, "available_ms"] = bad.loc[0, "event_ms"]  # zero lag
    with pytest.raises(InternetDataError, match="minimum publication lag"):
        itd.align_daily(bad, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-03"), source_key="fear_greed")


def test_macro_lag_is_seven_days() -> None:
    parsed = itd.parse_fred_csv(FRED_BODY, "DGS10")
    daily = itd.make_daily_frame("fred_macro", "macro_dgs10", parsed)
    assert (daily["available_ms"] - daily["event_ms"] == LAG_SEVEN_DAYS_MS).all()
    ev = itd.date_ms("2024-12-30")
    assert len(itd.visible_at(daily, ev)) == 0  # not visible on its own day
    # ev+1d = 2024-12-31 is the last legal decision instant; ev+6d and
    # ev+7d fall in the sealed period and visible_at must refuse them, so
    # the "becomes visible after exactly 7 days" step is probed at a
    # pre-seal event below instead of by reading a sealed date.
    assert len(itd.visible_at(daily, itd.date_ms("2024-12-31"))) == 0
    with pytest.raises(SealedDateError):
        itd.visible_at(daily, ev + 6 * DAY_MS)
    with pytest.raises(SealedDateError):
        itd.visible_at(daily, ev + 7 * DAY_MS)
    # First-visibility step, away from the seal: a 2024-01-02 event is
    # invisible at +6d and visible at +7d.
    parsed2 = itd.parse_fred_csv(b"observation_date,DGS10\n2024-01-02,4.50\n", "DGS10")
    daily2 = itd.make_daily_frame("fred_macro", "macro_dgs10", parsed2)
    ev2 = itd.date_ms("2024-01-02")
    assert len(itd.visible_at(daily2, ev2 + 6 * DAY_MS)) == 0
    vis = itd.visible_at(daily2, ev2 + 7 * DAY_MS)
    assert len(vis) == 1 and float(vis["value"].iloc[0]) == 4.50


# ---------------------------------------------------------------------------
# 4. First vintage only (ALFRED); revised series refuse current values
# ---------------------------------------------------------------------------


def test_revised_fred_requires_vintage() -> None:
    with pytest.raises(InternetDataError, match="revised"):
        itd.fred_url("CPIAUCSL", "2024-01-01", "2024-12-31")
    url = itd.fred_url("CPIAUCSL", "2024-01-01", "2024-12-31", vintage_date="2024-12-31")
    assert url.startswith("https://alfred.stlouisfed.org/")
    assert "vintage_date=2024-12-31" in url
    # Unrevised market series may use the plain FRED host.
    assert itd.fred_url("DGS10", "2024-01-01", "2024-12-31").startswith("https://fred.stlouisfed.org/")


def test_download_revised_fred_without_vintage_refused(tmp_path: Path) -> None:
    called: list[str] = []

    def spy(url: str) -> tuple[bytes | None, int]:
        called.append(url)
        return CPI_BODY, 200

    with pytest.raises(InternetDataError, match="vintage"):
        itd.download_fred_series("CPIAUCSL", tmp_path, "2024-11-01", "2024-12-31", fetch=spy)
    assert called == []
    info = itd.download_fred_series(
        "CPIAUCSL", tmp_path, "2024-11-01", "2024-12-31",
        vintage_date="2024-12-31", fetch=_fetch_ok(ALFRED_CPI),
    )
    assert info["vintage_date"] == "2024-12-31" and info["n_rows"] == 1


def test_require_first_vintage_gate() -> None:
    # Revised macro series: only the ALFRED first-vintage claim passes.
    itd.require_first_vintage(
        "fred_macro", "CPIAUCSL",
        vintage_kind="alfred_first_vintage", vintage_date="2024-12-31",
    )
    itd.require_first_vintage(
        "fred_macro", "UNRATE",
        vintage_kind="alfred_first_vintage", vintage_date="2024-06-30",
    )
    with pytest.raises(InternetDataError, match="revised"):
        itd.require_first_vintage("fred_macro", "CPIAUCSL")
    with pytest.raises(InternetDataError, match="revised"):
        itd.require_first_vintage("fred_macro", "CPIAUCSL", vintage_date="2024-12-31")
    with pytest.raises(InternetDataError, match="revised"):
        itd.require_first_vintage("fred_macro", "CPIAUCSL", vintage_kind="current")
    with pytest.raises(SealedDateError):
        itd.require_first_vintage(
            "fred_macro", "CPIAUCSL",
            vintage_kind="alfred_first_vintage", vintage_date="2025-01-15",
        )
    # Unrevised market series: no vintage claim at all.
    itd.require_first_vintage("fred_macro", "DGS10")
    itd.require_first_vintage("fred_macro", "VIXCLS", vintage_kind="unrevised")
    with pytest.raises(InternetDataError, match="unrevised"):
        itd.require_first_vintage("fred_macro", "DGS10", vintage_kind="alfred_first_vintage")
    with pytest.raises(InternetDataError, match="unrevised"):
        itd.require_first_vintage("fred_macro", "DGS10", vintage_date="2024-12-31")
    # Unrevised daily counts: same rule.
    itd.require_first_vintage("fear_greed", "fear_greed_value")
    itd.require_first_vintage("wikipedia_attention", "attention_pageviews")
    with pytest.raises(InternetDataError, match="unrevised"):
        itd.require_first_vintage("fear_greed", "fear_greed_value", vintage_kind="alfred_first_vintage")
    # License-blocked sources can never pass the vintage gate either.
    for blocked in ("defillama_stablecoins", "coinmetrics_onchain", "blockchain_onchain"):
        with pytest.raises(InternetDataError):
            itd.require_first_vintage(blocked, "anything")


def test_fear_greed_url_is_full_history_and_seal_validated() -> None:
    # The API has no date range: limit counts back from "now", so a 2024
    # window is only obtainable from the full history; the parser drops
    # every post-2024 row.  The builder must still refuse sealed windows.
    url = itd.fear_greed_url("2024-01-01", "2024-12-31")
    assert "limit=0" in url
    assert "2025" not in url
    with pytest.raises(SealedDateError):
        itd.fear_greed_url("2024-01-01", "2025-01-01")


def test_event_columns_map_to_k2_event_names() -> None:
    from trade.signals.k2_100m import EVENT_FEATURE_NAMES

    assert set(itd.EVENT_COLUMNS) <= set(EVENT_FEATURE_NAMES)
    assert itd.EVENT_COLUMNS == ("onchain_flow", "stablecoin_supply_change", "macro_surprise", "attention")


def test_download_coinmetrics_follows_pages(tmp_path: Path) -> None:
    calls: list[str] = []

    def page(rows: list[tuple[str, str]], nxt: str | None) -> bytes:
        payload: dict[str, Any] = {
            "data": [{"asset": "btc", "time": t, "AdrActCnt": v} for t, v in rows],
        }
        if nxt:
            payload["next_page_url"] = nxt
        return json.dumps(payload).encode()

    p1 = page([("2024-12-31T00:00:00.000000000Z", "3"), ("2024-12-30T00:00:00.000000000Z", "2")], "https://next/page2")
    p2 = page([("2024-12-29T00:00:00.000000000Z", "1")], None)

    def fetch(url: str) -> tuple[bytes | None, int]:
        calls.append(url)
        if url == "https://next/page2":
            return p2, 200
        assert "start_time=2024-12-29" in url and "end_time=2024-12-31" in url
        return p1, 200

    info = itd.download_coinmetrics("btc", "AdrActCnt", tmp_path, "2024-12-29", "2024-12-31", fetch=fetch)
    assert info["n_rows"] == 3 and info["pages"] == 2
    assert info["first_event"] == "2024-12-29" and info["last_event"] == "2024-12-31"
    assert calls[1] == "https://next/page2"
    # Recorded source: never model data.
    assert info["model_allowed"] is False
    with pytest.raises(InternetDataError):
        itd.assert_model_allowed("coinmetrics_onchain")


def test_fred_blank_is_absent_never_zero() -> None:
    parsed = itd.parse_fred_csv(FRED_BLANK, "DGS10")
    assert parsed["date"].tolist() == ["2024-12-26"]
    assert parsed["value"].tolist() == [4.58]
    assert 0.0 not in parsed["value"].tolist()


def test_explicit_zero_stays_zero() -> None:
    parsed = itd.parse_fred_csv(b"observation_date,DGS10\n2024-12-26,0\n", "DGS10")
    assert parsed["value"].tolist() == [0.0]


# ---------------------------------------------------------------------------
# 5. Downloads (injected fetch): bounded, stored, cache reuse
# ---------------------------------------------------------------------------


def test_download_wikipedia_roundtrip(tmp_path: Path) -> None:
    info = itd.download_wikipedia(
        "Bitcoin", tmp_path, "2024-12-01", "2024-12-31", fetch=_fetch_ok(WIKI_BODY)
    )
    assert info["n_rows"] == 2
    assert info["first_event"] == "2024-12-01" and info["last_event"] == "2024-12-02"
    df = pd.read_parquet(tmp_path / "wikipedia_Bitcoin.parquet")
    assert list(df.columns) == list(DAILY_COLUMNS)
    assert (df["available_ms"] - df["event_ms"] == LAG_ONE_DAY_MS).all()

    def boom(url: str) -> tuple[bytes | None, int]:
        raise AssertionError("cache must not hit the network")

    again = itd.download_wikipedia("Bitcoin", tmp_path, "2024-12-01", "2024-12-31", fetch=boom)
    assert again["from_cache"] is True


def test_download_fear_greed_filters_to_window(tmp_path: Path) -> None:
    info = itd.download_fear_greed(tmp_path, "2024-01-01", "2024-01-03", fetch=_fetch_ok(FNG_BODY))
    assert info["n_rows"] == 3
    assert info["last_event"] == "2024-01-03"
    df = pd.read_parquet(tmp_path / "fear_greed.parquet")
    assert int(df["event_ms"].max()) < SEALED_CUTOFF_MS


def test_event_feature_frame_carries_only_supplied_series() -> None:
    p1 = itd.parse_fear_greed(_fng_json([("01/01/2024", "28")]))
    d1 = itd.make_daily_frame("fear_greed", "fear_greed_value", p1)
    g1 = itd.align_daily(d1, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"), source_key="fear_greed")
    ev = itd.event_feature_frame({"fear_greed_value": g1}, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"))
    assert list(ev.columns) == ["ts_ms", "fear_greed_value"]
    assert np.isnan(ev["fear_greed_value"].iloc[0])
    assert float(ev["fear_greed_value"].iloc[1]) == 28.0


def test_align_and_assemble_refuse_blocked_sources() -> None:
    """Review round 1 #3: the licence gate must hold at assembly, not
    only when a caller remembers to call assert_model_allowed."""
    # A stored-shape frame for each blocked source (as make_daily_frame
    # builds from the recorded downloads) must never align into the model.
    blocked_rows = [
        ("defillama_stablecoins", "stablecoin_supply_total",
         pd.DataFrame({"date": ["2024-01-01"],
                       "event_ms": [itd.date_ms("2024-01-01")],
                       "value": [123.0]})),
        ("coinmetrics_onchain", "onchain_adractcnt",
         pd.DataFrame({"date": ["2024-01-01"],
                       "event_ms": [itd.date_ms("2024-01-01")],
                       "value": [456.0]})),
    ]
    for key, series, parsed in blocked_rows:
        daily = itd.make_daily_frame(key, series, parsed)
        with pytest.raises(InternetDataError):
            itd.align_daily(daily, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"),
                            source_key=key)
    # Blockchain.com is blocked likewise; no downloader ships for it, but
    # a hand-built frame under its registered series name is refused too
    # (source_key gate fires before any row is inspected).
    with pytest.raises(InternetDataError):
        itd.align_daily(pd.DataFrame(columns=itd.DAILY_COLUMNS),
                        itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"),
                        source_key="blockchain_onchain")
    # Mislabelling: an allowed source_key must not launder a blocked frame.
    cm = itd.make_daily_frame("coinmetrics_onchain", "onchain_adractcnt", blocked_rows[1][2])
    with pytest.raises(InternetDataError, match="mislabelling|labelled"):
        itd.align_daily(cm, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"),
                        source_key="fear_greed")
    # The allowed path still works end to end.
    p1 = itd.parse_fear_greed(_fng_json([("01/01/2024", "28")]))
    d1 = itd.make_daily_frame("fear_greed", "fear_greed_value", p1)
    g1 = itd.align_daily(d1, itd.date_ms("2024-01-01"), itd.date_ms("2024-01-04"),
                         source_key="fear_greed")
    assert float(g1["value"].iloc[1]) == 28.0
    # Assembly: a hand-built aligned frame under a blocked series name is
    # refused at event_feature_frame, even though align_daily never saw it.
    fake = pd.DataFrame({
        "ts_ms": [itd.date_ms("2024-01-01"), itd.date_ms("2024-01-02")],
        "event_ms": [-1, itd.date_ms("2024-01-01")],
        "available_ms": [-1, itd.date_ms("2024-01-02")],
        "value": [np.nan, 123.0],
        "present": [False, True],
        "missing": [True, False],
    })
    for blocked_series in ("stablecoin_supply_total", "onchain_adractcnt",
                           "onchain_tx_value_adj", "onchain_tx_count", "totally_unknown"):
        with pytest.raises(InternetDataError):
            itd.event_feature_frame({blocked_series: fake},
                                    itd.date_ms("2024-01-01"), itd.date_ms("2024-01-03"))
    # Registry mapping itself: allowed series resolve, blocked do not.
    assert itd.source_for_model_series("fear_greed_value") == "fear_greed"
    assert itd.source_for_model_series("attention_pageviews") == "wikipedia_attention"
    assert itd.source_for_model_series("macro_cpi") == "fred_macro"
    for blocked_series in ("stablecoin_supply_total", "onchain_tx_count"):
        with pytest.raises(InternetDataError):
            itd.source_for_model_series(blocked_series)


def test_defillama_branch_validates_window_before_fetch(tmp_path: Path) -> None:
    """The downloader script's defillama branch must refuse a sealed
    window *before* the fetch (defillama_url takes no dates).  The branch
    reads ``assert_window_allowed`` ahead of ``fetch_bytes`` in source and
    refuses a sealed window at runtime, before touching the network or
    the cache.  (No network: the fetch is a spy that must stay silent.)"""
    script = (REPO / "scripts" / "download_internet_daily.py").read_text(encoding="utf-8")
    branch = script.index('if kind == "defillama"')
    validate_at = script.index("assert_window_allowed", branch)
    fetch_at = script.index("fetch_bytes(itd.defillama_url())", branch)
    assert validate_at < fetch_at, "defillama window must be validated before the fetch"
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "download_internet_daily_probe", REPO / "scripts" / "download_internet_daily.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sealed_exe = mod.__dict__["run_one"]
    mod.STORE = tmp_path  # point the store at a tmp dir (no cache files there)

    called: list[str] = []

    def spy(url: str):
        called.append(url)
        return b"{}", 200

    mod.itd.fetch_bytes = spy  # type: ignore[assignment]
    with pytest.raises(SealedDateError):
        sealed_exe({"kind": "defillama", "window": ("2024-12-01", "2025-01-01")}, False)
    assert called == []


# ---------------------------------------------------------------------------
# 6. Committed measured table + optional local store
# ---------------------------------------------------------------------------


def test_committed_measured_table_is_seal_clean() -> None:
    assert MEASURED_CSV.exists(), "internet_measured.csv missing"
    m = pd.read_csv(MEASURED_CSV, dtype={"source": str, "family": str})
    assert not m.empty
    assert set(m["family"]) <= {"sentiment", "stablecoin", "onchain", "attention", "macro"}
    for _, r in m.iterrows():
        assert r["n_rows"] >= 0
        if pd.notna(r.get("last_event")):
            assert str(r["last_event"]) <= "2024-12-31"
        if pd.notna(r.get("first_event")):
            assert str(r["first_event"]) <= "2024-12-31"
    # Every model-allowed measured series passed the license gate.
    for _, r in m[m["model_allowed"].astype(str).str.lower().isin(["true", "1"])].iterrows():
        itd.assert_model_allowed(str(r["source"]))


def test_local_store_rows_are_seal_clean_and_lagged() -> None:
    if not STORE.exists():
        pytest.skip(f"local measured store absent: {STORE}")
    parquets = sorted(STORE.glob("*.parquet"))
    assert parquets, f"no parquets in {STORE}"
    for p in parquets:
        df = pd.read_parquet(p)
        assert list(df.columns) == list(DAILY_COLUMNS), p.name
        assert int(df["event_ms"].max()) < SEALED_CUTOFF_MS
        assert int(df["available_ms"].min()) >= int(df["event_ms"].min()) + DAY_MS
        key = str(df["source"].iloc[0])
        if key in SOURCES and SOURCES[key].model_allowed:
            itd.assert_model_allowed(key)
        else:
            # Blocked sources must never be served as model input frames.
            assert SOURCES[key].model_allowed is False
