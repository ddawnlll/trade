"""Tests for Phase-18 issue #7: GDELT news pilot (one streamed month).

Offline by default: every synthetic GKG row is built in memory; the sealed
window is proven refused before any URL is built (a spy fetch is never
called).  The committed pilot summary (``gdelt_pilot_measured`` fields in
DATA_GDELT.md) is checked for seal cleanliness.  A couple of tests read the
Modal pilot store (``/home/quant/work/phase18_gdelt``) when present and
skip with a visible reason otherwise.

Acceptance items (issue #7):
  * full-download time/disk/money estimate (manifest-priced, measured
    throughput);
  * accuracy on 100 hand-checked matches (the audit in ``pilot_gdelt``);
  * a continue/drop recommendation; seal: 2025-01-01+ never requested.

Round 2 (review fixes): the audit rule credits only attribution to
the matched coin (``about_coin``), and the manifest parser is
suffix-driven with strict shape validation (``parse_manifest_lines``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research" / "phase18"))

from audit_gdelt_lib import audit, about_coin  # noqa: E402
from pilot_gdelt import parse_manifest_lines  # noqa: E402

from trade.data import gdelt_news as gdn
from trade.data.gdelt_news import (
    GKG_COLUMNS,
    InternetDataError,
    SealedDateError,
    build_alias_map,
    coverage_universe,
    gkg_url,
    iter_month_slots,
    match_line,
    parse_tone,
    slot_stamp,
)

PHASE18 = REPO / "research" / "phase18"
DATA_GDELT = PHASE18 / "DATA_GDELT.md"
MEASURED_JSON = PHASE18 / "gdelt_pilot_summary.json"
STORE = Path("/home/quant/work/phase18_gdelt")


def _row(url: str, title: str, orgs: str = "", names: str = "",
         tone: str = "1.0,2.0,1.0,0,0,0,100") -> dict[str, str]:
    f = {c: "" for c in GKG_COLUMNS}
    f["V2DocId"] = url
    f["V2SrcCmnName"] = "example.com"
    f["V21Date"] = "20241001000000"
    f["V15Tone"] = tone
    f["V2ExtrasXML"] = f"<PAGE_TITLE>{title}</PAGE_TITLE>"
    f["V2Orgs"] = orgs
    f["V21AllNames"] = names
    return f


@pytest.fixture(scope="module")
def aliases() -> dict[str, list[str]]:
    return build_alias_map(coverage_universe(), only_active_in="2024-10")


# ---------------------------------------------------------------------------
# Seal: 2025-01-01+ never requested / read
# ---------------------------------------------------------------------------


def test_slot_urls_refuse_sealed_stamps() -> None:
    with pytest.raises(SealedDateError):
        gkg_url("20250101000000")
    with pytest.raises(SealedDateError):
        gkg_url("20260101120000")
    assert gkg_url("20241231234500").endswith("20241231234500.gkg.csv.zip")


def test_iter_month_slots_refuses_sealed_window() -> None:
    with pytest.raises(SealedDateError):
        iter_month_slots("2024-12-01", "2025-01-01")
    with pytest.raises(SealedDateError):
        slot_stamp("2025-01-01")
    slots = iter_month_slots("2024-10-01", "2024-10-31")
    assert len(slots) == 31 * 96
    assert slots[0] == "20241001000000"
    assert slots[-1] == "20241031234500"


def test_bad_slot_stamp_rejected() -> None:
    with pytest.raises(InternetDataError):
        gkg_url("2024-10-01")
    with pytest.raises(InternetDataError):
        gkg_url("20241001")


# ---------------------------------------------------------------------------
# Tone parsing (GDELT's own field arithmetic)
# ---------------------------------------------------------------------------


def test_parse_tone_identity_and_blanks() -> None:
    tone, pos, neg, wc = parse_tone(
        "1.97444831591173,3.71660859465738,1.74216027874564,"
        "5.45876887340302,23.3449477351916,1.27758420441347,773"
    )
    assert tone == pytest.approx(pos - neg, abs=1e-9)
    assert wc == 773.0
    t2, _, _, _ = parse_tone("")
    assert np.isnan(t2)
    t3, _, _, _ = parse_tone("garbage")
    assert np.isnan(t3)


# ---------------------------------------------------------------------------
# Matching: names, ambiguous tickers, context gate
# ---------------------------------------------------------------------------


def test_full_names_match_without_context(aliases) -> None:
    m = match_line(_row("https://x.com/bitcoin-etf-flows", "Bitcoin ETF flows"), aliases)
    assert m is not None and m["base"] == "BTC"
    m = match_line(_row("https://x.com/chainlink-surge", "Chainlink surges after upgrade"), aliases)
    assert m is not None and m["base"] == "LINK"


def test_ambiguous_bare_words_need_context(aliases) -> None:
    # LINK / NEAR / ONE as ordinary English: rejected without crypto context.
    assert match_line(_row("https://x.com/see-link-below", "See link below"), aliases) is None
    assert match_line(_row("https://x.com/stay-near-home", "Stay near home"), aliases) is None
    assert match_line(_row("https://x.com/no-one-home", "No one home"), aliases) is None
    # With a crypto word next to the ticker they are kept.
    m = match_line(_row("https://x.com/link-token-staking", "LINK token staking"), aliases)
    assert m is not None and m["base"] == "LINK"
    m = match_line(_row("https://x.com/near-token-price", "NEAR token price"), aliases)
    assert m is not None and m["base"] == "NEAR"


def test_project_phrases_match(aliases) -> None:
    m = match_line(_row("https://x.com/near-protocol-upgrade", "NEAR Protocol upgrade"), aliases)
    assert m is not None and m["base"] == "NEAR" and m["search_name"] == "near protocol"
    m = match_line(_row("https://x.com/theta-token", "Theta token staking rewards"), aliases)
    assert m is not None and m["base"] == "THETA"


def test_no_case_sensitivity(aliases) -> None:
    m = match_line(_row("https://X.COM/BITCOIN-SURGE", "BITCOIN SURGE"), aliases)
    assert m is not None and m["base"] == "BTC"


def test_universe_shape() -> None:
    uni = coverage_universe()
    assert len(uni) == 334
    oct24 = build_alias_map(uni, only_active_in="2024-10")
    assert len(oct24) == 255  # 258 active, minus T/G/W/TOKEN exclusions
    assert "BTC" in oct24 and "LINK" in oct24
    assert "T" not in oct24 and "TOKEN" not in oct24


# ---------------------------------------------------------------------------
# Committed measured summary (seal cleanliness + audit presence)
# ---------------------------------------------------------------------------


def test_committed_summary_is_seal_clean() -> None:
    assert MEASURED_JSON.exists(), "gdelt_pilot_summary.json missing"
    s = json.loads(MEASURED_JSON.read_text(encoding="utf-8"))
    assert s["seal_cutoff"] == "2025-01-01"
    assert s["window_end"] <= "2024-12-31"
    assert int(s["max_slot_stamp"]) <= 20241231234500
    assert s["audit_kept_n"] == 100
    assert s["audit_rejected_n"] == 100
    assert 0.0 <= float(s["audit_kept_precision"]) <= 1.0
    assert 0.0 <= float(s["audit_rejected_correct_rate"]) <= 1.0
    assert s["recommendation"] in ("continue", "drop")
    assert float(s["manifest_preseal_TB"]) > 0
    # round-2 corrected labels (82/100 kept, 99/100 rejected)
    assert int(s["audit_kept_correct"]) == 82
    assert int(s["audit_rejected_correct"]) == 99
    # manifest-parser shape guard is recorded in the summary
    assert int(s["cost_estimate"]["manifest"]["n_malformed_gkg_lines"]) == 0
    # sourced Modal CPU rates (not the old 0.13/0.52 assumptions)
    assert float(s["cost_estimate"]["modal_normal_usd_h"]) == pytest.approx(0.316512)
    assert float(s["cost_estimate"]["modal_big_usd_h"]) == pytest.approx(0.888768)


def test_data_report_records_terms_and_estimate() -> None:
    assert DATA_GDELT.exists(), "DATA_GDELT.md missing"
    txt = DATA_GDELT.read_text(encoding="utf-8")
    for needle in ("unlimited and unrestricted", "without fee",
                   "citation", "2025-01-01", "TB", "USD"):
        assert needle in txt, needle
    # round-2 corrected accuracy is what the report states
    assert "82/100" in txt and "99/100" in txt


# ---------------------------------------------------------------------------
# Round-2 audit rule: attribution to the matched coin only
# ---------------------------------------------------------------------------


def _audit_row(title: str, url: str = "https://x.com/a") -> pd.Series:
    return pd.Series({"page_title": title, "doc_url": url})


def test_about_coin_credits_matched_coin_boilerplate() -> None:
    # Syndicated price template about the matched coin: about-coin even
    # though "trading/volume" is not an ecosystem word (round-1 bug).
    assert about_coin(_audit_row("GMX Trading Down 14.7% This Week (GMX)"), "GMX", "gmx exchange")
    assert about_coin(_audit_row("EOS 1-Day Trading Volume Tops $42.97M (EOS)"), "EOS", "eos network")
    assert about_coin(_audit_row("Kyber Network Crystal v2 Price Tops $0.46 on Major Exchanges (KNC)"), "KNC", "knc")
    # Own name + ticker in the title with price context.
    assert about_coin(_audit_row("Synthetix Hits Market Cap of $474.32 Million (SNX)"), "SNX", "synthetix")
    assert about_coin(_audit_row("MetaWin Integrates $DYDX, Launches Prizes"), "DYDX", "dydx exchange")


def test_about_coin_rejects_other_coin_articles() -> None:
    # Articles about a different coin must not count, however crypto-y.
    assert not about_coin(_audit_row("XRP price prediction: Risky Despite RLUSD hopes"), "ONDO", "ondo finance")
    assert not about_coin(_audit_row("UFO Gaming (UFO) Hits 24 Hour Volume"), "SUPER", "super")
    assert not about_coin(_audit_row("Kusama (KSM) One Day Volume Hits $12.65 Million"), "DOT", "polkadot")
    # ...while the same article counts for its own coin.
    assert about_coin(_audit_row("UFO Gaming (UFO) Hits 24 Hour Volume"), "UFO", "ufo gaming")


def test_about_coin_rejects_english_collisions_and_roundups() -> None:
    assert not about_coin(_audit_row("featuring Alice Cooper"), "ALICE", "alice")
    assert not about_coin(_audit_row("Barking: child injured in Ripple Road crash"), "XRP", "ripple")
    assert not about_coin(_audit_row("Hardy Says Boundaries in Music Are 'Ridiculous'"), "HOT", "hot")
    assert not about_coin(_audit_row("No one else could do it"), "ONE", "one")
    # Generic crypto roundups naming no coin in title/URL are not about it.
    assert not about_coin(_audit_row("Cryptos Slip Ahead Of PCE Data"), "ETH", "ethereum")
    assert not about_coin(_audit_row("Why Crypto Prices Soared on Monday"), "FTM", "fantom")


def test_audit_reproduces_committed_counts() -> None:
    """The committed 200-case sample re-audits to the stated 82/99."""
    audit_csv = PHASE18 / "gdelt_pilot_audit.csv"
    assert audit_csv.exists(), "gdelt_pilot_audit.csv missing"
    df = pd.read_csv(audit_csv)
    assert {"verdict", "base", "search_name", "label_about_coin", "title", "url"} <= set(df.columns)
    kept = df[df["verdict"] == "kept"].rename(columns={"title": "page_title", "url": "doc_url"})
    rej = df[df["verdict"] == "rejected"].rename(columns={"title": "page_title", "url": "doc_url"})
    for frame in (kept, rej):
        frame["tone"] = 0.0
        frame["v2_orgs"] = ""
        frame["v21_all_names"] = ""
    res = audit(kept, rej)
    assert res["kept_n"] == 100 and res["rejected_n"] == 100
    assert res["kept_correct"] == 82
    assert res["rejected_correct"] == 99


# ---------------------------------------------------------------------------
# Round-2 manifest parser: suffix-driven, strict shape, fail loudly
# ---------------------------------------------------------------------------

_MD5 = "a" * 32


def test_parse_manifest_lines_counts_preseal_gkg_only() -> None:
    lines = [
        f"10768507 {_MD5} http://data.gdeltproject.org/gdeltv2/20150218230000.gkg.csv.zip",
        f"150383 {_MD5} http://data.gdeltproject.org/gdeltv2/20150218230000.export.CSV.zip",
        f"318084 {_MD5} http://data.gdeltproject.org/gdeltv2/20150218230000.mentions.CSV.zip",
        f"4221238 {_MD5} http://data.gdeltproject.org/gdeltv2/20241231234500.gkg.csv.zip",
        f"9999999 {_MD5} http://data.gdeltproject.org/gdeltv2/20250101000000.gkg.csv.zip",  # sealed
        "",
    ]
    out = parse_manifest_lines(lines)
    assert out["n_files_preseal"] == 2
    assert out["total_zip_bytes"] == 10768507 + 4221238
    assert out["first_stamp"] == "20150218230000"
    assert out["last_stamp"] == "20241231234500"
    assert out["n_malformed_gkg_lines"] == 0


def test_parse_manifest_lines_fails_loudly_on_malformed_gkg() -> None:
    bad = [
        f"123 {_MD5} http://x/20150218230000.gkg.csv.zip extra-field",   # 4 fields
        f"notanumber {_MD5} http://x/20150218230000.gkg.csv.zip",        # bad size
        f"123 notmd5 http://x/20150218230000.gkg.csv.zip",               # bad md5
        f"123 {_MD5} http://x/20150218.gkg.csv.zip",                     # bad stem
        "123 http://x/20150218230000.gkg.csv.zip",                       # 2 fields (wrong columns)
    ]
    for ln in bad:
        with pytest.raises(ValueError):
            parse_manifest_lines([ln])


# ---------------------------------------------------------------------------
# Local pilot store (skips with a reason when absent, e.g. on Modal)
# ---------------------------------------------------------------------------


def test_pilot_store_rows_are_seal_clean_and_lagged() -> None:
    daily_p = STORE / "pilot_daily.parquet"
    if not daily_p.exists():
        pytest.skip(f"pilot store absent at {STORE} (downloads run on Modal)")
    daily = pd.read_parquet(daily_p)
    assert len(daily) > 0
    assert int(daily["event_ms"].max()) < 1735689600000  # 2025-01-01Z
    lag = (daily["available_ms"] - daily["event_ms"]).to_numpy()
    assert (lag == 86400000).all()
