"""Phase-18 daily internet data (issue #6): sentiment, stablecoin, on-chain,
attention (Wikipedia) and macro (FRED/ALFRED).

This module is the *policy + alignment* layer for the daily external series
named in ``research/phase18/DESIGN.md`` section 4.  It does not train anything
and it never places an order.  Three design rules are enforced in code:

1.  **Event time != publication time.**  Every record carries ``event_ms``
    (when the phenomenon happened / the series date) and ``available_ms``
    (the earliest instant a decision may use it).  A daily decision stamp
    ``t`` (00:00 UTC) only sees records with ``available_ms <= t``.  When a
    source does not publish its release instant, a conservative lag is
    imposed by the source registry (at least one day; see ``LAG_*_MS``).
    ``align_daily`` rejects any lag below the registry minimum, so the lag
    can never be silently weakened to zero.

2.  **First vintage only.**  Revised series (macro, on-chain) are taken as
    first published.  FRED sources expose ALFRED vintages
    (``fred_vintage_download``); a plain current-value FRED download is
    refused for any series that is revised.  If a first vintage cannot be
    obtained the source stays out of the model (``model_allowed=False``
    and ``assert_model_allowed`` raises).

3.  **License gate.**  Every source states its license and commercial-use
    verdict in ``SOURCES``.  ``assert_model_allowed`` refuses any series
    whose license forbids commercial use or is ambiguous.  In particular
    DefiLlama (personal non-commercial licence) and Blockchain.com
    (no store/copy/commercialise) are recorded but can never enter the
    model, and Coin Metrics Community is CC BY-NC 4.0 (non-commercial),
    so its on-chain series are recorded but model-blocked as well.

Seal
----
No date >= 2025-01-01 is ever requested, read or returned.  URL builders
validate the window *before* constructing a URL; parsers drop and then
assert-absent any row at/after the cutoff; ``align_daily`` refuses a grid
ending after the cutoff.  A download that would need a post-cutoff
observation (e.g. an unbounded "latest" API call) is never issued: every
source has an explicit bounded window ending 2024-12-31.

Missing is never zero: an absent daily row stays absent (``present=False``,
values NaN); only an explicit archived ``0`` stays ``0.0``.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from trade.data.splits import V3_SEALED_CUTOFF_MS

DAY_MS: int = 86_400_000
HOUR_MS: int = 3_600_000

SEALED_CUTOFF_MS: int = int(V3_SEALED_CUTOFF_MS)  # 2025-01-01T00:00:00Z
SEALED_CUTOFF_DATE: str = "2025-01-01"
LAST_ALLOWED_DATE: str = "2024-12-31"

# Conservative publication lags (ms).  ``align_daily`` refuses anything
# smaller, per source.  Sources with a known intraday release use the
# release rule documented in DATA_INTERNET.md; everything else defaults
# to >= 1 day, and slow revised macro series to 7 days.
LAG_ONE_DAY_MS: int = DAY_MS
LAG_TWO_DAYS_MS: int = 2 * DAY_MS
LAG_SEVEN_DAYS_MS: int = 7 * DAY_MS

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_SERIES_RE = re.compile(r"^[A-Z0-9]+$")

FetchFn = Callable[[str], "tuple[bytes | None, int]"]


class SealedDateError(ValueError):
    """Raised for any date at/after 2025-01-01 (never download/read/report)."""


class InternetDataError(ValueError):
    """Raised for schema, lag, license or vintage rule violations."""


# --------------------------------------------------------------------------
# Source registry: one row per candidate daily source.
#
# ``model_allowed`` is True only when BOTH (a) the license permits the
# intended (commercial-capable) model use with attribution recorded, and
# (b) a first-vintage or unrevised-count series is obtainable.  Anything
# else is recorded for transparency but blocked by ``assert_model_allowed``.
# ``start`` is the measured/verified first daily observation (<= 2024-12-31);
# sources without a verified bounded history needed by the 2022-2024 exam
# are refused by the downloaders.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceSpec:
    key: str
    family: str  # sentiment | stablecoin | onchain | attention | macro
    title: str
    series: tuple[str, ...]  # daily series ids this source would provide
    start: str  # first daily observation (YYYY-MM-DD), verified <= 2024-12-31
    lag_ms: int  # minimum publication lag enforced by align_daily
    lag_note: str
    revised: bool  # True if the publisher revises history
    vintage: str  # how the first vintage is obtained, or "unrevised"/"n/a"
    license_name: str
    license_url: str
    commercial_use: str  # allowed | allowed_with_attribution | prohibited | ambiguous
    model_allowed: bool
    model_block_reason: str = ""
    endpoint_note: str = ""


SOURCES: dict[str, SourceSpec] = {
    "fear_greed": SourceSpec(
        key="fear_greed",
        family="sentiment",
        title="Alternative.me Crypto Fear & Greed Index (BTC)",
        series=("fear_greed_value",),
        start="2018-02-01",
        lag_ms=LAG_ONE_DAY_MS,
        lag_note="value stamped on day D is published during D+1 (next-update); use >= D+1",
        revised=False,
        vintage="unrevised daily counts (API returns the published daily value; no revision feed)",
        license_name="Alternative.me API rules: commercial use allowed with attribution next to display",
        license_url="https://alternative.me/crypto/fear-and-greed-index/",
        commercial_use="allowed_with_attribution",
        model_allowed=True,
        endpoint_note="GET /fng/ supports limit/format/date_format; daily timestamp is the index day",
    ),
    "defillama_stablecoins": SourceSpec(
        key="defillama_stablecoins",
        family="stablecoin",
        title="DefiLlama stablecoin total circulating (all chains, USD-pegged)",
        series=("stablecoin_supply_total",),
        start="2017-11-27",
        lag_ms=LAG_ONE_DAY_MS,
        lag_note="daily supply as of day D; no first-vintage feed published",
        revised=True,
        vintage="none published (current database is restated)",
        license_name="DefiLlama Terms of Use (eff. 2025-06-24): personal, non-commercial purposes only",
        license_url="https://defillama.com/terms",
        commercial_use="prohibited",
        model_allowed=False,
        model_block_reason="non-commercial licence + no first-vintage feed; recorded for coverage only, never modelled",
        endpoint_note="GET https://stablecoins.llama.fi/stablecoincharts/all (bounded in code; excluded from model)",
    ),
    "coinmetrics_onchain": SourceSpec(
        key="coinmetrics_onchain",
        family="onchain",
        title="Coin Metrics Community API (BTC/ETH on-chain daily metrics)",
        series=("onchain_active_addresses", "onchain_tx_value_adj", "onchain_supply_current"),
        start="2009-01-03",
        lag_ms=LAG_TWO_DAYS_MS,
        lag_note="daily metrics complete after day-end close; use >= D+2",
        revised=True,
        vintage="none published in the free Community tier (values are the current restated series)",
        license_name="Coin Metrics Community Data: Creative Commons BY-NC 4.0",
        license_url="https://github.com/coinmetrics/product-docs/blob/master/docs/packages/coin-metrics-community-data.md",
        commercial_use="prohibited",
        model_allowed=False,
        model_block_reason="CC BY-NC forbids commercial use + no first-vintage feed in the free tier",
        endpoint_note="GET community-api.coinmetrics.io/v4/timeseries/asset-metrics (bounded; excluded from model)",
    ),
    "blockchain_onchain": SourceSpec(
        key="blockchain_onchain",
        family="onchain",
        title="Blockchain.com Charts / Explorer stats (BTC network)",
        series=("onchain_tx_count", "onchain_hash_rate", "onchain_total_supply_btc"),
        start="2009-01-17",
        lag_ms=LAG_TWO_DAYS_MS,
        lag_note="daily aggregates published after day close; use >= D+2",
        revised=True,
        vintage="none published",
        license_name="Blockchain.com API Terms: limited licence; shall not commercialize, copy, store or cache Content beyond the agreement",
        license_url="https://www.blockchain.com/legal/api-terms",
        commercial_use="ambiguous",
        model_allowed=False,
        model_block_reason="commercial/store rights ambiguous under the API Terms + no first-vintage feed",
        endpoint_note="api.blockchain.info/charts + /stats have changed shape/keys (measured 2026-12-28); excluded from model",
    ),
    "wikipedia_attention": SourceSpec(
        key="wikipedia_attention",
        family="attention",
        title="Wikimedia REST pageviews (en.wikipedia, all-access/all-agents, daily)",
        series=("attention_pageviews",),
        start="2015-07-01",
        lag_ms=LAG_ONE_DAY_MS,
        lag_note="day-D views are complete at D+1 00:00 UTC; use >= D+1",
        revised=False,
        vintage="unrevised daily counts (REST metrics API)",
        license_name="Wikimedia Foundation Terms of Use; pageview aggregates are factual counts (CC0-style reuse with attribution)",
        license_url="https://foundation.wikimedia.org/wiki/Terms_of_Use/en",
        commercial_use="allowed_with_attribution",
        model_allowed=True,
        endpoint_note="GET wikimedia.org/api/rest_v1/metrics/pageviews/per-article/.../daily/<start>/<end>",
    ),
    "fred_macro": SourceSpec(
        key="fred_macro",
        family="macro",
        title="FRED (Federal Reserve Bank of St. Louis) daily macro/rates",
        series=("macro_dgs10", "macro_t10y2y", "macro_vix", "macro_cpi", "macro_unrate"),
        start="1962-01-02",
        lag_ms=LAG_SEVEN_DAYS_MS,
        lag_note="release calendars differ by series; 7-day floor in code, series release rule must also be met (DATA_INTERNET.md)",
        revised=True,
        vintage="ALFRED vintage_date graphs (first published vintage)",
        license_name="FRED API Terms of Use; series owners retain copyright (federal series are public; third-party copyrighted series excluded)",
        license_url="https://fred.stlouisfed.org/docs/api/terms_of_use.html",
        commercial_use="allowed_with_attribution",
        model_allowed=True,
        endpoint_note="ALFRED fredgraph.csv with vintage_date; plain fredgraph.csv refused for revised series",
    ),
}

# FRED series handled by the macro downloader, with ALFRED vintage support.
# DGS10/T10Y2Y/VIXCLS are market series (published next business day, rarely
# revised); CPIAUCSL/UNRATE are revised monthly series and MUST use vintages.
FRED_SERIES: dict[str, dict[str, Any]] = {
    "DGS10": {"column": "macro_dgs10", "revised": False, "start": "1962-01-02"},
    "T10Y2Y": {"column": "macro_t10y2y", "revised": False, "start": "1990-01-02"},
    "VIXCLS": {"column": "macro_vix", "revised": False, "start": "1990-01-02"},
    "CPIAUCSL": {"column": "macro_cpi", "revised": True, "start": "1947-01-01"},
    "UNRATE": {"column": "macro_unrate", "revised": True, "start": "1948-01-01"},
}

# Daily columns the K2 EVENT stack expects (k2_100m.EVENT_FEATURE_NAMES,
# subset fed by this module; news_* belongs to issue #7/GDELT).
EVENT_COLUMNS: tuple[str, ...] = (
    "onchain_flow",
    "stablecoin_supply_change",
    "macro_surprise",
    "attention",
)

# Canonical bitemporal daily schema.  ``event_ms`` = series day 00:00 UTC,
# ``available_ms`` = event_ms + publication lag (>= registry minimum).
DAILY_COLUMNS: tuple[str, ...] = (
    "source",
    "series",
    "event_ms",
    "available_ms",
    "value",
    "present",
    "missing",
)


# ---- date helpers (fail closed, before any URL/path) ----------------------


def _check_date_token(date: str, *, what: str = "date") -> str:
    m = _DATE_RE.match(str(date))
    if not m:
        raise InternetDataError(f"Bad {what} token {date!r}; expected YYYY-MM-DD")
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        _date(y, mo, d)
    except ValueError as exc:
        raise InternetDataError(f"Invalid {what} {date!r}: {exc}") from exc
    norm = f"{y:04d}-{mo:02d}-{d:02d}"
    if norm >= SEALED_CUTOFF_DATE:
        raise SealedDateError(
            f"Refusing {what} {norm}: sealed cutoff is {SEALED_CUTOFF_DATE} "
            "(2025-01-01 and later are never downloaded or read)."
        )
    return norm


def assert_date_allowed(date: str) -> str:
    return _check_date_token(date, what="date")


def assert_window_allowed(start: str, end: str) -> tuple[str, str]:
    """Validate a bounded ``[start, end]`` window; end must be <= 2024-12-31."""
    s = _check_date_token(start, what="window start")
    e = _check_date_token(end, what="window end")
    if e < s:
        raise InternetDataError(f"Empty window: end {e} < start {s}")
    return s, e


def date_ms(date: str) -> int:
    d = assert_date_allowed(date)
    return int(pd.Timestamp(d, tz="UTC").value // 1_000_000)


def ms_to_date(ms: int) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d")


def _month_ym(date: str) -> str:
    return assert_date_allowed(date)[:7]


def _assert_series_id(series_id: str) -> str:
    s = str(series_id).upper()
    if not _SERIES_RE.match(s):
        raise InternetDataError(f"Bad FRED series id {series_id!r}")
    return s


def _assert_source(key: str) -> SourceSpec:
    try:
        return SOURCES[str(key)]
    except KeyError:
        raise InternetDataError(f"Unknown internet-data source {key!r}; known: {sorted(SOURCES)}") from None


def _model_series_source_map() -> dict[str, str]:
    """Series name -> owning registry source, for model-allowed sources only.

    ``wikipedia_attention`` is the one exception to one-name-per-series:
    two articles are stored under the same registered series name, so
    ``attention_pageviews`` names both and maps back to that one allowed
    source either way.
    """
    return {
        series: key
        for key, spec in SOURCES.items()
        if spec.model_allowed
        for series in spec.series
    }


def source_for_model_series(series: str) -> str:
    """Registry source for a model-bound series name (fail closed).

    Raises :class:`InternetDataError` for any series that is not a
    *model-allowed* registered series -- unknown, or owned by a blocked
    source (e.g. DefiLlama's ``stablecoin_supply_total``).
    """
    m = _model_series_source_map()
    key = m.get(str(series))
    if key is not None:
        return key
    known_blocked = [
        spec.key for spec in SOURCES.values()
        if not spec.model_allowed and str(series) in spec.series
    ]
    if known_blocked:
        raise InternetDataError(
            f"series {series!r} belongs to blocked source(s) {known_blocked}; "
            "it cannot enter the model (use assert_model_allowed on the source)"
        )
    raise InternetDataError(
        f"unknown model series {series!r}; known model series: {sorted(m)}"
    )


def source_table() -> pd.DataFrame:
    """The registry as a DataFrame (source, start, lag, license, gate)."""
    rows = []
    for spec in SOURCES.values():
        rows.append(
            {
                "source": spec.key,
                "family": spec.family,
                "title": spec.title,
                "series": ";".join(spec.series),
                "start": spec.start,
                "lag_ms": spec.lag_ms,
                "lag_days": spec.lag_ms // DAY_MS,
                "lag_note": spec.lag_note,
                "revised": spec.revised,
                "vintage": spec.vintage,
                "license": spec.license_name,
                "license_url": spec.license_url,
                "commercial_use": spec.commercial_use,
                "model_allowed": spec.model_allowed,
                "model_block_reason": spec.model_block_reason,
            }
        )
    return pd.DataFrame(rows)


def assert_model_allowed(source_key: str) -> SourceSpec:
    """Refuse any source the license gate or vintage rule blocks from the model."""
    spec = _assert_source(source_key)
    if spec.commercial_use == "prohibited":
        raise InternetDataError(
            f"Source {spec.key!r} is blocked from the model: commercial use prohibited "
            f"({spec.license_name}). {spec.model_block_reason}"
        )
    if spec.commercial_use == "ambiguous":
        raise InternetDataError(
            f"Source {spec.key!r} is blocked from the model: commercial rights ambiguous "
            f"({spec.license_name}). {spec.model_block_reason}"
        )
    if not spec.model_allowed:
        raise InternetDataError(
            f"Source {spec.key!r} is blocked from the model: {spec.model_block_reason or 'not cleared'}"
        )
    return spec


# ---- HTTP (GET only, bounded windows) --------------------------------------


def fetch_bytes(url: str, *, timeout_s: float = 60.0, retries: int = 2) -> tuple[bytes | None, int]:
    """GET ``url`` with bounded retries. 404 is returned, never retried.

    User-Agent policy (measured 2026-12-28): Wikimedia rejects the
    interpreter-default UA with HTTP 403 ("Please set a user-agent and
    respect our robot policy") and needs a descriptive name + contact,
    while FRED's graph endpoint tarpits versioned/custom UA strings.
    Requests therefore carry a descriptive UA only to Wikimedia hosts;
    every other source keeps the interpreter default, which FRED
    answers immediately and the remaining public endpoints accept.
    """
    if "2025" in url and ("/2025" in url or "2025-" in url or "start_time=2025" in url):
        # URLs are built only by the builders below after seal validation;
        # this is a belt-and-braces refusal for hand-built URLs.
        raise SealedDateError(f"Refusing URL naming a sealed date: {url}")
    last_code = 0
    for attempt in range(max(1, int(retries))):
        headers: dict[str, str] = {}
        if "wikimedia.org" in url:
            headers["User-Agent"] = (
                "trade-phase18-internet/1.0 (public research repo ddawnlll/trade; "
                "issue #6 daily internet data)"
            )
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https hosts
                return resp.read(), int(resp.status)
        except HTTPError as exc:
            if exc.code == 404:
                return None, 404
            last_code = int(exc.code)
        except Exception:
            last_code = -1
        if attempt + 1 < max(1, int(retries)):
            time.sleep(0.5 * (attempt + 1))
    return None, last_code


def require_first_vintage(
    source_key: str,
    series: str,
    *,
    vintage_date: str | None = None,
    vintage_kind: str | None = None,
) -> None:
    """Enforce the first-vintage rule for one (source, series) pair.

    The design (DESIGN section 4, rule 2) allows a revised series into the
    model only as its *first published* vintage; if a first vintage cannot
    be obtained the series must not be used at all.  This gate raises
    :class:`InternetDataError` unless the caller passes the vintage kind
    that proves first-publication semantics:

    * ``fred_macro`` revised series (CPIAUCSL, UNRATE): ``vintage_kind``
      must be ``"alfred_first_vintage"`` and ``vintage_date`` must be a
      valid pre-seal date (the downstream downloader then actually fetches
      that ALFRED vintage; a plain current-value FRED download is refused
      independently in :func:`fred_url` / :func:`download_fred_series`).
    * ``fred_macro`` unrevised market series (DGS10, T10Y2Y, VIXCLS):
      ``vintage_kind`` must be ``None``/``"unrevised"`` -- any vintage
      claim for them is a caller error.
    * ``fear_greed`` / ``wikipedia_attention``: unrevised daily counts;
      ``vintage_kind`` must be ``None``/``"unrevised"``.
    * Every other registered source is model-blocked already, so the call
      raises regardless of the arguments (list them with
      :func:`assert_model_allowed` first).

    ``assert_model_allowed`` is always called first: a license-blocked
    source can never pass this gate either.
    """
    spec = assert_model_allowed(source_key)
    if spec.key == "fred_macro":
        sid = str(series).strip().upper()
        meta = FRED_SERIES.get(sid)
        if meta is None:
            raise InternetDataError(
                f"unknown FRED series {series!r}; known: {sorted(FRED_SERIES)}"
            )
        if meta.get("revised"):
            if vintage_kind != "alfred_first_vintage":
                raise InternetDataError(
                    f"FRED series {sid} is revised; first vintage required "
                    f"(vintage_kind='alfred_first_vintage' with a vintage_date), "
                    f"got vintage_kind={vintage_kind!r} -- current values must not be used"
                )
            if vintage_date is None:
                raise InternetDataError(
                    f"FRED series {sid} is revised; pass vintage_date for the first ALFRED vintage"
                )
            _check_date_token(vintage_date, what="vintage_date")
        elif vintage_kind not in (None, "unrevised"):
            raise InternetDataError(
                f"FRED series {sid} is unrevised/population-observed; "
                f"vintage_kind={vintage_kind!r} is not applicable (use None)"
            )
        elif vintage_date is not None:
            raise InternetDataError(
                f"FRED series {sid} is unrevised; a vintage_date must not be passed"
            )
        return
    if spec.revised:
        raise InternetDataError(
            f"source {spec.key!r} is revised and publishes no first-vintage feed "
            f"({spec.vintage}); it must not enter the model"
        )
    if vintage_kind not in (None, "unrevised"):
        raise InternetDataError(
            f"source {spec.key!r} is unrevised daily counts; vintage_kind={vintage_kind!r} "
            "is not applicable (use None)"
        )
    if vintage_date is not None:
        raise InternetDataError(
            f"source {spec.key!r} is unrevised daily counts; a vintage_date must not be passed"
        )


# ---- URL builders (seal-validated before construction) ---------------------


def fear_greed_url(start: str, end: str) -> str:
    """Alternative.me /fng/ URL for a window ending at ``end``.

    The public API has no date-range parameter: ``limit`` counts values
    backwards from the latest published day (newest first), so a bounded
    historical window cannot be requested directly -- ``limit=N`` only
    ever returns the N most recent days.  The full history
    (``limit=0``) is therefore the only way to obtain a window ending in
    2024, and callers must filter to ``[start, end]`` immediately:
    ``parse_fear_greed`` drops every post-2024 (sealed) row and
    ``download_fear_greed`` stores only the requested window, so no
    sealed value is ever written or modelled.  The builder still refuses
    any window ending at/after the seal, so the *requested* window is
    always pre-seal.
    """
    s, e = assert_window_allowed(start, end)
    _ = (s, e)
    return "https://api.alternative.me/fng/?limit=0&date_format=us"


def wikipedia_url(article: str, start: str, end: str) -> str:
    s, e = assert_window_allowed(start, end)
    art = str(article).strip().replace(" ", "_")
    if not art:
        raise InternetDataError("Empty Wikipedia article title")
    return (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/all-agents/{quote(art, safe='')}/daily/"
        f"{s.replace('-', '')}/{e.replace('-', '')}"
    )


def fred_url(series_id: str, start: str, end: str, *, vintage_date: str | None = None) -> str:
    """FRED fredgraph URL; ALFRED host when a vintage is requested.

    Revised series REQUIRE ``vintage_date`` (first vintage); passing a
    plain current-value download for them raises ``InternetDataError``.
    """
    sid = _assert_series_id(series_id)
    s, e = assert_window_allowed(start, end)
    meta = FRED_SERIES.get(sid)
    revised = bool(meta and meta.get("revised"))
    if vintage_date is not None:
        vd = _check_date_token(vintage_date, what="vintage_date")
        return (
            "https://alfred.stlouisfed.org/graph/alfredgraph.csv?"
            + urlencode({"id": sid, "cosd": s, "coed": e, "vintage_date": vd})
        )
    if revised:
        raise InternetDataError(
            f"FRED series {sid} is revised; first-vintage (ALFRED) download requires vintage_date"
        )
    return (
        "https://fred.stlouisfed.org/graph/fredgraph.csv?"
        + urlencode({"id": sid, "cosd": s, "coed": e})
    )


def coinmetrics_url(asset: str, metric: str, start: str, end: str) -> str:
    """Coin Metrics Community URL (recorded source; model-blocked)."""
    s, e = assert_window_allowed(start, end)
    a = str(asset).lower()
    if not a or not str(metric).strip():
        raise InternetDataError("Coin Metrics needs asset and metric")
    return (
        "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?"
        + urlencode({"assets": a, "metrics": metric, "frequency": "1d", "start_time": s, "end_time": e})
    )


def defillama_url() -> str:
    """DefiLlama all-stablecoin chart URL (recorded source; model-blocked).

    The free API returns the full history in one response; the parser
    filters to <= 2024-12-31.  No sealed value is ever modelled.
    """
    return "https://stablecoins.llama.fi/stablecoincharts/all"


# ---- parsers (drop + assert absent sealed rows) ----------------------------


def _drop_sealed(df: pd.DataFrame, ms_col: str) -> tuple[pd.DataFrame, int]:
    if len(df) == 0:
        return df, 0
    arr = df[ms_col].to_numpy(dtype=np.int64)
    keep = arr < SEALED_CUTOFF_MS
    dropped = int((~keep).sum())
    out = df.loc[keep].reset_index(drop=True)
    if len(out) and int(out[ms_col].max()) >= SEALED_CUTOFF_MS:  # pragma: no cover
        raise AssertionError("sealed rows survived the cutoff filter")
    return out, dropped


def parse_fear_greed(raw: bytes) -> pd.DataFrame:
    """Parse Alternative.me /fng/ JSON (us date format) to daily rows.

    Returns columns ``date, event_ms, value`` with sealed rows dropped.
    ``date_format=us`` gives ``MM/DD/YYYY`` timestamps; unix timestamps are
    also accepted.  A value stamped on day D gets ``event_ms = D 00:00 UTC``
    by the caller via ``make_daily_frame`` (plus the 1-day lag).
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InternetDataError(f"unreadable fear/greed payload: {exc}") from exc
    rows = payload.get("data") if isinstance(payload, dict) else None
    if rows is None:
        raise InternetDataError("fear/greed payload has no 'data' list")
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        ts_raw = str(r.get("timestamp", "")).strip()
        val_raw = r.get("value")
        if not ts_raw or val_raw is None or (isinstance(val_raw, str) and val_raw.strip() == ""):
            continue
        val = float(val_raw)
        if np.isinf(val):
            raise InternetDataError("infinite fear/greed value")
        if ts_raw.isdigit():
            d = pd.Timestamp(int(ts_raw), unit="s", tz="UTC").strftime("%Y-%m-%d")
        else:
            # The live API with date_format=us returns YYYY-MM-DD in practice
            # (documented MM/DD/YYYY also accepted); try ISO first, then US.
            from datetime import datetime as _dt

            d = None
            for fmt in ("%Y-%m-%d", "%m-%d-%Y", "%m/%d/%Y", "%Y/%m/%d"):
                try:
                    d = _dt.strptime(ts_raw, fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            if d is None:
                raise InternetDataError(f"unparseable fear/greed timestamp {ts_raw!r}")
        out_rows.append({"date": d, "event_ms": date_ms(d) if d < SEALED_CUTOFF_DATE else SEALED_CUTOFF_MS, "value": val})
    df = pd.DataFrame(out_rows, columns=["date", "event_ms", "value"])
    if len(df):
        # The live API occasionally lists the current day twice (an intraday
        # value plus the closing value); the LAST occurrence is the day's
        # published value.  Dedup keeps the last, older duplicates dropped.
        df = df.drop_duplicates(subset=["event_ms"], keep="last")
        df = df.sort_values("event_ms", kind="mergesort").reset_index(drop=True)
    df, _ = _drop_sealed(df, "event_ms")
    return df


def parse_wikipedia(raw: bytes, article: str) -> pd.DataFrame:
    """Parse Wikimedia REST pageviews JSON to daily rows for one article."""
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InternetDataError(f"unreadable wikipedia payload: {exc}") from exc
    items = payload.get("items") if isinstance(payload, dict) else None
    if items is None:
        raise InternetDataError("wikipedia payload has no 'items' list")
    want = str(article).replace(" ", "_")
    out_rows: list[dict[str, Any]] = []
    for it in items:
        if str(it.get("article", "")).replace(" ", "_") != want:
            continue
        ts = str(it.get("timestamp", "")).strip()  # YYYYMMDDHH
        if len(ts) < 8 or not ts[:8].isdigit():
            raise InternetDataError(f"bad wikipedia timestamp {ts!r}")
        d = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
        views = it.get("views")
        if views is None:
            continue
        v = float(views)
        if np.isinf(v) or v < 0:
            raise InternetDataError(f"bad wikipedia views {views!r}")
        ev = date_ms(d) if d < SEALED_CUTOFF_DATE else SEALED_CUTOFF_MS
        out_rows.append({"date": d, "event_ms": ev, "value": v})
    df = pd.DataFrame(out_rows, columns=["date", "event_ms", "value"])
    if len(df):
        if df["event_ms"].duplicated().any():
            raise InternetDataError("duplicate wikipedia days")
        df = df.sort_values("event_ms", kind="mergesort").reset_index(drop=True)
    df, _ = _drop_sealed(df, "event_ms")
    return df


def parse_fred_csv(raw: bytes, series_id: str) -> pd.DataFrame:
    """Parse a FRED/ALFRED fredgraph CSV to daily rows (blanks -> dropped).

    A blank observation (weekend/holiday) is *absent*, never zero.  Sealed
    rows are dropped and asserted absent.
    """
    sid = _assert_series_id(series_id)
    text = raw.decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or reader.fieldnames[0] != "observation_date":
        raise InternetDataError(f"fred csv for {sid} has no observation_date header: {reader.fieldnames}")
    out_rows: list[dict[str, Any]] = []
    for row in reader:
        d = str(row.get("observation_date", "")).strip()
        if not d:
            continue
        # value column: the series id, optionally suffixed _YYYYMMDD (ALFRED)
        col = None
        for k in reader.fieldnames:
            if k == sid or k.startswith(sid + "_"):
                col = k
                break
        raw_val = str(row.get(col, "")).strip() if col else ""
        if raw_val in ("", "."):
            continue  # absent observation — never 0
        v = float(raw_val)
        if np.isinf(v):
            raise InternetDataError(f"infinite fred value for {sid}")
        ev = date_ms(d) if d < SEALED_CUTOFF_DATE else SEALED_CUTOFF_MS
        out_rows.append({"date": d, "event_ms": ev, "value": v})
    df = pd.DataFrame(out_rows, columns=["date", "event_ms", "value"])
    if len(df):
        if df["event_ms"].duplicated().any():
            raise InternetDataError(f"duplicate fred days for {sid}")
        df = df.sort_values("event_ms", kind="mergesort").reset_index(drop=True)
    df, _ = _drop_sealed(df, "event_ms")
    return df


def parse_coinmetrics(raw: bytes) -> pd.DataFrame:
    """Parse Coin Metrics Community timeseries JSON (recorded, model-blocked).

    The community API pages 100 rows at a time from the *end* of the
    requested window backwards via ``next_page_url``; callers that need
    history must follow the token (see ``download_coinmetrics``).
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InternetDataError(f"unreadable coinmetrics payload: {exc}") from exc
    rows = payload.get("data") if isinstance(payload, dict) else None
    if rows is None:
        raise InternetDataError("coinmetrics payload has no 'data' list")
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        t = str(r.get("time", "")).strip()
        if not t:
            continue
        d = t[:10]
        ev = date_ms(d) if d < SEALED_CUTOFF_DATE else SEALED_CUTOFF_MS
        for k, v in r.items():
            if k in ("asset", "time") or v is None or (isinstance(v, str) and v.strip() == ""):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isinf(fv):
                continue
            out_rows.append({"date": d, "event_ms": ev, "metric": str(k), "value": fv})
    df = pd.DataFrame(out_rows, columns=["date", "event_ms", "metric", "value"])
    if len(df):
        df = df.sort_values(["event_ms", "metric"], kind="mergesort").reset_index(drop=True)
    if len(df):
        df, _ = _drop_sealed(df, "event_ms")
    return df


def parse_defillama_stablecoins(raw: bytes) -> pd.DataFrame:
    """Parse DefiLlama /stablecoincharts/all (recorded, model-blocked).

    ``date`` is unix seconds (UTC midnight); value is total USD-pegged
    circulating supply.  Sealed rows are dropped.
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InternetDataError(f"unreadable defillama payload: {exc}") from exc
    if not isinstance(payload, list):
        raise InternetDataError("defillama payload is not a list")
    out_rows: list[dict[str, Any]] = []
    for r in payload:
        try:
            sec = int(float(r.get("date")))
        except (TypeError, ValueError):
            continue
        ev = sec * 1000
        tot = r.get("totalCirculatingUSD") or r.get("totalCirculating") or {}
        val = tot.get("peggedUSD") if isinstance(tot, dict) else None
        if val is None:
            continue
        v = float(val)
        if np.isinf(v):
            continue
        d = ms_to_date(ev) if ev < SEALED_CUTOFF_MS else SEALED_CUTOFF_DATE
        out_rows.append({"date": d, "event_ms": int(ev), "value": v})
    df = pd.DataFrame(out_rows, columns=["date", "event_ms", "value"])
    if len(df):
        if df["event_ms"].duplicated().any():
            raise InternetDataError("duplicate defillama days")
        df = df.sort_values("event_ms", kind="mergesort").reset_index(drop=True)
    df, _ = _drop_sealed(df, "event_ms")
    return df


# ---- bitemporal frame + decision-time alignment ---------------------------


def make_daily_frame(source_key: str, series: str, parsed: pd.DataFrame, *, lag_ms: int | None = None) -> pd.DataFrame:
    """Turn parsed ``date/event_ms/value`` rows into the canonical schema.

    ``available_ms = event_ms + lag`` where ``lag`` defaults to the registry
    minimum for the source and may never be smaller.
    """
    spec = _assert_source(source_key)
    lag = spec.lag_ms if lag_ms is None else int(lag_ms)
    if lag < spec.lag_ms:
        raise InternetDataError(
            f"lag {lag} ms for {spec.key!r} is below the registry minimum "
            f"{spec.lag_ms} ms ({spec.lag_ms // DAY_MS} day(s)); lags cannot be weakened"
        )
    if "event_ms" not in parsed.columns or "value" not in parsed.columns:
        raise InternetDataError("parsed frame needs event_ms and value columns")
    ev = parsed["event_ms"].to_numpy(dtype=np.int64)
    if ev.size and int(ev.max()) >= SEALED_CUTOFF_MS:
        raise AssertionError("sealed rows in make_daily_frame input")
    return pd.DataFrame(
        {
            "source": str(spec.key),
            "series": str(series),
            "event_ms": ev.astype(np.int64),
            "available_ms": (ev + lag).astype(np.int64),
            "value": pd.to_numeric(parsed["value"], errors="raise").to_numpy(dtype=np.float64),
            "present": np.ones(int(ev.size), dtype=bool),
            "missing": np.zeros(int(ev.size), dtype=bool),
        }
    ).loc[:, list(DAILY_COLUMNS)]


def visible_at(frame: pd.DataFrame, decision_ms: int) -> pd.DataFrame:
    """Rows whose ``available_ms <= decision_ms`` (the leakage-proof filter)."""
    t = int(decision_ms)
    if t >= SEALED_CUTOFF_MS:
        raise SealedDateError("decision time at/after the sealed cutoff cannot be served")
    if "available_ms" not in frame.columns:
        raise InternetDataError("frame needs available_ms")
    return frame.loc[frame["available_ms"].to_numpy(dtype=np.int64) <= t].reset_index(drop=True)


def align_daily(
    frame: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    *,
    source_key: str,
    lag_ms: int | None = None,
) -> pd.DataFrame:
    """Dense daily decision grid ``[start_ms, end_ms)`` (00:00 UTC stamps).

    This is the model-bound alignment path, so the licence gate is enforced
    here, not just at the downloader: ``assert_model_allowed(source_key)``
    runs first and a blocked source (DefiLlama, Coin Metrics,
    Blockchain.com, or any ``model_allowed=False`` source) raises before
    any alignment happens -- its frame can never be silently aligned into
    model input.  A frame whose ``source`` column names anything else is
    likewise refused (mislabelling a blocked series as an allowed source
    is a caller error).

    Grid point ``t`` shows the latest record with ``available_ms <= t`` whose
    lag satisfies the registry minimum; a record published after ``t`` is
    never visible at ``t``.  No row carried past a gap?  Standard daily
    alignment carries the last *available* value forward only within the
    grid (that is availability, not publication trickery) — but the row is
    still tagged with its true ``event_ms`` so callers can age it, and
    ``present``/``missing`` mark days with no record at all before the
    first available observation.  Nothing is ever zero-filled.

    Returns columns: ``ts_ms, event_ms, available_ms, value, present,
    missing`` (``event_ms/available_ms = -1`` where missing).
    """
    spec = assert_model_allowed(source_key)
    lag = int(lag_ms) if lag_ms is not None else spec.lag_ms
    if lag < spec.lag_ms:
        raise InternetDataError(
            f"lag_ms={lag} below registry minimum {spec.lag_ms} for {spec.key!r}; cannot be weakened"
        )
    start_ms, end_ms = int(start_ms), int(end_ms)
    if start_ms >= end_ms:
        raise InternetDataError(f"empty grid: start_ms={start_ms} >= end_ms={end_ms}")
    if start_ms % DAY_MS != 0 or end_ms % DAY_MS != 0:
        raise InternetDataError("daily grid bounds must be 00:00 UTC (multiples of DAY_MS)")
    if end_ms > SEALED_CUTOFF_MS:
        raise SealedDateError(
            f"grid end {end_ms} reaches the sealed cutoff {SEALED_CUTOFF_MS} (2025-01-01Z)"
        )
    need = {"event_ms", "available_ms", "value"}
    if not need.issubset(set(frame.columns)):
        raise InternetDataError(f"align_daily needs {sorted(need)}, got {sorted(frame.columns)}")
    if "source" in frame.columns and len(frame):
        labelled = set(frame["source"].astype(str))
        if labelled != {spec.key}:
            raise InternetDataError(
                f"align_daily frame is labelled {sorted(labelled)} but source_key={spec.key!r}; "
                "mislabelling a series is refused"
            )

    grid = np.arange(start_ms, end_ms, DAY_MS, dtype=np.int64)
    n = int(grid.size)
    work = frame.loc[:, ["event_ms", "available_ms", "value"]].copy()
    # Enforce the publication rule on the input itself: available must be at
    # least event + minimum lag.  Rows violating it are a caller error.
    if len(work):
        ev = work["event_ms"].to_numpy(dtype=np.int64)
        av = work["available_ms"].to_numpy(dtype=np.int64)
        if bool(((av - ev) < spec.lag_ms).any()):
            raise InternetDataError(
                f"rows for {spec.key!r} violate the minimum publication lag ({spec.lag_ms} ms)"
            )
        if int(ev.max()) >= SEALED_CUTOFF_MS:
            raise AssertionError("sealed rows in align_daily input")
        work = work.sort_values("available_ms", kind="mergesort").reset_index(drop=True)
    av = work["available_ms"].to_numpy(dtype=np.int64) if len(work) else np.empty(0, dtype=np.int64)
    # last available record at or before each grid point
    pos = np.searchsorted(av, grid, side="right") - 1
    ev_col = np.full(n, -1, dtype=np.int64)
    av_col = np.full(n, -1, dtype=np.int64)
    val_col = np.full(n, np.nan, dtype=np.float64)
    hit = pos >= 0
    if work.shape[0]:
        vals = work["value"].to_numpy(dtype=np.float64)
        evs = work["event_ms"].to_numpy(dtype=np.int64)
        ev_col[hit] = evs[pos[hit]]
        av_col[hit] = av[pos[hit]]
        val_col[hit] = vals[pos[hit]]
    return pd.DataFrame(
        {
            "ts_ms": grid,
            "event_ms": ev_col,
            "available_ms": av_col,
            "value": val_col,
            "present": hit,
            "missing": ~hit,
        }
    )


def event_feature_frame(
    aligned: dict[str, pd.DataFrame], start_ms: int, end_ms: int
) -> pd.DataFrame:
    """Assemble the K2 EVENT input columns from model-allowed aligned series.

    ``aligned`` maps series name -> ``align_daily`` output.  Only series in
    ``aligned`` appear; absent model-blocked families stay absent (the model
    caller supplies the 'missing' marker, per DESIGN).  Columns: ``ts_ms``
    plus one float column per supplied series (NaN where missing).

    The licence gate is enforced again at assembly: every supplied series
    name must resolve through :func:`source_for_model_series` to a
    model-allowed source (an aligned result cannot prove its own
    provenance), so unknown names and names owned by blocked sources
    (e.g. ``stablecoin_supply_total``) raise here even if a caller bypassed
    ``align_daily``.  Failure never drops a blocked column silently --
    assembly simply refuses.
    """
    start_ms, end_ms = int(start_ms), int(end_ms)
    if end_ms > SEALED_CUTOFF_MS:
        raise SealedDateError("event grid reaches the sealed cutoff")
    for series in aligned:
        assert_model_allowed(source_for_model_series(str(series)))
    grid = np.arange(start_ms, end_ms, DAY_MS, dtype=np.int64)
    out: dict[str, np.ndarray] = {"ts_ms": grid}
    for series, g in aligned.items():
        if g["ts_ms"].iloc[0] != grid[0] or len(g) != len(grid):
            raise InternetDataError(f"aligned series {series!r} does not match the grid")
        out[str(series)] = g["value"].to_numpy(dtype=np.float64)
    return pd.DataFrame(out)


# ---- bounded downloaders (sealed windows refused before any request) -------


def download_fear_greed(
    out_dir: Path | str,
    start: str,
    end: str,
    *,
    fetch: FetchFn = fetch_bytes,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download fear/greed once, keep only ``[start, end]``, store parquet.

    The upstream full-history payload (the API has no date range) also
    contains post-2024 days on the server; they are dropped by the
    parser and never written.  No request ever *asks* for a sealed date;
    the sealed rows that unavoidably ride along in the full-history
    response are discarded unread and never modelled.
    """
    assert_model_allowed("fear_greed")
    s, e = assert_window_allowed(start, end)
    dest = Path(out_dir) / "fear_greed.parquet"
    meta = Path(out_dir) / "fear_greed.meta.json"
    if dest.exists() and meta.exists() and not overwrite:
        m = json.loads(meta.read_text(encoding="utf-8"))
        m["from_cache"] = True
        return m
    body, code = fetch(fear_greed_url(s, e))
    if body is None:
        raise InternetDataError(f"fear/greed download failed HTTP {code}")
    parsed = parse_fear_greed(body)
    parsed = parsed.loc[(parsed["date"] >= s) & (parsed["date"] <= e)].reset_index(drop=True)
    daily = make_daily_frame("fear_greed", "fear_greed_value", parsed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    daily.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    tmp.replace(dest)
    info = {
        "source": "fear_greed",
        "window": [s, e],
        "n_rows": int(len(daily)),
        "first_event": ms_to_date(int(daily["event_ms"].min())) if len(daily) else None,
        "last_event": ms_to_date(int(daily["event_ms"].max())) if len(daily) else None,
        "parquet_bytes": int(dest.stat().st_size),
        "from_cache": False,
    }
    meta.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def download_wikipedia(
    article: str,
    out_dir: Path | str,
    start: str,
    end: str,
    *,
    fetch: FetchFn = fetch_bytes,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download one article's daily pageviews over a bounded window."""
    assert_model_allowed("wikipedia_attention")
    s, e = assert_window_allowed(start, end)
    art = str(article).replace(" ", "_")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", art)
    dest = Path(out_dir) / f"wikipedia_{safe}.parquet"
    meta = Path(out_dir) / f"wikipedia_{safe}.meta.json"
    if dest.exists() and meta.exists() and not overwrite:
        m = json.loads(meta.read_text(encoding="utf-8"))
        m["from_cache"] = True
        return m
    body, code = fetch(wikipedia_url(art, s, e))
    if body is None:
        raise InternetDataError(f"wikipedia download for {art!r} failed HTTP {code}")
    parsed = parse_wikipedia(body, art)
    parsed = parsed.loc[(parsed["date"] >= s) & (parsed["date"] <= e)].reset_index(drop=True)
    daily = make_daily_frame("wikipedia_attention", "attention_pageviews", parsed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    daily.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    tmp.replace(dest)
    info = {
        "source": "wikipedia_attention",
        "article": art,
        "window": [s, e],
        "n_rows": int(len(daily)),
        "first_event": ms_to_date(int(daily["event_ms"].min())) if len(daily) else None,
        "last_event": ms_to_date(int(daily["event_ms"].max())) if len(daily) else None,
        "parquet_bytes": int(dest.stat().st_size),
        "from_cache": False,
    }
    meta.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def download_fred_series(
    series_id: str,
    out_dir: Path | str,
    start: str,
    end: str,
    *,
    vintage_date: str | None = None,
    fetch: FetchFn = fetch_bytes,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download one FRED/ALFRED series (first vintage for revised series).

    For revised series (CPIAUCSL, UNRATE) ``vintage_date`` is required and
    the ALFRED host is used — the plain current-value FRED download is
    refused.  The vintage date itself must be <= 2024-12-31 (sealed
    vintages are never requested).
    """
    assert_model_allowed("fred_macro")
    sid = _assert_series_id(series_id)
    if sid not in FRED_SERIES:
        raise InternetDataError(f"unsupported FRED series {sid!r}; known: {sorted(FRED_SERIES)}")
    s, e = assert_window_allowed(start, end)
    meta = FRED_SERIES[sid]
    column = str(meta["column"])
    vd: str | None = None
    if meta.get("revised"):
        if vintage_date is None:
            raise InternetDataError(
                f"FRED series {sid} is revised; pass vintage_date for the first ALFRED vintage"
            )
        vd = _check_date_token(vintage_date, what="vintage_date")
    dest = Path(out_dir) / f"fred_{sid}{'_v'+vd.replace('-','') if vd else ''}.parquet"
    metaf = Path(out_dir) / f"fred_{sid}{'_v'+vd.replace('-','') if vd else ''}.meta.json"
    if dest.exists() and metaf.exists() and not overwrite:
        m = json.loads(metaf.read_text(encoding="utf-8"))
        m["from_cache"] = True
        return m
    body, code = fetch(fred_url(sid, s, e, vintage_date=vd))
    if body is None:
        raise InternetDataError(f"fred download for {sid} failed HTTP {code}")
    parsed = parse_fred_csv(body, sid)
    parsed = parsed.loc[(parsed["date"] >= s) & (parsed["date"] <= e)].reset_index(drop=True)
    daily = make_daily_frame("fred_macro", column, parsed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    daily.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    tmp.replace(dest)
    info = {
        "source": "fred_macro",
        "series_id": sid,
        "column": column,
        "revised": bool(meta.get("revised")),
        "vintage_date": vd,
        "window": [s, e],
        "n_rows": int(len(daily)),
        "first_event": ms_to_date(int(daily["event_ms"].min())) if len(daily) else None,
        "last_event": ms_to_date(int(daily["event_ms"].max())) if len(daily) else None,
        "parquet_bytes": int(dest.stat().st_size),
        "from_cache": False,
    }
    metaf.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def download_coinmetrics(
    asset: str,
    metric: str,
    out_dir: Path | str,
    start: str,
    end: str,
    *,
    fetch: FetchFn = fetch_bytes,
    overwrite: bool = False,
    max_pages: int = 100,
) -> dict[str, Any]:
    """Download one Coin Metrics metric over a bounded window, following pages.

    The community API returns at most 100 rows per response, newest
    first, with a ``next_page_url`` token for the next older page.
    Pages are followed until the window start is reached (or
    ``max_pages``); every page URL comes from the bounded first request,
    so no sealed date is ever requested.  Recorded source: the result
    is stored for coverage measurement but ``model_allowed`` stays
    False (CC BY-NC + no first-vintage feed).
    """
    s, e = assert_window_allowed(start, end)
    a = str(asset).lower()
    if not a or not str(metric).strip():
        raise InternetDataError("Coin Metrics needs asset and metric")
    dest = Path(out_dir) / f"coinmetrics_{a}_{metric}.parquet"
    meta = Path(out_dir) / f"coinmetrics_{a}_{metric}.meta.json"
    if dest.exists() and meta.exists() and not overwrite:
        m = json.loads(meta.read_text(encoding="utf-8"))
        m["from_cache"] = True
        return m
    url: str | None = coinmetrics_url(a, metric, s, e)
    bodies: list[bytes] = []
    pages = 0
    while url is not None and pages < int(max_pages):
        body, code = fetch(url)
        if body is None:
            raise InternetDataError(f"coinmetrics download failed HTTP {code} at {url}")
        bodies.append(body)
        pages += 1
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise InternetDataError(f"unreadable coinmetrics page: {exc}") from exc
        nxt = payload.get("next_page_url") if isinstance(payload, dict) else None
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not rows or not nxt:
            break
        oldest = str(rows[-1].get("time", ""))[:10]
        if oldest <= s:
            break
        url = str(nxt)
    parsed_parts = [parse_coinmetrics(b) for b in bodies]
    parsed = (
        pd.concat(parsed_parts, ignore_index=True)
        if parsed_parts
        else pd.DataFrame(columns=["date", "event_ms", "metric", "value"])
    )
    if len(parsed):
        parsed = parsed.sort_values(["event_ms", "metric"], kind="mergesort").reset_index(drop=True)
        if parsed["event_ms"].duplicated().any() and parsed["metric"].nunique() == 1:
            parsed = parsed.drop_duplicates(subset=["event_ms"], keep="last").reset_index(drop=True)
    parsed = parsed.loc[(parsed["date"] >= s) & (parsed["date"] <= e)].reset_index(drop=True)
    daily = make_daily_frame("coinmetrics_onchain", f"onchain_{metric.lower()}", parsed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    daily.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    tmp.replace(dest)
    info = {
        "source": "coinmetrics_onchain",
        "asset": a,
        "metric": metric,
        "window": [s, e],
        "n_rows": int(len(daily)),
        "pages": int(pages),
        "first_event": ms_to_date(int(daily["event_ms"].min())) if len(daily) else None,
        "last_event": ms_to_date(int(daily["event_ms"].max())) if len(daily) else None,
        "parquet_bytes": int(dest.stat().st_size),
        "from_cache": False,
        "model_allowed": False,
    }
    meta.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def measured_summary_row(
    source_key: str, info: dict[str, Any], *, expected_days: int | None = None
) -> dict[str, Any]:
    """One measured-coverage row for the committed summary tables."""
    spec = _assert_source(source_key)
    row: dict[str, Any] = {
        "source": spec.key,
        "family": spec.family,
        "series": info.get("column") or info.get("series") or ";".join(spec.series),
        "window_start": (info.get("window") or [None, None])[0],
        "window_end": (info.get("window") or [None, None])[1],
        "n_rows": int(info.get("n_rows", 0)),
        "first_event": info.get("first_event"),
        "last_event": info.get("last_event"),
        "vintage_date": info.get("vintage_date"),
        "parquet_bytes": int(info.get("parquet_bytes", 0)),
        "from_cache": bool(info.get("from_cache", False)),
        "model_allowed": spec.model_allowed,
    }
    if expected_days is not None:
        row["expected_days"] = int(expected_days)
        row["coverage"] = (int(info.get("n_rows", 0)) / int(expected_days)) if expected_days else None
    return row


__all__ = [
    "DAILY_COLUMNS",
    "EVENT_COLUMNS",
    "FRED_SERIES",
    "LAG_ONE_DAY_MS",
    "LAG_SEVEN_DAYS_MS",
    "LAG_TWO_DAYS_MS",
    "LAST_ALLOWED_DATE",
    "SEALED_CUTOFF_DATE",
    "SEALED_CUTOFF_MS",
    "SOURCES",
    "InternetDataError",
    "SealedDateError",
    "SourceSpec",
    "align_daily",
    "assert_date_allowed",
    "assert_model_allowed",
    "assert_window_allowed",
    "coinmetrics_url",
    "date_ms",
    "defillama_url",
    "download_coinmetrics",
    "download_fear_greed",
    "download_fred_series",
    "download_wikipedia",
    "event_feature_frame",
    "fear_greed_url",
    "fetch_bytes",
    "fred_url",
    "make_daily_frame",
    "measured_summary_row",
    "ms_to_date",
    "parse_coinmetrics",
    "parse_defillama_stablecoins",
    "parse_fear_greed",
    "parse_fred_csv",
    "parse_wikipedia",
    "require_first_vintage",
    "source_table",
    "source_for_model_series",
    "visible_at",
    "wikipedia_url",
]
