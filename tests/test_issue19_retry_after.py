"""Issue #19: Binance clients must honour Retry-After, cap waits, never retry 451.

Offline contract tests with fake HTTP sessions / fake urlopen (zero network).
Covers the live paper client (binance_public), both archive downloaders
(minute_klines, open_interest) and the paper engine's fetch_errors ledger.
"""

from __future__ import annotations

import json
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest
import requests

from trade.config import AccountConfig, get_strategy_preset
from trade.data.binance_public import (
    MAX_RETRY_AFTER_S,
    BinanceGeoBlockedError,
    BinancePublicClient,
)
from trade.engine.paper import FIRST_LIVE_STEP_MS, HOUR_MS, PaperTradingEngine
from trade.portfolio.rounding import SymbolSpec

DAY_MS = 24 * HOUR_MS
NOW_MS = FIRST_LIVE_STEP_MS + 20 * DAY_MS
REF_MS = NOW_MS - 5 * 60_000  # pinned 01:00 UTC

# --------------------------------------------------------------------------
# 1) Live paper client: binance_public
# --------------------------------------------------------------------------


class _Resp:
    def __init__(self, payload: Any = None, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.payload, self.status_code = payload, status
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self  # type: ignore[attr-defined]  # real requests does this
            raise err

    def json(self) -> Any:
        return self.payload


class _Session:
    """Replays queued responses; the last one repeats."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kw: Any) -> _Resp:
        self.calls.append({"url": url, **kw})
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


def _client(*responses: Any) -> tuple[BinancePublicClient, _Session]:
    c = BinancePublicClient()
    sess = _Session(*responses)
    c._session = sess  # type: ignore[assignment]
    return c, sess


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    out: list[float] = []
    monkeypatch.setattr("trade.data.binance_public.time.sleep", out.append)
    return out


@pytest.mark.parametrize("status", [418, 429])
def test_retry_after_header_is_honoured(status: int, sleeps: list[float]) -> None:
    c, sess = _client(_Resp(status=status, headers={"Retry-After": "7"}), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert len(sess.calls) == 2
    assert sleeps == [7.0]


@pytest.mark.parametrize("status", [418, 429])
@pytest.mark.parametrize("header", ["120", "3600"])
def test_retry_after_is_capped(status: int, header: str, sleeps: list[float]) -> None:
    c, sess = _client(_Resp(status=status, headers={"Retry-After": header}), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert sleeps == [float(MAX_RETRY_AFTER_S)]


def test_missing_retry_after_falls_back_to_backoff(sleeps: list[float]) -> None:
    c, _ = _client(_Resp(status=429), _Resp(status=429), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize("bad", ["soon", "-5", ""])
def test_unusable_retry_after_falls_back_to_backoff(bad: str, sleeps: list[float]) -> None:
    c, _ = _client(_Resp(status=429, headers={"Retry-After": bad}), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert sleeps == [0.5]


def test_retry_after_http_date_is_honoured(sleeps: list[float]) -> None:
    import time
    from email.utils import formatdate

    when = formatdate(time.time() + 9, usegmt=True)
    c, _ = _client(_Resp(status=429, headers={"Retry-After": when}), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert len(sleeps) == 1 and 5.0 <= sleeps[0] <= 9.0


def test_451_is_never_retried_and_raises_clear_error(sleeps: list[float]) -> None:
    c, sess = _client(_Resp(status=451, headers={"Retry-After": "3"}))
    with pytest.raises(BinanceGeoBlockedError, match="451"):
        c._get_json("/fapi/v1/klines")
    assert len(sess.calls) == 1
    assert sleeps == []


def test_geo_blocked_error_is_an_http_error(sleeps: list[float]) -> None:
    # Existing callers catching HTTPError must still see the failure.
    c, _ = _client(_Resp(status=451))
    with pytest.raises(requests.HTTPError):
        c._get_json("/fapi/v1/klines")


@pytest.mark.parametrize("status", [418, 429])
def test_persistent_rate_limit_is_raised_after_bounded_attempts(status: int, sleeps: list[float]) -> None:
    c, sess = _client(_Resp(status=status, headers={"Retry-After": "2"}))
    with pytest.raises(requests.HTTPError, match=str(status)):
        c._get_json("/fapi/v1/klines")
    assert len(sess.calls) == c.max_retries
    assert sleeps == [2.0] * (c.max_retries - 1)


# --------------------------------------------------------------------------
# 2) Archive downloaders: fetch_bytes in minute_klines / open_interest
# --------------------------------------------------------------------------


def _hdrs(**kw: str) -> Message:
    m = Message()
    for k, v in kw.items():
        m[k.replace("_", "-")] = v
    return m


def _http_error(code: int, **headers: str) -> HTTPError:
    return HTTPError("https://data.binance.vision/x", code, f"HTTP {code}", _hdrs(**headers), None)


def _fake_urlopen(script: list[Any], calls: list[str]):
    def _open(req: Any, timeout: float = 0.0) -> Any:
        calls.append(getattr(req, "full_url", str(req)))
        item = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(item, Exception):
            raise item
        return item

    return _open


class _OkResp:
    def __init__(self, body: bytes = b"data", status: int = 200) -> None:
        self._body, self.status = body, status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_OkResp":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


@pytest.fixture
def archive_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    out: list[float] = []
    import time as _time

    monkeypatch.setattr(_time, "sleep", out.append)
    return out


@pytest.mark.parametrize("module", ["trade.data.minute_klines", "trade.data.open_interest"])
@pytest.mark.parametrize("status", [418, 429])
def test_archive_retry_after_is_honoured(module: str, status: int, archive_sleeps: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    mod = pytest.importorskip(module.split(".")[-1]) if False else __import__(module, fromlist=["x"])
    calls: list[str] = []
    monkeypatch.setattr(mod, "urlopen", _fake_urlopen([_http_error(status, Retry_After="6"), _OkResp()], calls))
    body, code = mod.fetch_bytes("https://data.binance.vision/x.zip")
    assert (body, code) == (b"data", 200)
    assert len(calls) == 2
    assert archive_sleeps == [6.0]


@pytest.mark.parametrize("module", ["trade.data.minute_klines", "trade.data.open_interest"])
def test_archive_451_is_not_retried_and_recorded(module: str, archive_sleeps: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    mod = __import__(module, fromlist=["x"])
    calls: list[str] = []
    monkeypatch.setattr(mod, "urlopen", _fake_urlopen([_http_error(451, Retry_After="3")], calls))
    body, code = mod.fetch_bytes("https://data.binance.vision/x.zip")
    assert body is None and code == 451
    assert len(calls) == 1
    assert archive_sleeps == []


@pytest.mark.parametrize("module", ["trade.data.minute_klines", "trade.data.open_interest"])
def test_archive_persistent_429_is_bounded(module: str, archive_sleeps: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    mod = __import__(module, fromlist=["x"])
    calls: list[str] = []
    monkeypatch.setattr(mod, "urlopen", _fake_urlopen([_http_error(429, Retry_After="9999")], calls))
    body, code = mod.fetch_bytes("https://data.binance.vision/x.zip")
    assert body is None and code == 429
    assert len(calls) == 3
    assert archive_sleeps == [120.0, 120.0]


# --------------------------------------------------------------------------
# 3) Paper engine: failures land in fetch_errors, never swallowed
# --------------------------------------------------------------------------

SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


class _FakeClient:
    """Minimal fake: normal rows, chosen failures, book-less variant."""

    def __init__(self, *, fail: tuple[str, str] | None = None, fail_all_klines: str | None = None,
                 no_book: str | None = None, geo_block: bool = False,
                 fail_late_tickers: tuple[str, ...] = (), fail_0105: tuple[str, ...] = ()) -> None:
        self.fail, self.fail_all_klines = fail, fail_all_klines
        self.no_book, self.geo_block = no_book, geo_block
        self.fail_late_tickers, self.fail_0105 = fail_late_tickers, fail_0105

    def _check(self, kind: str, symbol: str) -> None:
        if self.geo_block:
            raise BinanceGeoBlockedError("HTTP 451 region restricted")
        if self.fail == (kind, symbol) or self.fail_all_klines == kind:
            raise requests.HTTPError(f"HTTP 429 rate limited ({kind} {symbol})")

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        self._check("exchange_info", "*")
        return {s: SymbolSpec(symbol=s) for s in SYMS}

    def fetch_24h_tickers(self):
        import pandas as pd

        self._check("tickers", "*")
        return pd.DataFrame({"symbol": list(SYMS), "quoteVolume": [3e9, 2e9, 1e9]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        self._check("book", "*")
        return {s: (99.99, 100.01, 100.0) for s in SYMS if s != self.no_book}

    def fetch_klines(self, symbol, interval="1h", limit=800, *, drop_unclosed=True, now_ms=None,
                     start_time_ms=None, end_time_ms=None):
        import numpy as np
        import pandas as pd

        # Late-run helpers read [ref-24h, ref) in 1h (tickers) and the exact
        # 01:05 1m slice; fail those phases per symbol when asked. The 01:05
        # slice is recognised by its exact 1-minute window ending at REF+6m.
        is_late_ticker = (
            interval == "1h"
            and start_time_ms is not None
            and end_time_ms is not None
            and end_time_ms == REF_MS - 1
            and start_time_ms == REF_MS - DAY_MS
        )
        is_0105 = (
            interval == "1m"
            and start_time_ms is not None
            and end_time_ms is not None
            and start_time_ms == REF_MS + 5 * 60_000
            and end_time_ms == REF_MS + 6 * 60_000 - 1
        )
        if is_0105 and symbol in self.fail_0105:
            raise requests.HTTPError(f"HTTP 429 rate limited (late 0105 {symbol})")
        if is_late_ticker and symbol in self.fail_late_tickers:
            raise requests.HTTPError(f"HTTP 429 rate limited (late tickers {symbol})")
        self._check("klines", symbol)
        start = int(start_time_ms) if start_time_ms is not None else REF_MS - 24 * HOUR_MS
        step = 60_000 if interval == "1m" else HOUR_MS
        first = -(-start // step) * step
        t = np.arange(first, REF_MS, step, dtype=np.int64)[:limit]
        if is_0105:
            # The engine needs the exact 01:05 candle row regardless of REF.
            t = np.array([REF_MS + 5 * 60_000], dtype=np.int64)
        close = np.full(len(t), 100.0)
        return pd.DataFrame({
            "open_time": t, "close_time": t + HOUR_MS - 1,
            "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
            "volume": np.full(len(t), 1_000.0), "quote_volume": np.full(len(t), 100_000.0),
        })

    def fetch_premium_klines(self, symbol, interval="1h", limit=200, *, now_ms=None, start_time_ms=None, end_time_ms=None):
        import numpy as np
        import pandas as pd

        self._check("premium", symbol)
        start = int(start_time_ms) if start_time_ms is not None else REF_MS - 24 * HOUR_MS
        first = -(-start // HOUR_MS) * HOUR_MS
        t = np.arange(first, REF_MS, HOUR_MS, dtype=np.int64)[:limit]
        return pd.DataFrame({"open_time": t, "premium_close": np.full(len(t), 1e-4)})

    def fetch_funding_rates(self, symbol, limit=200, *, start_time_ms=None, end_time_ms=None):
        import numpy as np
        import pandas as pd

        self._check("funding", symbol)
        step = 8 * HOUR_MS
        start = int(start_time_ms) if start_time_ms is not None else REF_MS - 24 * HOUR_MS
        first = -(-start // step) * step
        t = np.arange(first, REF_MS + 1, step, dtype=np.int64)[:limit]
        return pd.DataFrame({"fundingTime": t, "fundingRate": np.full(len(t), 1e-4)})


def _engine(tmp_path: Path, client: _FakeClient, *, qty: float = 0.0) -> PaperTradingEngine:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1_c3_house_static_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=client,  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    eng.state_path.write_text(json.dumps({
        "profile": eng.profile, "equity_usdt": 10_000.0,
        "positions": {"SOLUSDT": qty} if qty else {},
        "last_marks": {"SOLUSDT": 100.0} if qty else {},
        "last_step_ms": REF_MS - DAY_MS,
    }), encoding="utf-8")
    return eng


def test_engine_records_geo_block_without_a_step_event(tmp_path: Path) -> None:
    """A 451 on exchangeInfo must surface as an explicit skip event, not a bare crash."""
    ev = _engine(tmp_path, _FakeClient(geo_block=True)).step(dry_run=True, now_ms=NOW_MS)
    assert ev["skipped_fetch_fatal"] is True
    assert ev["fetch_errors"] == {"exchange_info": "BinanceGeoBlockedError"}
    assert ev["orders"] == []
    assert ev["positions"] == {}


def test_engine_records_top_level_fetch_failure(tmp_path: Path) -> None:
    client = _FakeClient(fail=("tickers", "*"))
    ev = _engine(tmp_path, client).step(dry_run=True, now_ms=NOW_MS)
    assert ev["skipped_fetch_fatal"] is True
    assert ev["fetch_errors"] == {"tickers_24h": "HTTPError"}


def test_engine_records_late_run_kline_failures_per_symbol(tmp_path: Path) -> None:
    """Late run pinned to 01:00 UTC; a watch-clock time after the grace makes it 'late'."""
    late_now = REF_MS + 2 * HOUR_MS  # > 15 min grace past the pinned 01:00 ref
    client = _FakeClient(fail_all_klines="klines")
    ev = _engine(tmp_path, client).step(dry_run=True, now_ms=late_now)
    # Every symbol that could not be read must be named in fetch_errors.
    assert ev["fetch_errors"], "late-run kline failures must reach fetch_errors"
    assert any(
        "late_" in k or k.endswith("USDT") for k in ev["fetch_errors"]
    ), dict(ev["fetch_errors"])


def test_engine_records_missing_late_price_reason(tmp_path: Path) -> None:
    """Late run with every late kline fetch failing must name the failure + missing symbols."""
    late_now = REF_MS + 2 * HOUR_MS
    client = _FakeClient(fail_all_klines="klines")
    ev = _engine(tmp_path, client).step(dry_run=True, now_ms=late_now)
    # Every late fetch failed, so the engine must take the explicit skip
    # branch and name both the underlying errors and the missing prices.
    assert ev.get("skipped_missing_late_price") is True, dict(ev.get("fetch_errors") or {})
    assert "late_0105_missing" in ev["fetch_errors"]
    assert any(k.startswith("late_0105:") for k in ev["fetch_errors"]), dict(ev["fetch_errors"])


def test_engine_late_success_records_late_ticker_failure(tmp_path: Path) -> None:
    """Late SUCCESS path: SOL ticker-phase failure must land in fetch_errors.

    Regression: `_late_errors` was only merged into the fatal skip event, so
    a step that proceeded emitted `fetch_errors: {}` despite the failure.
    """
    late_now = REF_MS + 2 * HOUR_MS
    client = _FakeClient(fail_late_tickers=("SOLUSDT",))
    ev = _engine(tmp_path, client).step(dry_run=True, now_ms=late_now)
    assert ev.get("late_run") is True
    assert ev.get("skipped_missing_late_price") is not True
    assert ev.get("skipped_fetch_fatal") is not True
    assert ev["fetch_errors"].get("late_tickers:SOLUSDT") == "HTTPError", dict(ev["fetch_errors"])
    # BTC/ETH prices were still fetched (step proceeded, not fatal) even
    # though the carry signal legitimately yields no valid symbols here.
    assert ev.get("signals") == {}


def test_engine_late_success_records_0105_failure(tmp_path: Path) -> None:
    """Late SUCCESS path: SOL 01:05 failure must land in fetch_errors (not fatal here).

    SOL is in the universe but not held, and BTC/ETH prices exist, so the
    step proceeds; the recorded error must still surface.
    """
    late_now = REF_MS + 2 * HOUR_MS
    client = _FakeClient(fail_0105=("SOLUSDT",))
    ev = _engine(tmp_path, client).step(dry_run=True, now_ms=late_now)
    assert ev.get("late_run") is True
    assert ev.get("skipped_missing_late_price") is not True
    assert ev.get("skipped_fetch_fatal") is not True
    assert ev["fetch_errors"].get("late_0105:SOLUSDT") == "HTTPError", dict(ev["fetch_errors"])


def test_engine_still_records_per_symbol_kline_failure_on_normal_run(tmp_path: Path) -> None:
    ev = _engine(tmp_path, _FakeClient(fail=("klines", "BTCUSDT")), qty=1.0).step(dry_run=True, now_ms=NOW_MS)
    assert ev["fetch_errors"] == {"BTCUSDT": "HTTPError"}
    assert ev["signals"] == {}
