"""Offline contract tests for the read-only Binance client (fake HTTP session, zero network)."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from trade.data.binance_public import BinancePublicClient

HOUR_MS = 3_600_000
T0 = 1_800_000_000_000 // HOUR_MS * HOUR_MS


class _Resp:
    def __init__(self, payload: Any = None, status: int = 200) -> None:
        self.payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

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


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trade.data.binance_public.time.sleep", lambda s: None)


def _client(*responses: Any) -> tuple[BinancePublicClient, _Session]:
    c = BinancePublicClient()
    sess = _Session(*responses)
    c._session = sess  # type: ignore[assignment]
    return c, sess


@pytest.mark.parametrize("url", ["http://fapi.binance.com", "https://evil.example", "https://u:p@fapi.binance.com"])
def test_untrusted_base_url_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        BinancePublicClient(base_url=url)


@pytest.mark.parametrize("path", ["/fapi/v1/order", "/fapi/v2/account", "/fapi/v1/openInterest"])
def test_non_whitelisted_path_never_reaches_network(path: str) -> None:
    c, sess = _client(_Resp({}))
    with pytest.raises(PermissionError):
        c._get_json(path)
    assert sess.calls == []


def test_transient_failure_recovers() -> None:
    c, sess = _client(requests.ConnectionError("x"), _Resp(status=500), _Resp({"ok": 1}))
    assert c._get_json("/fapi/v1/klines") == {"ok": 1}
    assert len(sess.calls) == 3


@pytest.mark.parametrize("status", [418, 429, 451, 500])
def test_persistent_http_error_is_raised_with_bounded_attempts(status: int) -> None:
    c, sess = _client(_Resp(status=status))
    with pytest.raises(requests.HTTPError, match=str(status)):
        c._get_json("/fapi/v1/klines")
    assert 1 <= len(sess.calls) <= c.max_retries


def test_redirect_is_never_followed() -> None:
    c, sess = _client(_Resp(status=302))
    with pytest.raises(PermissionError, match="Redirect blocked"):
        c._get_json("/fapi/v1/klines")
    assert all(call["allow_redirects"] is False for call in sess.calls)


def _sym(symbol: str = "SOLUSDT", **over: Any) -> dict[str, Any]:
    return {
        "symbol": symbol, "contractType": "PERPETUAL", "status": "TRADING", "quoteAsset": "USDT",
        "marginAsset": "USDT", "baseAsset": symbol[:-4], "underlyingSubType": [], "filters": [], **over,
    }


def test_exchange_info_keeps_only_live_crypto_usdt_perps() -> None:
    rows = [
        _sym("SOLUSDT"),
        _sym("BTCUSDT", underlyingSubType=["Crypto"]),
        _sym("AAAUSDT", contractType="CURRENT_QUARTER"),
        _sym("BBBUSDT", status="SETTLING"),
        _sym("CCCUSDT", quoteAsset="USDC"),
        _sym("DDDUSDT", marginAsset="BTC"),
        _sym("USDCUSDT"),
        _sym("TSLAUSDT", underlyingSubType=["Equity"]),
    ]
    c, _ = _client(_Resp({"symbols": rows}))
    assert set(c.fetch_exchange_info()) == {"SOLUSDT", "BTCUSDT"}


def test_exchange_info_parses_order_filters() -> None:
    filters = [
        {"filterType": "MIN_NOTIONAL", "notional": "20"},
        {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.02"},
        {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.1", "minQty": "0.3"},
    ]
    zero_market = [filters[1], {"filterType": "MARKET_LOT_SIZE", "stepSize": "0", "minQty": "0"}]
    c, _ = _client(_Resp({"symbols": [_sym("AUSDT", filters=filters), _sym("BUSDT", filters=zero_market)]}))
    specs = c.fetch_exchange_info()
    a, b = specs["AUSDT"], specs["BUSDT"]
    assert (a.min_notional, a.lot_step, a.lot_min_qty, a.mkt_lot_step, a.mkt_lot_min_qty) == (20.0, 0.01, 0.02, 0.1, 0.3)
    # A zero market step falls back to the regular lot filter
    assert (b.min_notional, b.mkt_lot_step, b.mkt_lot_min_qty) == (5.0, 0.01, 0.02)


def test_tickers_are_numeric_and_volume_sorted() -> None:
    c, _ = _client(_Resp([{"symbol": "A", "quoteVolume": "9"}, {"symbol": "B", "quoteVolume": "10"}]))
    assert c.fetch_24h_tickers()["symbol"].tolist() == ["B", "A"]  # string sort would give A first
    c, _ = _client(_Resp([]))
    assert c.fetch_24h_tickers().empty


def test_book_tickers_drop_unusable_quotes() -> None:
    def q(sym: str, bid: Any, ask: Any) -> dict[str, Any]:
        return {"symbol": sym, "bidPrice": bid, "askPrice": ask}

    c, _ = _client(_Resp([
        q("OK", "99", "101"), q("CROSSED", "101", "99"), q("ZERO", "0", "1"), q("NAN", "nan", "1"),
        q("TEXT", "x", "1"), q("NONE", None, "1"), {"symbol": "MISSING"},
    ]))
    assert c.fetch_book_tickers() == {"OK": (99.0, 101.0, 100.0)}


def _kline(i: int, close: str = "1") -> list[Any]:
    t = T0 + i * HOUR_MS
    return [t, "1", "1", "1", close, "5", t + HOUR_MS - 1, "5", 3, "2", "2", "0"]


def test_klines_drop_unclosed_dedupe_sort_and_respect_start() -> None:
    rows = [_kline(2), _kline(0), _kline(1, "7"), _kline(1, "8"), _kline(3)]
    c, sess = _client(_Resp(rows))
    now = T0 + 3 * HOUR_MS + 1  # bar 3 still open
    df = c.fetch_klines("solusdt", limit=10, now_ms=now, start_time_ms=T0 + HOUR_MS)
    assert df["open_time"].tolist() == [T0 + HOUR_MS, T0 + 2 * HOUR_MS]
    assert df["close"].tolist() == [8.0, 1.0]
    assert sess.calls[0]["params"] == {"symbol": "SOLUSDT", "interval": "1h", "limit": 10, "startTime": T0 + HOUR_MS}
    assert len(c.fetch_klines("SOLUSDT", drop_unclosed=False)) == 4


def test_bar_closing_exactly_now_is_not_used() -> None:
    c, _ = _client(_Resp([_kline(0)]))
    close_time = T0 + HOUR_MS - 1
    assert c.fetch_klines("SOLUSDT", now_ms=close_time).empty
    assert len(c.fetch_klines("SOLUSDT", now_ms=close_time + 1)) == 1


def test_premium_klines_only_closed_bars_after_start() -> None:
    c, sess = _client(_Resp([_kline(i, str(i)) for i in range(4)]))
    df = c.fetch_premium_klines("solusdt", now_ms=T0 + 3 * HOUR_MS, start_time_ms=T0 + HOUR_MS)
    assert df["premium_close"].tolist() == [1.0, 2.0]
    assert sess.calls[0]["params"]["startTime"] == T0 + HOUR_MS


def test_funding_rates_sorted_numeric_and_after_start() -> None:
    rows = [{"fundingTime": T0 + i * HOUR_MS, "fundingRate": f"0.000{i}"} for i in (3, 1, 2)]
    c, sess = _client(_Resp(rows))
    df = c.fetch_funding_rates("solusdt", start_time_ms=T0 + 2 * HOUR_MS)
    assert df["fundingRate"].tolist() == [0.0002, 0.0003]
    assert sess.calls[0]["params"]["startTime"] == T0 + 2 * HOUR_MS


def test_empty_history_is_empty_not_an_error() -> None:
    c, _ = _client(_Resp([]))
    assert c.fetch_klines("X").empty
    assert c.fetch_premium_klines("X").empty
    assert c.fetch_funding_rates("X").empty


def test_end_time_is_sent_and_enforced_on_all_history_endpoints() -> None:
    """Late runs must never see bars or settlements after the requested end."""
    end = T0 + HOUR_MS
    far = T0 + 100 * HOUR_MS
    c, sess = _client(_Resp([_kline(i) for i in range(4)]))
    assert c.fetch_klines("X", now_ms=far, end_time_ms=end)["open_time"].tolist() == [T0, end]
    assert c.fetch_premium_klines("X", now_ms=far, end_time_ms=end)["open_time"].tolist() == [T0, end]
    c2, sess2 = _client(_Resp([{"fundingTime": T0 + i * HOUR_MS, "fundingRate": "0"} for i in range(4)]))
    assert c2.fetch_funding_rates("X", end_time_ms=end)["fundingTime"].tolist() == [T0, end]
    assert [call["params"]["endTime"] for call in sess.calls + sess2.calls] == [end] * 3
