"""STRICTLY READ-ONLY public Binance USDT-M Futures REST market-data client.

Safety invariants:
- HTTP GET only (zero POST/PUT/DELETE).
- Unauthenticated public endpoints only (zero API keys, zero HMAC signatures, zero order routes).
- ``fetch_klines`` drops the in-progress unclosed bar strictly (``close_time < now_ms``)
  so live paper trading respects ``<= t`` close causality.
- Zero Open Interest endpoints.
"""

from __future__ import annotations

import math
import time
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from trade.portfolio.rounding import SymbolSpec

PUBLIC_BASE_URL: str = "https://fapi.binance.com"
_ALLOWED_HOSTS: frozenset[str] = frozenset({"fapi.binance.com"})

_ALLOWED_PATHS: frozenset[str] = frozenset(
    {
        "/fapi/v1/exchangeInfo",
        "/fapi/v1/ticker/24hr",
        "/fapi/v1/ticker/bookTicker",
        "/fapi/v1/klines",
        "/fapi/v1/premiumIndexKlines",
        "/fapi/v1/markPriceKlines",
        "/fapi/v1/fundingRate",
    }
)

_STABLE_BASES: frozenset[str] = frozenset({"USDC", "BUSD", "TUSD", "USDP", "FDUSD", "DAI", "USD1"})

# Retry-After handling (issue #19): Binance answers 429 (rate limit) and 418
# (IP auto-ban) with a Retry-After header; honouring it stops a ban/escalation.
# Waits are capped so a hostile or broken header cannot stall a daily paper step.
MAX_RETRY_AFTER_S: float = 120.0
_RATE_LIMIT_STATUSES: frozenset[int] = frozenset({418, 429})


class BinanceGeoBlockedError(requests.HTTPError):
    """HTTP 451: the service is unavailable from this region. Never retried.

    A geo-block will not clear by waiting, and re-asking only risks looking
    like evasion. It is a subclass of ``requests.HTTPError`` so existing
    callers that catch HTTP errors keep working.
    """


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse a ``Retry-After`` header (delay-seconds or HTTP-date) to seconds.

    Returns ``None`` when the header is missing or unusable. Negative or
    non-numeric values never produce a wait.
    """
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")  # type: ignore[attr-defined]
    except Exception:
        return None
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        secs = float(text)
    except ValueError:
        # HTTP-date form of Retry-After.
        try:
            from email.utils import parsedate_to_datetime

            when = parsedate_to_datetime(text)
        except Exception:
            return None
        if when is None:
            return None
        from datetime import datetime, timezone

        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        secs = (when - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(secs) or secs < 0:
        return None
    return secs


class BinancePublicClient:
    """Read-only HTTP GET client for public Binance USDT-M perpetual market data."""

    def __init__(self, base_url: str = PUBLIC_BASE_URL, timeout_s: float = 15.0, max_retries: int = 3) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_HOSTS or parsed.username is not None or parsed.password is not None:
            raise ValueError(f"base_url must be https:// on allowed public host {_ALLOWED_HOSTS}, got {base_url!r}")
        self.base_url: str = base_url.rstrip("/")
        self.timeout_s: float = float(timeout_s)
        self.max_retries: int = int(max_retries)
        self._session = requests.Session()
        self._session.trust_env = False
        self._session.headers.update({"User-Agent": "trade-paper-readonly/0.1"})

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if path not in _ALLOWED_PATHS:
            raise PermissionError(f"Blocked non-whitelisted endpoint: {path!r}")
        url = f"{self.base_url}{path}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout_s, allow_redirects=False)
                if 300 <= resp.status_code < 400:
                    raise PermissionError(f"Redirect blocked for security on {url!r}: HTTP {resp.status_code}")
                if resp.status_code == 451:
                    # Region block: fail fast, never retry (issue #19).
                    raise BinanceGeoBlockedError(
                        f"HTTP 451 geo-blocked on {url!r}: service unavailable from this region"
                    )
                resp.raise_for_status()
                return resp.json()
            except BinanceGeoBlockedError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    wait = self._wait_seconds(exc, attempt)
                    if wait > 0:
                        time.sleep(wait)
        assert last_err is not None
        raise last_err

    def _wait_seconds(self, exc: Exception, attempt: int) -> float:
        """Seconds to wait before the next attempt for a failed request.

        418/429 honour ``Retry-After`` (capped at ``MAX_RETRY_AFTER_S``);
        everything else keeps the short exponential backoff.
        """
        backoff = 0.5 * (2**attempt)
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
        if isinstance(status, int) and status in _RATE_LIMIT_STATUSES:
            retry_after = _retry_after_seconds(getattr(resp, "headers", None))
            if retry_after is not None:
                return min(retry_after, MAX_RETRY_AFTER_S)
        return backoff

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        """Return pure-crypto live TRADING USDT-M PERPETUAL symbol specs."""
        data = self._get_json("/fapi/v1/exchangeInfo")
        specs: dict[str, SymbolSpec] = {}
        for row in data.get("symbols", []):
            if row.get("contractType") != "PERPETUAL":
                continue
            if row.get("status") != "TRADING":
                continue
            if row.get("quoteAsset") != "USDT" or row.get("marginAsset") != "USDT":
                continue
            base = str(row.get("baseAsset", "")).upper()
            if base in _STABLE_BASES:
                continue
            subtypes = [str(s) for s in row.get("underlyingSubType", [])]
            if subtypes and not any(s.lower() == "crypto" for s in subtypes):
                continue

            min_notional = 5.0
            lot_step = 0.001
            lot_min_qty = 0.001
            mkt_step = 0.001
            mkt_min_qty = 0.001
            for flt in row.get("filters", []):
                ft = flt.get("filterType")
                if ft == "MIN_NOTIONAL":
                    min_notional = float(flt.get("notional", 5.0))
                elif ft == "LOT_SIZE":
                    lot_step = float(flt.get("stepSize", 0.001))
                    lot_min_qty = float(flt.get("minQty", 0.001))
                elif ft == "MARKET_LOT_SIZE":
                    mkt_step = float(flt.get("stepSize", lot_step))
                    mkt_min_qty = float(flt.get("minQty", lot_min_qty))

            sym = str(row["symbol"])
            specs[sym] = SymbolSpec(
                symbol=sym,
                min_notional=min_notional,
                lot_step=lot_step,
                mkt_lot_step=mkt_step if mkt_step > 0 else lot_step,
                lot_min_qty=lot_min_qty,
                mkt_lot_min_qty=mkt_min_qty if mkt_min_qty > 0 else lot_min_qty,
            )
        return specs

    def fetch_24h_tickers(self) -> pd.DataFrame:
        """Return 24h ticker summary DataFrame sorted by quoteVolume descending."""
        rows = self._get_json("/fapi/v1/ticker/24hr")
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        for col in ("lastPrice", "quoteVolume", "volume", "priceChangePercent"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_values("quoteVolume", ascending=False).reset_index(drop=True)

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        """Return ``symbol -> (bid, ask, mid)`` from top-of-book quotes."""
        rows = self._get_json("/fapi/v1/ticker/bookTicker")
        out: dict[str, tuple[float, float, float]] = {}
        for r in rows:
            sym = str(r.get("symbol", ""))
            try:
                bid = float(r["bidPrice"])
                ask = float(r["askPrice"])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask > 0.0 and bid <= ask:
                out[sym] = (bid, ask, 0.5 * (bid + ask))
        return out

    def fetch_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 1000,
        *,
        drop_unclosed: bool = True,
        now_ms: int | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pd.DataFrame:
        """Fetch public klines and drop any in-progress unclosed bar."""
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": int(limit)}
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        rows = self._get_json("/fapi/v1/klines", params=params)
        cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_volume", "taker_buy_quote_volume", "ignore",
        ]
        df = pd.DataFrame(rows, columns=cols)
        if df.empty:
            return df
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        for c in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
        if start_time_ms is not None:
            df = df[df["open_time"] >= int(start_time_ms)].reset_index(drop=True)
        if end_time_ms is not None:
            df = df[df["open_time"] <= int(end_time_ms)].reset_index(drop=True)
        if drop_unclosed:
            ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
            df = df[df["close_time"] < ref_ms].reset_index(drop=True)
        return df

    def fetch_premium_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 1000,
        *,
        now_ms: int | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pd.DataFrame:
        """Fetch closed premium-index klines."""
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": int(limit)}
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        rows = self._get_json("/fapi/v1/premiumIndexKlines", params=params)
        if not rows:
            return pd.DataFrame(columns=["open_time", "premium_close"])
        df = pd.DataFrame(rows).iloc[:, :7]
        df.columns = ["open_time", "premium_open", "premium_high", "premium_low", "premium_close", "ignore", "close_time"]
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        df["premium_close"] = pd.to_numeric(df["premium_close"], errors="coerce")
        if start_time_ms is not None:
            df = df[df["open_time"] >= int(start_time_ms)]
        if end_time_ms is not None:
            df = df[df["open_time"] <= int(end_time_ms)]
        ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        return df[df["close_time"] < ref_ms][["open_time", "premium_close"]].reset_index(drop=True)

    def fetch_funding_rates(
        self,
        symbol: str,
        limit: int = 200,
        *,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pd.DataFrame:
        """Fetch historical settled funding rates (sign: + = long pays short)."""
        params: dict[str, Any] = {"symbol": symbol.upper(), "limit": int(limit)}
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        rows = self._get_json("/fapi/v1/fundingRate", params=params)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["fundingTime"] = df["fundingTime"].astype("int64")
        df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
        if start_time_ms is not None:
            df = df[df["fundingTime"] >= int(start_time_ms)]
        if end_time_ms is not None:
            df = df[df["fundingTime"] <= int(end_time_ms)]
        return df.sort_values("fundingTime").reset_index(drop=True)
