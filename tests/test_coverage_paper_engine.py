"""Paper engine against a Binance-like fake client: funding window regression and failure paths.

Binance returns the OLDEST ``limit`` rows of a window when ``startTime`` is given, so a limit smaller
than the window silently drops the most recent funding events.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, get_strategy_preset
from trade.engine.paper import FIRST_LIVE_STEP_MS, HOUR_MS, PaperTradingEngine
from trade.portfolio.rounding import SymbolSpec

DAY_MS = 24 * HOUR_MS
NOW_MS = FIRST_LIVE_STEP_MS + 20 * DAY_MS
REF_MS = NOW_MS - 5 * 60_000  # pinned 01:00 UTC
SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
RATE = 1e-4


class _BinanceLikeClient:
    """Fake client reproducing Binance semantics: ascending rows from startTime, first ``limit`` only."""

    def __init__(self, funding_interval_h: int) -> None:
        self.interval_h = funding_interval_h

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {s: SymbolSpec(symbol=s) for s in SYMS}

    def fetch_24h_tickers(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": list(SYMS), "quoteVolume": [3e9, 2e9, 1e9]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        return {s: (99.99, 100.01, 100.0) for s in SYMS}

    @staticmethod
    def _bars(limit: int, start_time_ms: int) -> np.ndarray:
        first = -(-int(start_time_ms) // HOUR_MS) * HOUR_MS
        return np.arange(first, REF_MS, HOUR_MS, dtype=np.int64)[:limit]

    def fetch_klines(self, symbol, interval="1h", limit=800, *, drop_unclosed=True, now_ms=None, start_time_ms=None):
        t = self._bars(limit, start_time_ms)
        # Deterministic per-symbol path ending exactly at the 100.0 book mid
        k = (REF_MS - t) / HOUR_MS
        phase = SYMS.index(symbol)
        close = 100.0 * np.exp(0.004 * np.sin(k / (7.0 + phase)) - 0.0002 * (k - 1.0))
        return pd.DataFrame({
            "open_time": t, "close_time": t + HOUR_MS - 1,
            "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
            "volume": np.full(len(t), 1_000.0),
        })

    def fetch_premium_klines(self, symbol, interval="1h", limit=200, *, now_ms=None, start_time_ms=None):
        t = self._bars(limit, start_time_ms)
        return pd.DataFrame({"open_time": t, "premium_close": np.full(len(t), 1e-4)})

    def fetch_funding_rates(self, symbol, limit=200, *, start_time_ms=None):
        step = self.interval_h * HOUR_MS
        first = -(-int(start_time_ms) // step) * step
        t = np.arange(first, REF_MS + 1, step, dtype=np.int64)[:limit]
        return pd.DataFrame({"fundingTime": t, "fundingRate": np.full(len(t), RATE)})


@pytest.mark.parametrize("preset", ["k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"])
@pytest.mark.parametrize("interval_h", [1, 4, 8])
def test_every_settlement_since_last_step_is_accrued(tmp_path: Path, preset: str, interval_h: int) -> None:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset(preset),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=_BinanceLikeClient(interval_h),  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    qty = 10.0
    eng.state_path.write_text(json.dumps({
        "profile": eng.profile, "equity_usdt": 10_000.0,
        "positions": {"SOLUSDT": qty}, "last_marks": {"SOLUSDT": 100.0},
        "last_step_ms": REF_MS - DAY_MS,
    }), encoding="utf-8")

    ev = eng.step(dry_run=True, now_ms=NOW_MS)

    assert ev["fetch_errors"] == {}
    n_events = sum(1 for h in range(24) if ((REF_MS - h * HOUR_MS) // HOUR_MS) % interval_h == 0)
    assert n_events == 24 // interval_h
    # Long pays when the rate is positive
    assert ev["funding_income_usdt"] == pytest.approx(-qty * 100.0 * RATE * n_events, abs=1e-6)


# --- Failure paths: every degraded input must be handled explicitly, never silently ---


class _FaultyClient(_BinanceLikeClient):
    """Client failing a chosen endpoint for a chosen symbol, optionally hiding order books."""

    def __init__(self, *, fail: tuple[str, str] | None = None, no_book: str | None = None) -> None:
        super().__init__(8)
        self.fail = fail
        self.no_book = no_book

    def _maybe_fail(self, kind: str, symbol: str) -> None:
        if self.fail == (kind, symbol):
            raise ConnectionError(f"{kind} down")

    def fetch_book_tickers(self):
        return {s: v for s, v in super().fetch_book_tickers().items() if s != self.no_book}

    def fetch_klines(self, symbol, interval="1h", limit=800, *, drop_unclosed=True, now_ms=None, start_time_ms=None):
        self._maybe_fail("klines", symbol)
        return super().fetch_klines(symbol, interval, limit, drop_unclosed=drop_unclosed, now_ms=now_ms, start_time_ms=start_time_ms)

    def fetch_premium_klines(self, symbol, interval="1h", limit=200, *, now_ms=None, start_time_ms=None):
        self._maybe_fail("premium", symbol)
        return super().fetch_premium_klines(symbol, interval, limit, now_ms=now_ms, start_time_ms=start_time_ms)

    def fetch_funding_rates(self, symbol, limit=200, *, start_time_ms=None):
        self._maybe_fail("funding", symbol)
        return super().fetch_funding_rates(symbol, limit, start_time_ms=start_time_ms)


def _engine(tmp_path: Path, client: object, *, qty: float = 0.0, last_mark: float = 100.0, **state: object) -> PaperTradingEngine:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1_c3_house_static_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=client,  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    eng.state_path.write_text(json.dumps({
        "profile": eng.profile, "equity_usdt": 10_000.0,
        "positions": {"SOLUSDT": qty} if qty else {},
        "last_marks": {"SOLUSDT": last_mark} if qty else {},
        "last_step_ms": REF_MS - DAY_MS, **state,
    }), encoding="utf-8")
    return eng


def _actions(ev: dict, sym: str = "SOLUSDT") -> list[str]:
    return [o["action"] for o in ev["orders"] if o["symbol"] == sym]


def test_funding_outage_is_recorded(tmp_path: Path) -> None:
    ev = _engine(tmp_path, _FaultyClient(fail=("funding", "SOLUSDT")), qty=1.0).step(dry_run=True, now_ms=NOW_MS)
    assert ev["fetch_errors"] == {"funding_roll:SOLUSDT": "ConnectionError", "funding:SOLUSDT": "ConnectionError"}
    assert ev["funding_income_usdt"] == 0.0


def test_premium_outage_is_recorded(tmp_path: Path) -> None:
    ev = _engine(tmp_path, _FaultyClient(fail=("premium", "SOLUSDT"))).step(dry_run=True, now_ms=NOW_MS)
    assert ev["fetch_errors"] == {"premium_roll:SOLUSDT": "ConnectionError"}


def test_missing_btc_blocks_new_risk_and_exits_held(tmp_path: Path) -> None:
    ev = _engine(tmp_path, _FaultyClient(fail=("klines", "BTCUSDT")), qty=1.0).step(dry_run=True, now_ms=NOW_MS)
    assert ev["fetch_errors"] == {"BTCUSDT": "ConnectionError"}
    assert ev["signals"] == {}
    assert _actions(ev) == ["FORCED_EXIT"]
    assert ev["positions"] == {}


def test_missing_book_marks_at_last_closed_bar_and_exits(tmp_path: Path) -> None:
    client = _FaultyClient(no_book="SOLUSDT")
    last_close = float(client.fetch_klines("SOLUSDT", start_time_ms=REF_MS - 24 * HOUR_MS)["close"].iloc[-1])
    ev = _engine(tmp_path, client, qty=1.0, last_mark=90.0).step(dry_run=True, now_ms=NOW_MS)
    (order,) = [o for o in ev["orders"] if o["symbol"] == "SOLUSDT"]
    assert order["action"] == "FORCED_EXIT"
    assert order["price"] == pytest.approx(last_close)


def test_liquidation_closes_everything(tmp_path: Path) -> None:
    # 1000 coins marked 109.5 -> 100: equity 10,000 - 9,500 = 500 < 1% maintenance on 100,000
    ev = _engine(tmp_path, _FaultyClient(), qty=1_000.0, last_mark=109.5).step(dry_run=True, now_ms=NOW_MS)
    assert ev["liquidated"] is True
    assert _actions(ev) == ["LIQUIDATE"]
    assert ev["positions"] == {}
    assert 0.0 <= ev["equity_after_usdt"] < 500.0


def test_daily_loss_breaker_flattens_without_reentry(tmp_path: Path) -> None:
    breaker = {"limit_frac": 0.25, "current_day_id": (REF_MS - DAY_MS) // DAY_MS, "day_start_equity": 10_000.0}
    ev = _engine(tmp_path, _FaultyClient(), qty=100.0, last_mark=130.0, breaker=breaker).step(dry_run=True, now_ms=NOW_MS)
    assert ev["breaker_halted"] is True and ev["liquidated"] is False
    assert [o["action"] for o in ev["orders"]] == ["CLOSE_RISK"]
    assert ev["positions"] == {}


def test_no_new_positions_when_gross_cap_is_used_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A kept position above g_max leaves zero room, so new entries must be refused."""
    monkeypatch.setattr("trade.engine.paper.vol_norm_weights", lambda s, *a, **k: np.full(len(s), 0.5))
    monkeypatch.setattr(
        "trade.engine.paper.compute_no_trade_buffer",
        lambda w, *a, **k: np.array([0.0, 0.0, 10.0]),  # BTC/ETH want to trade, held SOL stays
    )
    ev = _engine(tmp_path, _FaultyClient(), qty=210.0).step(dry_run=True, now_ms=NOW_MS)
    assert ev["universe_symbols"] == list(SYMS)
    assert ev["positions"] == {"SOLUSDT": 210.0}
    assert ev["orders"] == []


def test_same_day_rerun_is_idempotent(tmp_path: Path) -> None:
    eng = _engine(tmp_path, _FaultyClient(), qty=1.0)
    first = eng.step(now_ms=NOW_MS)
    before = eng.state_path.read_bytes(), eng.ledger_path.read_bytes()
    again = eng.step(now_ms=NOW_MS + HOUR_MS)
    assert first["idempotent_skip"] is False and again["idempotent_skip"] is True
    assert again["reason"] == "ref_ms <= last_step_ms"  # skipped before any network call
    assert (eng.state_path.read_bytes(), eng.ledger_path.read_bytes()) == before


def test_engine_refuses_to_start_if_live_orders_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trade.engine.paper.LIVE_ORDERS_DISABLED", False)
    with pytest.raises(RuntimeError, match="LIVE_ORDERS_DISABLED"):
        _engine(tmp_path, _FaultyClient())
