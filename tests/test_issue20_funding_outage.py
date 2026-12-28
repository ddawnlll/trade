"""Issue #20: a >240h engine outage must not drop funding settlements.

Binance returns the OLDEST ``limit`` rows of a window when ``startTime`` is
given, so the accrual window must reach back to the last processed step
(``last_step_ms``) and be read in pages of at most 1000 rows. These tests use
a Binance-like fake (oldest-first, ``limit``-capped) over a 15-day outage and
pin the normal 1-day behaviour so the fix cannot change ordinary days.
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
RATE = 1e-4
QTY = 10.0
SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


class _OutageClient:
    """Binance-like fake: ascending rows from startTime, first ``limit`` only.

    Funding events sit on exact multiples of the interval from the epoch, so
    event counts over any whole-day gap are exact. ``REF_MS`` tracks the
    engine's current step so klines always end at the pinned 01:00 UTC close.
    """

    def __init__(self, funding_interval_h: int) -> None:
        self.interval_h = funding_interval_h
        self.ref_ms = FIRST_LIVE_STEP_MS - 5 * 60_000  # pinned 01:00 UTC
        self.funding_starts: list[int | None] = []
        self.funding_limits: list[int] = []

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {s: SymbolSpec(symbol=s) for s in SYMS}

    def fetch_24h_tickers(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": list(SYMS), "quoteVolume": [3e9, 2e9, 1e9]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        return {s: (99.99, 100.01, 100.0) for s in SYMS}

    def _bars(self, limit: int, start_time_ms: int) -> np.ndarray:
        first = -(-int(start_time_ms) // HOUR_MS) * HOUR_MS
        return np.arange(first, self.ref_ms, HOUR_MS, dtype=np.int64)[:limit]

    def fetch_klines(self, symbol, interval="1h", limit=800, *, drop_unclosed=True, now_ms=None, start_time_ms=None):
        save = self.ref_ms
        if now_ms is not None:
            self.ref_ms = int(now_ms) - 5 * 60_000  # pinned 01:00 UTC for this step
        try:
            t = self._bars(limit, int(start_time_ms))
        finally:
            self.ref_ms = save
        k = (self.ref_ms - t) / HOUR_MS
        phase = SYMS.index(symbol)
        close = 100.0 * np.exp(0.004 * np.sin(k / (7.0 + phase)) - 0.0002 * (k - 1.0))
        return pd.DataFrame({
            "open_time": t, "close_time": t + HOUR_MS - 1,
            "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
            "volume": np.full(len(t), 1_000.0),
        })

    def fetch_premium_klines(self, symbol, interval="1h", limit=200, *, now_ms=None, start_time_ms=None):
        save = self.ref_ms
        if now_ms is not None:
            self.ref_ms = int(now_ms) - 5 * 60_000
        try:
            t = self._bars(limit, int(start_time_ms))
        finally:
            self.ref_ms = save
        return pd.DataFrame({"open_time": t, "premium_close": np.full(len(t), RATE)})

    def fetch_funding_rates(self, symbol, limit=200, *, start_time_ms=None, end_time_ms=None):
        self.funding_starts.append(start_time_ms)
        self.funding_limits.append(int(limit))
        step = self.interval_h * HOUR_MS
        first = -(-int(start_time_ms) // step) * step
        end = self.ref_ms + 1 if end_time_ms is None else int(end_time_ms) + 1
        t = np.arange(first, end, step, dtype=np.int64)[: int(limit)]
        return pd.DataFrame({"fundingTime": t, "fundingRate": np.full(len(t), RATE)})


def _n_events(interval_h: int, start_ms: int, end_ms: int) -> int:
    """Number of settlements in (start_ms, end_ms] on the fake's epoch grid."""
    step = interval_h * HOUR_MS
    return int(end_ms // step) - int(start_ms // step)


def _engine(tmp_path: Path, client: _OutageClient, *, last_step_ms: int, preset: str = "k1_c3_house_static_2x") -> PaperTradingEngine:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset(preset),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=client,  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    eng.state_path.write_text(json.dumps({
        "profile": eng.profile, "equity_usdt": 10_000.0,
        "positions": {"SOLUSDT": QTY}, "last_marks": {"SOLUSDT": 100.0},
        "last_step_ms": last_step_ms,
    }), encoding="utf-8")
    return eng


@pytest.mark.parametrize("preset", ["k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"])
@pytest.mark.parametrize("interval_h", [1, 4, 8])
def test_fifteen_day_outage_accrues_every_settlement_once(tmp_path: Path, preset: str, interval_h: int) -> None:
    ref_ms = FIRST_LIVE_STEP_MS - 5 * 60_000
    last_step_ms = ref_ms - 15 * DAY_MS
    client = _OutageClient(interval_h)
    client.ref_ms = ref_ms
    eng = _engine(tmp_path, client, last_step_ms=last_step_ms, preset=preset)

    ev = eng.step(dry_run=True, now_ms=FIRST_LIVE_STEP_MS)

    assert ev["fetch_errors"] == {}
    n_events = _n_events(interval_h, last_step_ms, ref_ms)
    assert n_events == 15 * 24 // interval_h
    # Long pays when the rate is positive; every settlement in the gap, once.
    assert ev["funding_income_usdt"] == pytest.approx(-QTY * 100.0 * RATE * n_events, abs=1e-6)
    # The window must reach the last processed step, never a fixed 240h back.
    assert client.funding_starts
    assert min(s for s in client.funding_starts if s is not None) <= last_step_ms + 1
    assert max(client.funding_limits) <= 1000


@pytest.mark.parametrize("preset", ["k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"])
@pytest.mark.parametrize("interval_h", [1, 4, 8])
def test_normal_day_funding_unchanged(tmp_path: Path, preset: str, interval_h: int) -> None:
    ref_ms = FIRST_LIVE_STEP_MS - 5 * 60_000
    last_step_ms = ref_ms - DAY_MS
    client = _OutageClient(interval_h)
    client.ref_ms = ref_ms
    eng = _engine(tmp_path, client, last_step_ms=last_step_ms, preset=preset)

    ev = eng.step(dry_run=True, now_ms=FIRST_LIVE_STEP_MS)

    assert ev["fetch_errors"] == {}
    n_events = _n_events(interval_h, last_step_ms, ref_ms)
    assert n_events == 24 // interval_h
    assert ev["funding_income_usdt"] == pytest.approx(-QTY * 100.0 * RATE * n_events, abs=1e-6)


def test_fortyfive_day_outage_pages_beyond_one_thousand_rows(tmp_path: Path) -> None:
    """Hourly settlements over 45 days = 1080 events > one 1000-row page."""
    now_ms = FIRST_LIVE_STEP_MS + 20 * DAY_MS  # keep the whole gap after the 2026-12-01 seal
    ref_ms = now_ms - 5 * 60_000
    last_step_ms = ref_ms - 45 * DAY_MS
    client = _OutageClient(1)
    client.ref_ms = ref_ms
    eng = _engine(tmp_path, client, last_step_ms=last_step_ms)

    ev = eng.step(dry_run=True, now_ms=now_ms)

    assert ev["fetch_errors"] == {}
    n_events = _n_events(1, last_step_ms, ref_ms)
    assert n_events == 45 * 24
    assert ev["funding_income_usdt"] == pytest.approx(-QTY * 100.0 * RATE * n_events, abs=1e-6)
    # Paging must have taken more than one request for the held symbol.
    assert len(client.funding_starts) >= 2
    assert max(client.funding_limits) <= 1000


def test_first_run_without_last_step_keeps_240h_carry_window(tmp_path: Path) -> None:
    """No previous step -> no accrual, but the carry signal still sees ~240h."""
    ref_ms = FIRST_LIVE_STEP_MS - 5 * 60_000
    client = _OutageClient(8)
    client.ref_ms = ref_ms
    eng = _engine(tmp_path, client, last_step_ms=ref_ms - DAY_MS)
    state = json.loads(eng.state_path.read_text(encoding="utf-8"))
    state["last_step_ms"] = None
    state["positions"] = {}
    state["last_marks"] = {}
    eng.state_path.write_text(json.dumps(state), encoding="utf-8")

    ev = eng.step(dry_run=True, now_ms=FIRST_LIVE_STEP_MS)

    assert ev["fetch_errors"] == {}
    assert ev["funding_income_usdt"] == 0.0
    assert min(s for s in client.funding_starts if s is not None) == ref_ms - 240 * HOUR_MS
