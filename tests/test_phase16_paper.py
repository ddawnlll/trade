"""Phase 16 Paper Trading tests: seal gate, 01:00 UTC pinning, missed days, K1+K1v2 parity, intrabar stop."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, get_strategy_preset
from trade.data.binance_public import BinancePublicClient
from trade.data.panel import load_unsealed_panel
from trade.engine.paper import (
    FIRST_LIVE_STEP_MS,
    HOUR_MS,
    LIVE_MIN_START_MS,
    PAPER_SUPPORTED_FAMILIES,
    PaperTradingEngine,
    pin_ref_ms_to_daily_0100_utc,
)
from trade.portfolio.rounding import SymbolSpec


def _utc_ms(y: int, m: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, s, tzinfo=timezone.utc).timestamp() * 1000)


class _RecordingLiveFakeClient:
    """Fake client recording start_time_ms passed to kline/funding/premium queries."""

    def __init__(self, ref_ms: int) -> None:
        self.ref_ms = int(ref_ms)
        self.seen_start_times: dict[str, list[int | None]] = {"klines": [], "funding": [], "premium": []}
        self._syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {
            s: SymbolSpec(symbol=s, min_notional=5.0, lot_step=0.001, mkt_lot_step=0.001, lot_min_qty=0.001, mkt_lot_min_qty=0.001)
            for s in self._syms
        }

    def fetch_24h_tickers(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": self._syms, "quoteVolume": [1e9, 8e8, 5e8]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        return {"BTCUSDT": (49995.0, 50005.0, 50000.0), "ETHUSDT": (2999.0, 3001.0, 3000.0), "SOLUSDT": (99.9, 100.1, 100.0)}

    def fetch_klines(self, symbol: str, interval: str = "1h", limit: int = 800, *, drop_unclosed: bool = True, now_ms: int | None = None, start_time_ms: int | None = None) -> pd.DataFrame:
        self.seen_start_times["klines"].append(start_time_ms)
        ref = self.ref_ms if now_ms is None else int(now_ms)
        n = 750
        last_open = ((ref - HOUR_MS) // HOUR_MS) * HOUR_MS
        open_t = (last_open - (n - 1 - np.arange(n)) * HOUR_MS).astype(np.int64)
        # Include an injected pre-2026-12-01 row to verify engine drops it
        open_t = np.concatenate([[_utc_ms(2026, 11, 29, 0, 0)], open_t])
        n_all = len(open_t)
        base = 100.0 * np.exp(0.0005 * np.arange(n_all) + 0.002 * np.sin(np.arange(n_all) / 9.0))
        return pd.DataFrame({
            "open_time": open_t, "close_time": open_t + 3_599_999,
            "open": base, "high": base * 1.005, "low": base * 0.995, "close": base,
            "volume": np.full(n_all, 1_000.0),
        })

    def fetch_funding_rates(self, symbol: str, limit: int = 200, *, start_time_ms: int | None = None) -> pd.DataFrame:
        self.seen_start_times["funding"].append(start_time_ms)
        last_ft = (self.ref_ms // (8 * HOUR_MS)) * (8 * HOUR_MS)
        ft = np.array([last_ft - k * 8 * HOUR_MS for k in range(30, -1, -1)], dtype=np.int64)
        ft = np.concatenate([[_utc_ms(2026, 11, 28, 0, 0)], ft])
        return pd.DataFrame({"fundingTime": ft, "fundingRate": np.full(len(ft), 0.0001)})

    def fetch_premium_klines(self, symbol: str, interval: str = "1h", limit: int = 200, *, now_ms: int | None = None, start_time_ms: int | None = None) -> pd.DataFrame:
        self.seen_start_times["premium"].append(start_time_ms)
        ref = self.ref_ms if now_ms is None else int(now_ms)
        last_open = ((ref - HOUR_MS) // HOUR_MS) * HOUR_MS
        open_t = (last_open - (199 - np.arange(200)) * HOUR_MS).astype(np.int64)
        open_t = np.concatenate([[_utc_ms(2026, 11, 29, 0, 0)], open_t])
        return pd.DataFrame({"open_time": open_t, "premium_close": np.full(len(open_t), 0.0002)})


def test_early_live_step_rejected_before_2027_01_04_0105_utc(tmp_path: Path) -> None:
    """Seal gate must reject any live step before 2027-01-04 01:05 UTC."""
    for bad_ms in (
        _utc_ms(2026, 12, 27, 8, 28, 49),
        _utc_ms(2027, 1, 3, 1, 5, 0),
        _utc_ms(2027, 1, 4, 1, 0, 0),
        _utc_ms(2027, 1, 4, 1, 4, 59),
    ):
        eng = PaperTradingEngine(
            strategy=get_strategy_preset("k1v2_adaptive_carry_2x"),
            account=AccountConfig(10_000.0, "top30_pit"),
            client=_RecordingLiveFakeClient(bad_ms),  # type: ignore[arg-type]
            state_dir=tmp_path,
        )
        with pytest.raises(ValueError, match="Early live paper step rejected"):
            eng.step(dry_run=True, now_ms=bad_ms)


def test_allow_historical_forbidden_on_real_binance_client(tmp_path: Path) -> None:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1_c3_house_static_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=BinancePublicClient(),
        state_dir=tmp_path,
    )
    with pytest.raises(PermissionError, match="forbidden with live BinancePublicClient"):
        eng.step(dry_run=True, now_ms=_utc_ms(2022, 1, 1, 1, 0), allow_historical=True)


def test_live_step_pins_0100_utc_enforces_min_start_and_records_missed_days(tmp_path: Path) -> None:
    t1_wall = FIRST_LIVE_STEP_MS  # 2027-01-04 01:05 UTC
    assert pin_ref_ms_to_daily_0100_utc(t1_wall) == _utc_ms(2027, 1, 4, 1, 0, 0)
    fake = _RecordingLiveFakeClient(t1_wall)

    for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        assert get_strategy_preset(pname).signal_family in PAPER_SUPPORTED_FAMILIES
        eng = PaperTradingEngine(
            strategy=get_strategy_preset(pname),
            account=AccountConfig(10_000.0, "top30_pit"),
            client=fake,  # type: ignore[arg-type]
            state_dir=tmp_path,
        )
        ev1 = eng.step(dry_run=False, now_ms=t1_wall)
        assert ev1["ts_utc"] == "2027-01-04T01:00:00+00:00"
        assert ev1["live_orders_disabled"] is True
        assert ev1["missed_days"] == []
        assert ev1["orderbook_spread_bps_median"] is not None
        # All live queries must enforce start_time_ms >= 2026-12-01 00:00 UTC
        for kind, vals in fake.seen_start_times.items():
            assert len(vals) > 0, f"no calls recorded for {kind}"
            assert all(v is not None and v >= LIVE_MIN_START_MS for v in vals), f"{kind} had invalid startTime: {vals}"

        # Skip Jan 5 and Jan 6; run on Jan 7 01:05 UTC -> missed_days must list 2027-01-05 and 2027-01-06
        t2_wall = _utc_ms(2027, 1, 7, 1, 5, 0)
        fake.ref_ms = t2_wall
        ev2 = eng.step(dry_run=False, now_ms=t2_wall)
        assert ev2["ts_utc"] == "2027-01-07T01:00:00+00:00"
        assert ev2["missed_days"] == ["2027-01-05", "2027-01-06"]


def test_local_pretrain_parity_sample_exact_weights_and_qtys() -> None:
    """Fast local check on 15 Pretrain days: weight diff <= 1e-6, qty diff <= 1 stepSize, 0 flips, 0 single-sided."""
    from research.phase16.paper_parity_check import check_parity_on_days

    panel = load_unsealed_panel()
    pre_days = (np.flatnonzero(panel.is_day_00[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]) + panel.pretrain_start_idx).tolist()
    sample = pre_days[60:75]
    for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        res = check_parity_on_days(panel, pname, sample)
        assert res["passed"] is True, f"Parity failed for {pname}: {json.dumps(res, indent=2)}"
        assert res["max_w_diff"] <= 1e-6
        assert res["max_q_steps_diff"] <= 1.0 + 1e-9
        assert res["n_sign_flips"] == 0
        assert res["n_single_sided"] == 0
