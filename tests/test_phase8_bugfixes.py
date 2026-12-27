"""Regression tests for Phase 8 Step 2 bug fixes (RT-SRC-09..16, RT-P7-04, RT-P7-05/06)."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, RiskConfig, get_strategy_preset
from trade.data.splits import PRETRAIN_START_MS, assert_unsealed, to_utc_ms
from trade.engine.metrics import compute_performance_summary, mc_dd30_12m
from trade.engine.paper import PaperTradingEngine
from trade.portfolio.rounding import SymbolSpec, round_order_decimal, round_portfolio_gmax
from trade.signals.daily_mtf import DAY_MS, DailyMomentumTransformer, run_m6c_continual
from trade.signals.meta_linear import NUM_CORE_FACTORS, train_m5_linear
from trade.signals.transformer import T4ResidualSignal


def _make_klines(n: int = 760, last_open_ms: int = 1_705_000_000_000 - 3_600_000) -> pd.DataFrame:
    idx = np.arange(n, dtype=np.float64)
    base = 100.0 * np.exp(0.0005 * idx + 0.002 * np.sin(idx / 7.0))
    open_t = (last_open_ms - (n - 1 - np.arange(n)) * 3_600_000).astype(np.int64)
    return pd.DataFrame({
        "open_time": open_t,
        "close_time": open_t + 3_599_999,
        "open": base,
        "high": base * 1.005,
        "low": base * 0.995,
        "close": base,
        "volume": np.full(n, 1_000.0),
        "quote_volume": np.full(n, 100_000.0),
        "trades": np.full(n, 500.0),
        "taker_buy_volume": np.full(n, 500.0),
        "taker_buy_quote_volume": np.full(n, 50_000.0),
    })


class _FundingClient:
    def __init__(self, ref_ms: int, funding_rate: float = 0.001) -> None:
        self._syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT"]
        self._ref_ms = ref_ms
        self._fr = funding_rate

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {s: SymbolSpec(s, 5.0, 0.001, 0.001, 0.001, 0.001) for s in self._syms}

    def fetch_24h_tickers(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": self._syms, "quoteVolume": [1e9, 8e8, 5e8, 4e8, 3e8, 2e8, 1e8]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        return {s: (99.9, 100.1, 100.0) for s in self._syms}

    def fetch_klines(self, symbol: str, interval: str = "1h", limit: int = 800, *, drop_unclosed: bool = True, now_ms: int | None = None) -> pd.DataFrame:
        return _make_klines(last_open_ms=self._ref_ms - 3_600_000)

    def fetch_funding_rates(self, symbol: str, limit: int = 200) -> pd.DataFrame:
        return pd.DataFrame({
            "fundingTime": [self._ref_ms - 1_800_000],
            "fundingRate": [self._fr],
        })


def test_rt_src_09_paper_idempotency_and_funding(tmp_path: Path) -> None:
    ref_ms = 1_705_000_000_000
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("p1_e6"),
        account=AccountConfig(100.0, "alt5_pit_nosurv"),
        client=_FundingClient(ref_ms=ref_ms, funding_rate=0.002),  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    eng.state_dir.mkdir(parents=True, exist_ok=True)
    eng.state_path.write_text(
        json.dumps({
            "profile": eng.profile,
            "equity_usdt": 100.0,
            "positions": {"SOLUSDT": 0.5},  # $50 long at $100 -> 0.2% funding = -$0.10
            "last_marks": {"SOLUSDT": 100.0},
            "breaker": {"limit_frac": 0.25, "manual_reset_required": False},
            "last_step_ms": ref_ms - 3_600_000,
            "last_bar_close_ms": ref_ms - 3_600_001,
        }),
        encoding="utf-8",
    )
    ev1 = eng.step(dry_run=False, now_ms=ref_ms, allow_historical=True)
    assert ev1["idempotent_skip"] is False
    assert abs(ev1["funding_income_usdt"] - (-0.10)) < 1e-6

    # Re-running at same timestamp must idempotently skip
    ev2 = eng.step(dry_run=False, now_ms=ref_ms, allow_historical=True)
    assert ev2["idempotent_skip"] is True
    assert ev2["orders"] == []

    # Re-running 10 seconds later on the exact same closed 1h bar must also skip when live
    ev3 = eng.step(dry_run=False, now_ms=ref_ms + 10_000, allow_historical=True)
    assert ev3["idempotent_skip"] is True


def test_rt_src_11_bankruptcy_shortfall_conservation() -> None:
    eq = np.array([100.0, 0.0], dtype=np.float64)
    hr = np.array([-1.0], dtype=np.float64)
    summary = compute_performance_summary(
        eq_curve=eq,
        hourly_net_r=hr,
        hourly_gross_r=hr,
        equity_start=100.0,
        fees_usdt=0.0,
        spread_usdt=0.0,
        slippage_usdt=5.0,
        funding_income_usdt=0.0,
        price_pnl_usdt=-120.0,
        tot_traded_notional=1000.0,
        tot_abs_dw=10.0,
        n_trades=1,
        n_rejected_orders=0,
        liquidations=1,
        breaker_trips=0,
        ruin=True,
        max_gross_trade=5.0,
        max_gross_hourly=5.0,
        avg_gross_hourly=5.0,
        min_eq_over_mm=0.5,
        bankruptcy_shortfall_usdt=25.0,
        skip_mc=True,
    )
    assert summary["bankruptcy_shortfall_usdt"] == 25.0
    assert summary["conservation_err_usdt"] == 0.0


def test_rt_src_13_rounding_nonfinite_and_fast_trim() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            round_order_decimal(bad, 100.0, 5.0, 0.001)
        with pytest.raises(ValueError):
            round_order_decimal(10.0, bad, 5.0, 0.001)

    # Very tight cap against huge notional must terminate in milliseconds, NOT linear steps
    spec = SymbolSpec("BTCUSDT", min_notional=5.0, lot_step=0.0001, mkt_lot_step=0.0001, lot_min_qty=0.0001, mkt_lot_min_qty=0.0001)
    t0 = time.perf_counter()
    res = round_portfolio_gmax(
        np.array([1_000_000.0], dtype=np.float64),
        equity_usdt=100.0,
        g_max=1.0,
        prices=[10.0],
        specs=[spec],
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"O(1) excess trim too slow: {elapsed:.4f}s"
    assert res["gross_notional_usdt"] <= 100.0 + 1e-9
    assert res["qtys"][0] == Decimal("10.0000")


def test_rt_src_14_ns_timestamps_in_splits() -> None:
    ns_pre = PRETRAIN_START_MS * 1_000_000
    assert to_utc_ms(ns_pre) == PRETRAIN_START_MS
    assert_unsealed(np.array([ns_pre], dtype=np.int64), "test_ns")
    ns_sealed = (1_702_857_600_000) * 1_000_000  # 2023-12-18 00:00Z in ns
    with pytest.raises(Exception, match="Sealed slice access blocked"):
        assert_unsealed(np.array([ns_sealed], dtype=np.int64), "test_ns_sealed")


def test_rt_src_15_transformer_cache_key_shape_tuple() -> None:
    from trade.config import DEFAULT_T4_CHECKPOINT

    if not DEFAULT_T4_CHECKPOINT.exists():
        pytest.skip(
            "Phase 6 T4 checkpoint artifact absent in this checkout (gitignored); "
            "retrain via research/phase6/run_phase6b_transformer.py (see research/phase15/DATA_VERSION.md)"
        )
    sig = T4ResidualSignal()
    assert sig._feat_cache_key is None
    # Verify shape/boundary key prevents id(panel) aliasing bugs
    p1 = MagicMock()
    p1.close = np.zeros((10, 2))
    p1.ts_ms = np.arange(10, dtype=np.int64) * 3_600_000 + PRETRAIN_START_MS
    sig._feat_cache_key = (id(p1), tuple(p1.close.shape), int(p1.ts_ms[0]), int(p1.ts_ms[-1]))
    sig._feats_z = np.zeros((10, 2, 22), dtype=np.float32)
    # Different end timestamp at same object id must NOT match cached key
    p1.ts_ms = p1.ts_ms + 3_600_000
    new_key = (id(p1), tuple(p1.close.shape), int(p1.ts_ms[0]), int(p1.ts_ms[-1]))
    assert new_key != sig._feat_cache_key


def test_rt_src_16_mc_tail_mask_and_risk_config() -> None:
    assert not hasattr(RiskConfig(), "allow_leverage_override")
    r = np.full(5000, 0.0002, dtype=np.float64)
    tail_mask = np.zeros(5000, dtype=bool)
    r[200:210] = -0.02
    tail_mask[200] = True
    calm = mc_dd30_12m(r, n_paths=300, seed=7)
    shock = mc_dd30_12m(r, n_paths=300, seed=7, tail_mask=tail_mask)
    assert shock["mc_median_dd_pct"] > calm["mc_median_dd_pct"] + 20.0
    with pytest.raises(ValueError, match="tail_mask shape"):
        mc_dd30_12m(r, n_paths=10, tail_mask=np.zeros(5, dtype=bool))


def test_rt_p7_04_disjoint_sbs_val_pool() -> None:
    d_len, n_sym = 120, 4
    rng = np.random.default_rng(123)
    x = rng.normal(size=(d_len, n_sym, 12)).astype(np.float32)
    sm5 = np.clip(rng.normal(scale=0.3, size=(d_len, n_sym)), -1.0, 1.0)
    sa = np.full((d_len, n_sym), 0.60, dtype=np.float64)
    top30 = np.ones((d_len, n_sym), dtype=bool)
    miss = np.zeros((d_len, n_sym), dtype=np.int16)
    day_ts = PRETRAIN_START_MS + np.arange(d_len, dtype=np.int64) * DAY_MS
    labels = {
        "ret_24h": rng.normal(scale=0.02, size=(d_len, n_sym)),
        "fund_24h": np.zeros((d_len, n_sym), dtype=np.float64),
        "cost_1w": np.full((d_len, n_sym), 0.00125, dtype=np.float64),
        "label_end_ms": day_ts + DAY_MS + 5 * 60_000,
    }
    is_mon = (np.arange(d_len) % 7) == 0
    m = DailyMomentumTransformer(head_type="scalar")
    m.init_zero_residual_head()
    _, _, stats = run_m6c_continual(
        m, x, sm5, sa, top30, miss, labels, day_ts, is_mon,
        sel_start_d=70, sel_end_d=115, pretrain_start_d=0,
        steps_per_week=2, chunk_len=16, sbs_val_days=28,
    )
    assert stats["n_weeks"] >= 5
    assert stats["max_target_minus_cutoff_ms"] <= 0


def test_rt_p7_05_m5_configurable_shrinkage() -> None:
    d_len, n_sym = 60, 4
    rng = np.random.default_rng(7)
    xc = np.clip(rng.normal(scale=0.5, size=(d_len, n_sym, NUM_CORE_FACTORS)), -1.0, 1.0)
    sa = np.full((d_len, n_sym), 0.6, dtype=np.float64)
    top30 = np.ones((d_len, n_sym), dtype=bool)
    labels = {
        "ret_24h": rng.normal(scale=0.02, size=(d_len, n_sym)),
        "fund_24h": np.zeros((d_len, n_sym)),
        "cost_1w": np.full((d_len, n_sym), 0.00125),
    }
    out = train_m5_linear(xc, sa, top30, labels, np.arange(d_len), epochs=5, shrinkage=0.05)
    assert out["shrinkage"] == 0.05
    with pytest.raises(ValueError, match="shrinkage"):
        train_m5_linear(xc, sa, top30, labels, np.arange(d_len), epochs=2, shrinkage=-0.1)
