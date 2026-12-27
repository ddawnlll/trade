"""Guard-rail tests: seal timestamps, breaker, margin, stop config, net cap, sizing and rounding edges."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, CostConfig, RiskConfig, StrategyConfig, get_strategy_preset
from trade.data.splits import SEALED_CUTOFF_MS, SealedSliceError, assert_unsealed, to_utc_ms
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, min_valid_order_usdt, round_order_decimal, round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import tier_spread_and_slip_bps
from trade.risk.margin import check_cross_margin_liquidation
from trade.risk.stops import StopConfig, compute_asymmetric_barrier_labels, compute_cppi_mult, enforce_net_beta_cap

HOUR_MS = 3_600_000
CUT = datetime(2023, 12, 18, tzinfo=timezone.utc)
DAY0 = (1_700_000_000_000 // 86_400_000) * 86_400_000


# --- Seal guard: every accepted timestamp type must be blocked at the cutoff and allowed 1 ms before ---

_FORMS: dict[str, Any] = {
    "int_ms": lambda d: int(d.timestamp() * 1000),
    "int_us": lambda d: int(d.timestamp() * 1000) * 1_000,
    "int_ns": lambda d: int(d.timestamp() * 1000) * 1_000_000,
    "float_ms": lambda d: d.timestamp() * 1000.0,
    "datetime_naive": lambda d: d.replace(tzinfo=None),
    "datetime_utc3": lambda d: d.astimezone(timezone(timedelta(hours=3))),
    "timestamp_naive": lambda d: pd.Timestamp(d.replace(tzinfo=None)),
    "timestamp_istanbul": lambda d: pd.Timestamp(d).tz_convert("Europe/Istanbul"),
    "datetime64": lambda d: np.datetime64(d.replace(tzinfo=None), "ms"),
    "iso": lambda d: d.isoformat(),
    "series_int_ns": lambda d: pd.Series([int(d.timestamp() * 1000) * 1_000_000]),
    "series_datetime": lambda d: pd.Series([pd.Timestamp(d)]),
    "array_us": lambda d: np.array([int(d.timestamp() * 1000) * 1_000]),
    "array_datetime64": lambda d: np.array([np.datetime64(d.replace(tzinfo=None), "ms")]),
}


@pytest.mark.parametrize("form", _FORMS)
def test_seal_boundary_is_exact_for_every_timestamp_form(form: str) -> None:
    make = _FORMS[form]
    with pytest.raises(SealedSliceError):
        assert_unsealed(make(CUT), form)
    assert_unsealed(make(CUT - timedelta(milliseconds=1)), form)


@pytest.mark.parametrize(
    "bad",
    [
        pd.Series([True]), pd.Series([1_700_000_000_000.0, np.nan]), pd.Series([1_700_000_000]), pd.Series([], dtype="int64"),
        np.array([True]), np.array([1_700_000_000]), np.array([], dtype=np.int64), np.array([np.datetime64("NaT", "ms")]), "NaT",
    ],
    ids=["bool_series", "nan_series", "seconds_series", "empty_series", "bool_arr", "seconds_arr", "empty_arr", "nat_arr", "nat_str"],
)
def test_ambiguous_timestamps_fail_closed(bad: Any) -> None:
    with pytest.raises(ValueError):
        assert_unsealed(bad, "bad")


def test_unsupported_timestamp_type_rejected() -> None:
    with pytest.raises(TypeError):
        to_utc_ms(object())  # type: ignore[arg-type]
    assert to_utc_ms(CUT) == SEALED_CUTOFF_MS


# --- Breaker & margin ---


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, float("nan")])
def test_breaker_rejects_invalid_limit(frac: float) -> None:
    with pytest.raises(ValueError):
        DailyLossBreaker(limit_frac=frac)


def test_breaker_halts_on_non_finite_equity() -> None:
    br = DailyLossBreaker()
    assert br.update(DAY0, 100.0) is False
    assert br.update(DAY0 + HOUR_MS, float("nan")) is True
    assert br.update(DAY0 + 2 * HOUR_MS, 100.0) is True


def test_manual_reset_breaker_survives_midnight_until_reset() -> None:
    br = DailyLossBreaker(limit_frac=0.25, manual_reset_required=True)
    br.update(DAY0, 100.0)
    assert br.update(DAY0 + HOUR_MS, 70.0) is True
    assert br.update(DAY0 + 48 * HOUR_MS, 70.0) is True
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            br.reset_manual(bad)
    br.reset_manual(70.0)
    assert br.update(DAY0 + 49 * HOUR_MS, 70.0) is False


def test_margin_with_no_or_unpriced_positions() -> None:
    mmr = np.array([0.01])
    assert check_cross_margin_liquidation(np.zeros(1), np.ones(1), np.ones(1), 50.0, mmr) == (False, 50.0, 0.0, 0.0)
    assert check_cross_margin_liquidation(np.ones(1), np.ones(1), np.array([np.nan]), 50.0, mmr) == (False, 50.0, 0.0, 0.0)


def test_short_liquidates_when_price_rises() -> None:
    args = (np.array([-5.0]), np.array([100.0]))
    assert check_cross_margin_liquidation(*args, np.array([119.5]), 100.0, np.array([0.01]))[0] is True
    assert check_cross_margin_liquidation(*args, np.array([105.0]), 100.0, np.array([0.01]))[0] is False


# --- Net cap ---


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_net_cap_scales_only_the_dominant_side(sign: float) -> None:
    w = sign * np.array([1.0, 0.6, -0.2])
    out = enforce_net_beta_cap(w, 0.5)
    assert abs(out.sum()) == pytest.approx(0.5)
    assert out[2] == w[2]
    assert out[0] / out[1] == pytest.approx(w[0] / w[1])


def test_net_cap_edges() -> None:
    assert enforce_net_beta_cap(np.array([]), 1.0).size == 0
    np.testing.assert_allclose(enforce_net_beta_cap(np.array([np.nan, 0.3]), 1.0), [0.0, 0.3])
    np.testing.assert_allclose(enforce_net_beta_cap(np.array([2.0, -2.0]), 1.0, g_max=1.0), [0.5, -0.5])


def test_cppi_uses_floor_when_equity_unusable() -> None:
    assert compute_cppi_mult(float("nan"), 100.0, floor=0.2) == 0.2
    assert compute_cppi_mult(100.0, 0.0, floor=0.2) == 0.2


# --- Config validation ---


@pytest.mark.parametrize(
    "kw",
    [
        {"atr_window": 1}, {"atr_min_valid": 30}, {"sl_atr_mult": 0.0}, {"trail_atr_mult": -1.0}, {"tp_r_mult": 0.0},
        {"cooldown_h": -1}, {"cppi_dd_limit": 1.0}, {"cppi_dd_start": 0.5}, {"cppi_floor": 0.0}, {"net_cap": -0.1},
        {"abstention_thresh": -0.1},
    ],
    ids=lambda k: next(iter(k)),
)
def test_invalid_stop_config_rejected(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        StopConfig(**kw)


@pytest.mark.parametrize(
    ("cls", "kw"),
    [
        (StrategyConfig, {"sigma_target": 0.0}), (StrategyConfig, {"g_max": 11.0}), (StrategyConfig, {"lambda_cov": 1.1}),
        (StrategyConfig, {"kappa_b": -1.0}), (StrategyConfig, {"exec_slice_frac": 0.0}),
        (AccountConfig, {"account_size_usdt": 0.0}), (AccountConfig, {"universe": "all"}),
        (RiskConfig, {"daily_loss_breaker_frac": 1.0}), (RiskConfig, {"mmr_alt": 1.0}), (RiskConfig, {"liq_clearance_fee": -0.1}),
        (CostConfig, {"taker_fee": -0.1}), (CostConfig, {"cost_mult": 0.0}), (CostConfig, {"fixed_monthly_usdt": -1.0}),
        (CostConfig, {"size_slip_coef": -1.0}), (CostConfig, {"size_slip_ref_usdt": 0.0}),
    ],
    ids=lambda v: v.__name__ if isinstance(v, type) else next(iter(v)),
)
def test_invalid_config_rejected(cls: type, kw: dict[str, Any]) -> None:
    base = {"name": "x", "signal_family": "e6"} if cls is StrategyConfig else {}
    with pytest.raises(ValueError):
        cls(**base, **kw)


def test_unknown_preset_names_the_problem() -> None:
    with pytest.raises(KeyError, match="nope"):
        get_strategy_preset("nope")


# --- Barrier labels ---


def _label_panel(path: list[tuple[float, float, float]], *, funding: float = 0.0) -> SimpleNamespace:
    """One-coin panel; ``path`` holds (high, low, fill) per bar, entry at bar 0."""
    a = np.array(path, dtype=np.float64)
    t = len(a)

    def col(v: Any, dtype: Any = np.float64) -> np.ndarray:
        return np.full((t, 1), v, dtype=dtype)

    return SimpleNamespace(
        close=a[:, 2:3], p_fill=a[:, 2:3], open_=col(100.0), high=a[:, 0:1], low=a[:, 1:2], mark_close=col(100.0),
        funding_settles=col(funding != 0.0, bool), funding_event_rate=col(funding),
        next_bar_contiguous_same_epoch=col(True, bool), tier_half_spread_bps=col(0.0), tier_base_slip_bps=col(0.0),
        sigma_720=col(0.0), ts_ms=np.arange(t, dtype=np.int64) * HOUR_MS,
    )


def _labels(panel: SimpleNamespace, **stop: Any) -> dict[str, np.ndarray]:
    cfg = StopConfig(**{"sl_atr_mult": 2.0, "breakeven_r": 99.0, **stop})
    return compute_asymmetric_barrier_labels(
        panel, cfg, day_indices=np.array([0]), max_hold_h=len(panel.ts_ms) - 1, taker_fee=0.0, atr_arr=np.ones_like(panel.close)
    )


def test_labels_take_profit_and_stop() -> None:
    lab = _labels(_label_panel([(100, 100, 100), (104.5, 99.5, 104), (104, 104, 104)]), tp_r_mult=2.0)
    assert lab["r_mult_long"][0, 0] == pytest.approx(2.0)   # +4 on a 2-point risk
    assert lab["r_mult_short"][0, 0] == pytest.approx(-1.0)
    assert lab["win_long"][0, 0] and not lab["win_short"][0, 0]


def test_labels_stop_wins_same_bar_tie() -> None:
    lab = _labels(_label_panel([(100, 100, 100), (110, 90, 100)]), tp_r_mult=2.0)
    assert lab["r_mult_long"][0, 0] == lab["r_mult_short"][0, 0] == pytest.approx(-1.0)


def test_labels_charge_longs_and_credit_shorts_for_positive_funding() -> None:
    lab = _labels(_label_panel([(100, 100, 100), (100, 100, 100)], funding=0.01))
    assert lab["r_mult_long"][0, 0] == pytest.approx(-0.5)  # 1% of 100 over a 2-point risk
    assert lab["r_mult_short"][0, 0] == pytest.approx(0.5)


def test_labels_data_gap_and_missing_prices() -> None:
    gap = _label_panel([(100, 100, 100), (101, 101, 101), (150, 150, 150)])
    gap.next_bar_contiguous_same_epoch[1] = False
    assert _labels(gap)["r_mult_long"][0, 0] == pytest.approx(0.5)  # exits at 101, never sees 150
    assert not _labels(_label_panel([(100, 100, 100), (np.nan, 100, 100)]))["valid_long"].any()
    assert not _labels(_label_panel([(100, 100, np.nan), (100, 100, 100)]))["valid_long"].any()


# --- Sizing, covariance, rounding, costs ---


def test_empty_and_zero_signals_give_no_position() -> None:
    assert vol_norm_weights(np.array([]), np.array([]), np.zeros((0, 0)), 0.1, 1.0).size == 0
    np.testing.assert_array_equal(vol_norm_weights(np.zeros(2), np.ones(2), np.eye(2), 0.1, 1.0), np.zeros(2))
    assert compute_no_trade_buffer(np.array([]), np.array([]), 0.1).size == 0


def test_covariance_edges() -> None:
    with pytest.raises(ValueError):
        estimate_shrunk_covariance_ann(np.zeros((5, 0)))
    r = np.random.default_rng(0).normal(0, 0.01, (100, 1))
    assert estimate_shrunk_covariance_ann(r)[0, 0] == pytest.approx(np.var(r, ddof=1) * 8760)
    assert estimate_shrunk_covariance_ann(np.full((5, 1), np.nan))[0, 0] == pytest.approx(0.10**2)
    # Identical coins without shrinkage are singular; result must still be positive definite
    dup = estimate_shrunk_covariance_ann(np.hstack([r, r]), lambda_cov=0.0)
    assert np.linalg.eigvalsh(dup)[0] > -1e-12


@pytest.mark.parametrize("bad", [True, float("nan"), "abc", Decimal("Infinity")])
def test_rounding_rejects_garbage(bad: Any) -> None:
    with pytest.raises(ValueError):
        round_order_decimal(bad, 100.0, 5.0, 0.001)


def test_rounding_edges() -> None:
    with pytest.raises(ValueError):
        round_order_decimal(10.0, 0.0, 5.0, 0.001)
    with pytest.raises(ValueError):
        round_order_decimal(10.0, 1.0, 5.0, 0.0)
    zero = round_order_decimal(0.0, 100.0, 5.0, 0.001)
    assert zero["qty_exec"] == 0 and zero["rejected"] is False
    assert round_portfolio_gmax(np.array([]), 100.0, 1.0, [], [])["orders"] == []
    assert min_valid_order_usdt(100.0, SymbolSpec("X", min_notional=0.0)) == pytest.approx(0.1)


def test_gross_cap_holds_and_drops_orders_below_minimum() -> None:
    spec = SymbolSpec("X", min_notional=5.0, lot_step=0.01, mkt_lot_step=0.01)
    res = round_portfolio_gmax(np.array([60.0, -60.0, 50.0]), 100.0, 1.0, [10.0] * 3, [spec] * 3)
    assert res["gross_notional_usdt"] <= 100.0
    assert res["qtys"][1] < 0 < res["qtys"][0]
    tiny = round_portfolio_gmax(np.array([6.0]), 4.0, 1.0, [1.0], [spec])
    assert tiny["num_rejected"] == 1 and tiny["gross_notional_usdt"] == 0.0


def test_major_coins_are_cheaper_to_trade() -> None:
    assert tier_spread_and_slip_bps("btcusdt") == (0.5, 1.0)
    assert tier_spread_and_slip_bps("SOLUSDT") == (1.5, 2.0)
