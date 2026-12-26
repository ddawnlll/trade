"""Tests for covariance shrinkage, VolNorm sizing, no-trade buffer, and Decimal rounding."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, min_valid_order_usdt, round_order_decimal, round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights


def test_covariance_pd_and_symmetric() -> None:
    rng = np.random.default_rng(42)
    r = rng.normal(0.0, 0.01, size=(720, 5))
    cov = estimate_shrunk_covariance_ann(r, lambda_cov=0.10)
    assert cov.shape == (5, 5)
    assert np.allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)


def test_vol_norm_respects_gmax() -> None:
    cov = np.eye(4) * 0.10**2
    w = vol_norm_weights(np.ones(4), np.full(4, 0.10), cov, sigma_target=0.80, g_max=1.0)
    assert float(np.sum(np.abs(w))) <= 1.0 + 1e-12


def test_no_trade_buffer_bounds() -> None:
    w = np.array([0.2, -0.2, 0.1, -0.1])
    d = compute_no_trade_buffer(w, np.full(4, 0.0025), sigma_target=0.12, kappa_b=4.0)
    assert d.shape == (4,)
    assert np.all(d > 0.0)


def test_decimal_floor_rounding_and_btc_min_order() -> None:
    btc = SymbolSpec(symbol="BTCUSDT", min_notional=5.0, lot_step=0.001, mkt_lot_step=0.001, lot_min_qty=0.001, mkt_lot_min_qty=0.001)
    assert min_valid_order_usdt(50_000.0, btc) == 50.0
    o_rej = round_order_decimal(3.0, 50_000.0, btc.min_notional, btc.lot_step, btc.mkt_lot_step, btc.lot_min_qty, btc.mkt_lot_min_qty)
    assert o_rej["rejected"] is True
    assert o_rej["qty_exec"] == Decimal("0")

    o_ok = round_order_decimal(175.0, 50_000.0, btc.min_notional, btc.lot_step, btc.mkt_lot_step, btc.lot_min_qty, btc.mkt_lot_min_qty)
    assert o_ok["rejected"] is False
    assert o_ok["qty_exec"] == Decimal("0.003")  # exact floor 0.0035 -> 0.003


def test_round_portfolio_gmax_never_exceeds_cap() -> None:
    specs = [SymbolSpec(symbol=f"C{i}USDT", min_notional=5.0, lot_step=0.1, mkt_lot_step=0.1, lot_min_qty=0.1, mkt_lot_min_qty=0.1) for i in range(3)]
    res = round_portfolio_gmax(np.array([45.0, 45.0, 45.0]), equity_usdt=100.0, g_max=1.0, prices=[10.0, 10.0, 10.0], specs=specs)
    assert res["gross_notional_usdt"] <= 100.0 + 1e-9
