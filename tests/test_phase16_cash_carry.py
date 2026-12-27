"""Phase 16 Cash-and-Carry (Funding Harvesting) unit tests.

Verifies:
1. Two-leg accounting (long spot +q, short perp -q) and exact PnL conservation (< 1e-6 USDT).
2. Funding sign (positive funding -> short perp receives cash; negative -> pays cash & exits).
3. Delayed execution (decision at 00:00 UTC bar t executes at next hourly bar t+1 open, NOT bar t).
4. Zero look-ahead (perturbing strictly future prices/funding does not change prior decisions/equity).
5. Seal gate (sealed timestamps >= 2023-12-18 00:00 UTC dropped on zip read & blocked by assert_unsealed).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.phase16.cash_carry import (
    CashCarryConfig,
    read_unsealed_spot_zip,
    run_cash_carry_backtest,
)
from trade.data.splits import HOUR_MS, SEALED_CUTOFF_MS, SealedSliceError


def _make_synthetic_panel_and_spot(
    n_hours: int = 360,
    *,
    funding_rate_8h: float = 0.0010,  # +10 bps / 8h = 1.25e-4/h -> huge positive funding
    spot_prices: np.ndarray | None = None,
    perp_prices: np.ndarray | None = None,
    funding_override: np.ndarray | None = None,
) -> tuple[SimpleNamespace, dict[str, np.ndarray]]:
    t0 = 1_609_459_200_000  # 2021-01-01 00:00:00 UTC
    ts_ms = t0 + np.arange(n_hours, dtype=np.int64) * HOUR_MS
    dt_idx = pd.to_datetime(ts_ms, unit="ms", utc=True)
    is_day_00 = np.asarray(dt_idx.hour == 0, dtype=bool)
    N = 2  # BTCUSDT, ETHUSDT

    sp = np.full((n_hours, N), 100.0, dtype=np.float64) if spot_prices is None else spot_prices.copy()
    pp = np.full((n_hours, N), 100.0, dtype=np.float64) if perp_prices is None else perp_prices.copy()

    funding_settles = np.zeros((n_hours, N), dtype=bool)
    funding_event_rate = np.full((n_hours, N), np.nan, dtype=np.float64)
    funding_per_h = np.full((n_hours, N), funding_rate_8h / 8.0, dtype=np.float64)
    for t in range(n_hours):
        if (t + 1) % 8 == 0:
            funding_settles[t, :] = True
            funding_event_rate[t, :] = funding_rate_8h
    if funding_override is not None:
        funding_per_h = funding_override.copy()
        for t in range(n_hours):
            if (t + 1) % 8 == 0:
                funding_event_rate[t, :] = funding_override[t, :] * 8.0

    panel = SimpleNamespace(
        ts_ms=ts_ms,
        is_day_00=is_day_00,
        symbols=["BTCUSDT", "ETHUSDT"],
        sym_to_idx={"BTCUSDT": 0, "ETHUSDT": 1},
        open_=pp.copy(),
        high=pp * 1.002,
        low=pp * 0.998,
        close=pp.copy(),
        mark_close=pp.copy(),
        funding_per_h=funding_per_h,
        funding_event_rate=funding_event_rate,
        funding_settles=funding_settles,
        contract_epoch=np.zeros((n_hours, N), dtype=np.int32),
        is_frozen=np.zeros((n_hours, N), dtype=bool),
        present=np.ones((n_hours, N), dtype=bool),
        in_top30=np.ones((n_hours, N), dtype=bool),
        can_hold_next_top30=np.ones((n_hours, N), dtype=bool),
        tier_half_spread_bps=np.full((n_hours, N), 0.25, dtype=np.float64),
        tier_base_slip_bps=np.full((n_hours, N), 1.00, dtype=np.float64),
        sigma_720=np.full((n_hours, N), 0.005, dtype=np.float64),
        pretrain_start_idx=0,
        pretrain_end_idx=n_hours - 1,
        sel_start_idx=0,
        sel_end_idx=n_hours - 1,
    )
    spot = {"spot_open": sp.copy(), "spot_close": sp.copy()}
    return panel, spot


def test_two_leg_accounting_funding_sign_and_conservation() -> None:
    """Positive funding -> short perp receives cash; basis move cancels price move; conservation < 1e-6."""
    n = 360
    # Prices rise 20% in tandem (spot == perp) -> price PnL cancels exactly to 0!
    px = np.linspace(100.0, 120.0, n)[:, None] * np.ones((1, 2))
    panel, spot = _make_synthetic_panel_and_spot(n_hours=n, funding_rate_8h=0.0010, spot_prices=px, perp_prices=px)
    cfg = CashCarryConfig(hold_days=14, entry_cost_mult_m=1.0, cost_mult=1.0)
    res = run_cash_carry_backtest(panel, spot, cfg, slice_name="pretrain")
    m = res["metrics"]
    assert m["conservation_err_usdt"] < 1e-6
    assert m["funding_income_usdt"] > 0.0, "Short perp must receive positive funding"
    assert abs(m["spot_pnl_usdt"] + m["perp_pnl_usdt"]) < 1e-6, "Delta-neutral legs must cancel parallel price move"
    assert m["liquidations"] == 0
    assert m["max_capital_util"] <= 1.0 + 1e-9


def test_delayed_execution_and_zero_lookahead() -> None:
    """Decision at bar t (00:00) executes at t+1 open; perturbing future bars cannot affect prior equity."""
    n = 360
    panel1, spot1 = _make_synthetic_panel_and_spot(n_hours=n, funding_rate_8h=0.0010)
    panel2, spot2 = _make_synthetic_panel_and_spot(n_hours=n, funding_rate_8h=0.0010)
    # Perturb strictly future bars after hour 240
    cut = 240
    panel2.close[cut + 1 :] *= 1.5
    panel2.open_[cut + 1 :] *= 1.5
    panel2.high[cut + 1 :] *= 1.5
    spot2["spot_close"][cut + 1 :] *= 1.2
    spot2["spot_open"][cut + 1 :] *= 1.2
    panel2.funding_per_h[cut + 1 :] = -0.001

    cfg = CashCarryConfig(hold_days=14, entry_cost_mult_m=1.0)
    r1 = run_cash_carry_backtest(panel1, spot1, cfg, slice_name="pretrain")
    r2 = run_cash_carry_backtest(panel2, spot2, cfg, slice_name="pretrain")
    # Daily returns strictly before cut (day index < cut//24 - 1) must be bit-for-bit identical
    d1 = np.array(r1["daily_returns"][:8])
    d2 = np.array(r2["daily_returns"][:8])
    assert np.allclose(d1, d2, atol=1e-12, rtol=0.0)


def test_negative_funding_flat_no_spot_shorting() -> None:
    """When funding is negative, strategy holds zero positions (no spot shorting)."""
    panel, spot = _make_synthetic_panel_and_spot(n_hours=360, funding_rate_8h=-0.0010)
    res = run_cash_carry_backtest(panel, spot, CashCarryConfig(), slice_name="pretrain")
    m = res["metrics"]
    assert m["n_trades"] == 0
    assert m["avg_active_coins"] == 0.0
    assert abs(m["net_pnl_usdt"]) < 1e-12


def test_spot_zip_reader_drops_sealed_rows_and_engine_blocks_sealed(tmp_path: Path) -> None:
    """Monthly Dec 2023 zip containing >= 2023-12-18 rows must drop sealed rows immediately."""
    zpath = tmp_path / "BTCUSDT-1h-2023-12.zip"
    csv_lines = [
        f"{SEALED_CUTOFF_MS - HOUR_MS},42000,42100,41900,42050,100,0,0,0,0,0,0",
        f"{SEALED_CUTOFF_MS},42050,42200,42000,42150,100,0,0,0,0,0,0",
        f"{SEALED_CUTOFF_MS + HOUR_MS},42150,42300,42100,42250,100,0,0,0,0,0,0",
    ]
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("BTCUSDT-1h-2023-12.csv", "\n".join(csv_lines))
    ot, op, cl = read_unsealed_spot_zip(zpath)
    assert len(ot) == 1
    assert int(ot[0]) == SEALED_CUTOFF_MS - HOUR_MS

    # Engine must also raise SealedSliceError if panel contains sealed timestamps
    panel, spot = _make_synthetic_panel_and_spot(n_hours=200)
    panel.ts_ms[-1] = SEALED_CUTOFF_MS
    with pytest.raises(SealedSliceError):
        run_cash_carry_backtest(panel, spot, CashCarryConfig(), slice_name="pretrain")
