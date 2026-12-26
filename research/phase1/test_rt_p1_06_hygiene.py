"""RT-P1-06(a-d) pipeline hygiene regression tests.

Covers:
  - (a) schedule-aware ``exp_fund`` honoring ``time_to_next_funding`` (Monograph Sec 5.2)
  - (b) explicit non-zero vol-scaled ``slippage_usdt`` in the Tests 1/2 portfolio loop
  - (c) flat OHLC + ``trades == 0`` frozen-bar inference (already covered in
        ``test_rt_data_loaders.py::test_rt_p1_06c_inferred_frozen_...``)
  - (d) in-fold CV standardization + ``CV_ALPHA_GRID`` upper bound extended to 1e6

Strictly synthetic — zero real data reads, zero sealed-slice access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.pipeline.execution import compute_expected_return_and_risk
from research.pipeline.features import schedule_aware_expected_funding
from research.pipeline.models import (
    CV_ALPHA_GRID,
    CausalLinearQuantileModel,
    _causal_train_time_mask,
)
from research.phase1.run_phase1_proofs import (
    PHASE1_BASE_SLIP_BPS,
    PHASE1_K_VOL_SLIP,
    _simulate_account_oos,
    _slippage_frac_per_side,
)


# ---------------------------------------------------------------------------
# RT-P1-06a — Schedule-aware expected funding
# ---------------------------------------------------------------------------

class TestScheduleAwareFunding:
    def test_horizon_gating_matches_monograph_5_2(self) -> None:
        fph = 0.0001
        iv = 8.0
        # Next payment 6h away: 1h and 4h horizons contain zero settlements
        out6 = schedule_aware_expected_funding(fph, 6.0, (1.0, 4.0, 24.0), iv)
        assert out6.tolist() == pytest.approx([0.0, 0.0, fph * iv * 3.0])
        # Next payment 3h away: 4h horizon contains exactly one settlement
        out3 = schedule_aware_expected_funding(fph, 3.0, (1.0, 4.0, 24.0), iv)
        assert out3.tolist() == pytest.approx([0.0, fph * iv, fph * iv * 3.0])
        # Payment at current bar close (ttnf=0) excluded; next events at 8h, 16h, 24h
        out0 = schedule_aware_expected_funding(fph, 0.0, (1.0, 8.0, 24.0), iv)
        assert out0.tolist() == pytest.approx([0.0, fph * iv, fph * iv * 3.0])
        # Payment exactly at the horizon boundary is included
        out_b = schedule_aware_expected_funding(fph, 4.0, (4.0,), iv)
        assert out_b.tolist() == pytest.approx([fph * iv])

    def test_shapes_interval_broadcast_nan_and_cycle_average(self) -> None:
        rng = np.random.default_rng(7)
        t_len, n = 6, 3
        fph = rng.uniform(0.0, 1e-4, size=(t_len, n))
        ttnf = rng.integers(0, 8, size=(t_len, n)).astype(np.float64)
        iv = np.array([8.0, 4.0, 8.0])
        out = schedule_aware_expected_funding(fph, ttnf, (1.0, 4.0, 24.0), iv[None, :])
        assert out.shape == (t_len, n, 3)
        assert np.all(out >= 0.0)

        fph_nan = fph.copy()
        ttnf_nan = ttnf.copy()
        fph_nan[0, 0] = np.nan
        ttnf_nan[1, 2] = np.nan
        out_nan = schedule_aware_expected_funding(
            fph_nan, ttnf_nan, (1.0, 4.0, 24.0), iv[None, :]
        )
        assert np.isnan(out_nan[0, 0]).all()
        assert np.isnan(out_nan[1, 2]).all()

        # Cycle average over ttnf = 0..iv-1 equals the naive per-hour accrual fph*h
        for h in (1.0, 4.0, 8.0, 24.0):
            for interval in (4.0, 8.0):
                ttnf_cycle = np.arange(int(interval), dtype=np.float64)
                vals = schedule_aware_expected_funding(
                    np.full(ttnf_cycle.shape, 1e-4), ttnf_cycle, (h,), interval
                )[:, 0]
                assert float(np.mean(vals)) == pytest.approx(1e-4 * h)

        with pytest.raises(ValueError):
            schedule_aware_expected_funding(1e-4, 1.0, (0.0,), 8.0)
        with pytest.raises(ValueError):
            schedule_aware_expected_funding(1e-4, 1.0, (4.0,), 0.0)

    def test_schedule_aware_funding_zeroes_1h_edge_when_payment_is_6h_away(self) -> None:
        q = np.zeros((1, 1, 7), dtype=np.float64)
        sigma = np.array([0.01])
        f_sched = schedule_aware_expected_funding(0.001, 6.0, (1.0,), 8.0).reshape(1, 1)
        assert f_sched[0, 0] == 0.0
        e_sched, _ = compute_expected_return_and_risk(
            q, sigma, f_sched, horizons=(1.0,), w_h=(1.0,)
        )
        e_naive, _ = compute_expected_return_and_risk(
            q, sigma, np.array([[0.001]]), horizons=(1.0,), w_h=(1.0,)
        )
        assert e_sched[0] == pytest.approx(0.0)
        assert e_naive[0] == pytest.approx(-0.001)


# ---------------------------------------------------------------------------
# RT-P1-06b — Explicit non-zero slippage in Tests 1/2 portfolio loop
# ---------------------------------------------------------------------------

def _make_tiny_market(n_bars: int = 90, n_coins: int = 2, seed: int = 20260106) -> dict:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.005, size=(n_bars, n_coins))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    p_bar = close * (1.0 + rng.normal(0.0, 0.0002, size=(n_bars, n_coins)))
    ts = pd.date_range("2022-01-01 00:00:00Z", periods=n_bars, freq="1h")
    hours = np.asarray(ts.hour, dtype=np.float64)
    ttnf = np.tile(((8.0 - (hours % 8.0)) % 8.0)[:, None], (1, n_coins))
    settles = np.tile(((hours % 8.0) == 0.0)[:, None].astype(np.float64), (1, n_coins))
    funding_payment = settles * (2e-5 * 8.0)
    specs = [
        {
            "symbol": f"SYN{i}USDT",
            "min_notional": 5.0,
            "lot_step": 0.001,
            "lot_min_qty": 0.001,
            "spread_bps": 2.0,
            "funding_interval_h": 8,
        }
        for i in range(n_coins)
    ]
    return {
        "close": close,
        "p_bar": p_bar,
        "funding_per_h": np.full((n_bars, n_coins), 2e-5),
        "funding_payment": funding_payment,
        "time_to_next_funding": ttnf,
        "funding_interval_h": np.full(n_coins, 8.0),
        "specs": specs,
        "timestamps": ts,
        "train_end": 45,
        "alt5_indices": list(range(n_coins)),
    }


class TestExplicitSlippage:
    def test_slippage_fraction_positive_and_monotone_in_sigma(self) -> None:
        sig = np.array([0.0, 0.001, 0.01, 0.05])
        frac = _slippage_frac_per_side(sig)
        assert frac.shape == sig.shape
        assert np.all(frac > 0.0)
        assert np.all(np.diff(frac) > 0.0)
        assert frac[0] == pytest.approx(PHASE1_BASE_SLIP_BPS * 1e-4)
        assert frac[1] == pytest.approx(PHASE1_BASE_SLIP_BPS * 1e-4 + PHASE1_K_VOL_SLIP * 0.001)

    def test_simulated_oos_account_reports_nonzero_slippage(self) -> None:
        market = _make_tiny_market()
        n_bars = market["close"].shape[0]
        q_row = np.array([-0.2, 0.1, 0.5, 1.0, 1.5, 1.8, 2.0])
        q_by_h = {h: np.broadcast_to(q_row, (n_bars, 2, 7)).copy() for h in (1, 4, 24)}
        sim = _simulate_account_oos(
            market,
            q_by_h,
            np.full((n_bars, 2), 0.005),
            10_000.0,
            [0, 1],
            monthly_fixed_usd=0.0,
            cov_window=30,
        )
        ps = sim["pnl_summary"]
        assert ps["slippage_usdt"] > 0.0
        assert ps["total_costs_usdt"] == pytest.approx(
            ps["fees_usdt"]
            + ps["spread_usdt"]
            + ps["slippage_usdt"]
            + ps["rounding_drag_usdt"]
            + ps["funding_usdt"]
            + ps["fixed_cost_usdt"]
        )
        assert sim["active_bar_frac"] > 0.0


# ---------------------------------------------------------------------------
# RT-P1-06d — In-fold CV standardization & extended CV_ALPHA_GRID
# ---------------------------------------------------------------------------

def _make_regression_panel(t_len: int = 120, n_coins: int = 2, seed: int = 4321):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(t_len, n_coins, 2))
    X[60:96] = X[60:96] * 5.0 + 50.0  # strong regime shift inside train
    y = 0.25 * X[:, :, 0] - 0.1 * X[:, :, 1] + rng.normal(0.0, 0.2, size=(t_len, n_coins))
    return X, y


class TestInFoldScalerAndAlphaGrid:
    def test_cv_alpha_grid_extended_to_1e6(self) -> None:
        assert CV_ALPHA_GRID[-1] == 1_000_000.0
        assert 50_000.0 in CV_ALPHA_GRID
        assert list(CV_ALPHA_GRID) == sorted(CV_ALPHA_GRID)
        assert len(set(CV_ALPHA_GRID)) == len(CV_ALPHA_GRID)

    def test_cv_fold_scalers_fit_only_on_fold_training_rows(self) -> None:
        X, y = _make_regression_panel()
        train_end = 96
        model = CausalLinearQuantileModel(horizons=(4,), alpha="cv", n_cv_folds=4)
        model.fit(X, y, train_end=train_end)
        stats = model.cv_fold_scaler_stats_
        assert len(stats) == 4
        assert model.scaler_["fit_end"] == train_end

        t_mask = _causal_train_time_mask(X.shape[0], train_end, 4, strict_pbar_buffer=True)
        valid_idx = np.flatnonzero(t_mask)
        t_lo, t_hi = int(valid_idx[0]), int(valid_idx[-1]) + 1
        edges = np.linspace(t_lo, t_hi, 5, dtype=np.int64)
        purge = 4 + 2
        row_ok = np.all(np.isfinite(X), axis=-1) & np.isfinite(y) & t_mask[:, None]
        for k, st in enumerate(stats):
            val_start, val_end = int(edges[k]), int(edges[k + 1])
            tr_time = np.zeros(X.shape[0], dtype=bool)
            tr_time[t_lo:t_hi] = True
            tr_time[max(t_lo, val_start - purge) : min(t_hi, val_end + purge)] = False
            fold_rows = X[row_ok & tr_time[:, None]]
            assert st["n_fit_rows"] == fold_rows.shape[0]
            assert st["mean"] == pytest.approx(fold_rows.mean(axis=0), rel=1e-12, abs=1e-12)
            assert st["std"] == pytest.approx(fold_rows.std(axis=0), rel=1e-12, abs=1e-12)

        full_mean = X[:train_end].reshape(-1, X.shape[-1]).mean(axis=0)
        assert np.max(np.abs(stats[0]["mean"] - full_mean)) > 1e-3

    def test_cv_selection_and_fold_scalers_ignore_oos_perturbation(self) -> None:
        X, y = _make_regression_panel()
        train_end = 96
        m1 = CausalLinearQuantileModel(horizons=(4,), alpha="cv", n_cv_folds=4)
        m1.fit(X, y, train_end=train_end)

        X2 = X.copy()
        X2[train_end:] = X2[train_end:] * 1000.0 + 777.0
        y2 = y.copy()
        y2[train_end:] = y2[train_end:] * (-1000.0) + 555.0
        m2 = CausalLinearQuantileModel(horizons=(4,), alpha="cv", n_cv_folds=4)
        m2.fit(X2, y2, train_end=train_end)

        assert m1.alpha_by_horizon_[4] == m2.alpha_by_horizon_[4]
        assert len(m1.cv_fold_scaler_stats_) == len(m2.cv_fold_scaler_stats_)
        for s1, s2 in zip(m1.cv_fold_scaler_stats_, m2.cv_fold_scaler_stats_):
            assert s1["n_fit_rows"] == s2["n_fit_rows"]
            assert np.array_equal(s1["mean"], s2["mean"])
            assert np.array_equal(s1["std"], s2["std"])
        assert np.array_equal(m1.coef_[4], m2.coef_[4])
        assert m1.intercept_[4] == m2.intercept_[4]
