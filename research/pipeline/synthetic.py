"""Deterministic synthetic market generator for Phase 1 pipeline proofs.

Implements the locked synthetic environment specification from
``research/phase1/phase1_preregistration.md`` Sec 3 & Sec 5:

- N = 10 correlated USDT-M perpetual contracts (2 majors + 8 alts, including
  a fixed 5-coin alt subset fitting a 100 USDT account with
  ``smallest_valid_order_usdt <= $6.00`` and ``lot_step_usdt <= $1.00``).
- T = 4,320 hourly bars (180 calendar days), split 2,160 train / 2,160 OOS.
- Crypto nuisance dynamics: GARCH(1,1) volatility clustering, multivariate
  Student-t (df = 5) innovations with cross-coin equicorrelation rho ≈ 0.65,
  rare joint synthetic flash crashes, realistic funding payments (8h / 4h
  intervals with ±47 ms calc_time jitter), and exact non-overlapping 1m
  post-close ``P_bar`` sub-bars (+1..+5m) with bid-ask bounce noise applied
  only to ``P_close``.
- Modes:
    - ``"null"``: strictly zero conditional predictability across all N coins
      and all horizons h in {1, 4, 24}.
    - ``"planted_weak"``: strictly causal weak signal planted from past
      observable features (lagged 4h momentum + persistent funding carry) onto
      future hourly innovations, targeting OOS h=4h IC ≈ 0.07 (~53-54% hit
      rate) with zero look-ahead leakage.
- Deliberate-leak injectors for Test 3 (``SEED_LEAK = 20260103``):
    - ``inject_feature_shift_leak``: leaks 1-bar future return into ``r_1h``.
    - ``inject_close_fill_leak``: substitutes candle-close ``P_t`` for ``P_bar_t``.
    - ``inject_scaler_leak``: scales features using full-sample std/mean.

All randomness is deterministically derived via ``numpy.random.SeedSequence``.
All parameters below are ``assumed`` synthetic testbed constants unless
explicitly tagged as calibrated from Phase 0 ``measured`` snapshots.
"""

from __future__ import annotations

import copy
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

# Locked Phase 1 seeds (phase1_preregistration.md Sec 3)
SEED_NULL: int = 20260101
SEED_PLANTED: int = 20260102
SEED_LEAK: int = 20260103
SEED_POSRULE: int = 20260104

# Shared synthetic environment constants (phase1_preregistration.md Sec 5.1)
N_COINS: int = 10
T_BARS: int = 4320
TRAIN_END: int = 2160
START_UTC: str = "2023-01-01 00:00:00"

# Realistic Binance-like specs (calibrated against Phase 0 snapshot
# research/phase0/symbol_feasibility.parquet; synthetic parameters assumed).
# Indices 2..6 form the fixed 5-coin alt subset fitting 100 USDT:
# smallest_valid_order_usdt <= $6.00 and lot_step_usdt <= $1.00.
DEFAULT_COIN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "symbol": "BTCUSDT",
        "init_price": 50000.0,
        "min_notional": 50.0,
        "step_size": 0.001,
        "lot_step": 0.001,
        "mkt_lot_step": 0.001,
        "min_qty": 0.001,
        "lot_min_qty": 0.001,
        "mkt_lot_min_qty": 0.001,
        "tick_size": 0.1,
        "spread_bps": 0.2,
        "base_vol_1h": 0.0050,
        "funding_interval_h": 8,
        "l1_depth_usdt": 150000.0,
        "is_major": True,
        "in_alt5": False,
    },
    {
        "symbol": "ETHUSDT",
        "init_price": 1600.0,
        "min_notional": 20.0,
        "step_size": 0.001,
        "lot_step": 0.001,
        "mkt_lot_step": 0.001,
        "min_qty": 0.001,
        "lot_min_qty": 0.001,
        "mkt_lot_min_qty": 0.001,
        "tick_size": 0.01,
        "spread_bps": 0.3,
        "base_vol_1h": 0.0058,
        "funding_interval_h": 8,
        "l1_depth_usdt": 90000.0,
        "is_major": True,
        "in_alt5": False,
    },
    {
        "symbol": "XRPUSDT",
        "init_price": 0.80,
        "min_notional": 5.0,
        "step_size": 0.1,
        "lot_step": 0.1,
        "mkt_lot_step": 0.1,
        "min_qty": 0.1,
        "lot_min_qty": 0.1,
        "mkt_lot_min_qty": 0.1,
        "tick_size": 0.0001,
        "spread_bps": 1.2,
        "base_vol_1h": 0.0068,
        "funding_interval_h": 8,
        "l1_depth_usdt": 25000.0,
        "is_major": False,
        "in_alt5": True,
    },
    {
        "symbol": "DOGEUSDT",
        "init_price": 0.050,
        "min_notional": 5.0,
        "step_size": 1.0,
        "lot_step": 1.0,
        "mkt_lot_step": 1.0,
        "min_qty": 1.0,
        "lot_min_qty": 1.0,
        "mkt_lot_min_qty": 1.0,
        "tick_size": 0.00001,
        "spread_bps": 1.8,
        "base_vol_1h": 0.0074,
        "funding_interval_h": 8,
        "l1_depth_usdt": 22000.0,
        "is_major": False,
        "in_alt5": True,
    },
    {
        "symbol": "ADAUSDT",
        "init_price": 0.130,
        "min_notional": 5.0,
        "step_size": 1.0,
        "lot_step": 1.0,
        "mkt_lot_step": 1.0,
        "min_qty": 1.0,
        "lot_min_qty": 1.0,
        "mkt_lot_min_qty": 1.0,
        "tick_size": 0.0001,
        "spread_bps": 2.0,
        "base_vol_1h": 0.0072,
        "funding_interval_h": 8,
        "l1_depth_usdt": 18000.0,
        "is_major": False,
        "in_alt5": True,
    },
    {
        "symbol": "SUIUSDT",
        "init_price": 0.580,
        "min_notional": 5.0,
        "step_size": 0.1,
        "lot_step": 0.1,
        "mkt_lot_step": 0.1,
        "min_qty": 0.1,
        "lot_min_qty": 0.1,
        "mkt_lot_min_qty": 0.1,
        "tick_size": 0.0001,
        "spread_bps": 1.7,
        "base_vol_1h": 0.0078,
        "funding_interval_h": 4,
        "l1_depth_usdt": 16000.0,
        "is_major": False,
        "in_alt5": True,
    },
    {
        "symbol": "STRKUSDT",
        "init_price": 0.067,
        "min_notional": 5.0,
        "step_size": 0.1,
        "lot_step": 0.1,
        "mkt_lot_step": 0.1,
        "min_qty": 0.1,
        "lot_min_qty": 0.1,
        "mkt_lot_min_qty": 0.1,
        "tick_size": 0.00001,
        "spread_bps": 1.5,
        "base_vol_1h": 0.0080,
        "funding_interval_h": 4,
        "l1_depth_usdt": 14000.0,
        "is_major": False,
        "in_alt5": True,
    },
    {
        "symbol": "SOLUSDT",
        "init_price": 61.20,
        "min_notional": 5.0,
        "step_size": 0.01,
        "lot_step": 0.01,
        "mkt_lot_step": 0.01,
        "min_qty": 0.01,
        "lot_min_qty": 0.01,
        "mkt_lot_min_qty": 0.01,
        "tick_size": 0.01,
        "spread_bps": 1.6,
        "base_vol_1h": 0.0076,
        "funding_interval_h": 8,
        "l1_depth_usdt": 45000.0,
        "is_major": False,
        "in_alt5": False,
    },
    {
        "symbol": "LINKUSDT",
        "init_price": 8.00,
        "min_notional": 20.0,
        "step_size": 0.01,
        "lot_step": 0.01,
        "mkt_lot_step": 0.01,
        "min_qty": 0.01,
        "lot_min_qty": 0.01,
        "mkt_lot_min_qty": 0.01,
        "tick_size": 0.001,
        "spread_bps": 1.3,
        "base_vol_1h": 0.0068,
        "funding_interval_h": 8,
        "l1_depth_usdt": 28000.0,
        "is_major": False,
        "in_alt5": False,
    },
    {
        "symbol": "NEARUSDT",
        "init_price": 2.25,
        "min_notional": 5.0,
        "step_size": 1.0,
        "lot_step": 1.0,
        "mkt_lot_step": 1.0,
        "min_qty": 1.0,
        "lot_min_qty": 1.0,
        "mkt_lot_min_qty": 1.0,
        "tick_size": 0.001,
        "spread_bps": 3.5,
        "base_vol_1h": 0.0075,
        "funding_interval_h": 8,
        "l1_depth_usdt": 15000.0,
        "is_major": False,
        "in_alt5": False,
    },
)

ALT5_INDICES: tuple[int, ...] = tuple(
    idx for idx, s in enumerate(DEFAULT_COIN_SPECS) if s["in_alt5"]
)
ALT5_SYMBOLS: tuple[str, ...] = tuple(
    DEFAULT_COIN_SPECS[idx]["symbol"] for idx in ALT5_INDICES
)


def _enrich_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Attach exact Decimal-derived min valid order fields to a coin spec."""
    out = dict(spec)
    price_d = Decimal(str(out["init_price"]))
    step_d = max(Decimal(str(out["lot_step"])), Decimal(str(out["mkt_lot_step"])))
    min_qty_d = max(Decimal(str(out["lot_min_qty"])), Decimal(str(out["mkt_lot_min_qty"])))
    min_notional_d = Decimal(str(out["min_notional"]))
    step_usdt = step_d * price_d
    # Smallest integer k >= 1 such that k * step >= min_qty and k * step * price >= min_notional
    k_notional = int((min_notional_d / step_usdt).to_integral_value(rounding="ROUND_CEILING"))
    k_qty = int((min_qty_d / step_d).to_integral_value(rounding="ROUND_CEILING"))
    min_valid_steps = max(1, k_notional, k_qty)
    out["effective_step"] = float(step_d)
    out["effective_min_qty"] = float(min_qty_d)
    out["lot_step_usdt"] = float(step_usdt)
    out["min_valid_steps"] = min_valid_steps
    out["smallest_valid_order_usdt"] = float(step_usdt * min_valid_steps)
    return out


def _equicorr_cholesky(n: int, rho: float) -> np.ndarray:
    """Return lower Cholesky factor of equicorrelation matrix (1-rho)I + rho 11^T."""
    corr = np.full((n, n), rho, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    return np.linalg.cholesky(corr)


def _draw_multivariate_t(
    rng: np.random.Generator,
    t_steps: int,
    chol: np.ndarray,
    df: float = 5.0,
) -> np.ndarray:
    """Draw unit-variance multivariate Student-t innovations of shape (T, N).

    Uses ``z ~ N(0, R)`` scaled by ``sqrt(df / chi2(df))`` and normalized by
    ``sqrt((df - 2) / df)`` so marginal variance is exactly 1.0 and cross-coin
    correlation equals ``R = chol @ chol.T`` while inducing joint tail events.
    """
    n = chol.shape[0]
    z = rng.standard_normal((t_steps, n)) @ chol.T
    chi2_draws = rng.chisquare(df, size=(t_steps, 1))
    scale = np.sqrt(df / chi2_draws) * np.sqrt((df - 2.0) / df)
    return z * scale


def _causal_ewma_vol(
    log_rets: np.ndarray,
    halflife_h: float = 24.0,
    min_vol: float = 1e-4,
) -> np.ndarray:
    """Strictly causal EWMA hourly volatility estimator using returns up to bar t.

    Uses ``log_rets[0..t]`` only (zero look-ahead). Bar 0 falls back to a tiny
    positive floor until bar 1 return is observed.
    """
    t_steps, n = log_rets.shape
    lam = float(np.exp(-np.log(2.0) / halflife_h))
    var = np.empty((t_steps, n), dtype=np.float64)
    # Seed variance from bar-1 magnitude only after bar 0; bar 0 is masked in features
    init_var = np.full(n, 0.0065**2, dtype=np.float64)
    cur = init_var.copy()
    for t in range(t_steps):
        if t == 0:
            var[t] = cur
        else:
            r = log_rets[t]
            r_clean = np.where(np.isfinite(r), r, 0.0)
            cur = lam * cur + (1.0 - lam) * (r_clean * r_clean)
            var[t] = cur
    return np.maximum(np.sqrt(var), min_vol)


def generate_synthetic_market(
    seed: int,
    mode: str = "null",
    n_coins: int = N_COINS,
    t_bars: int = T_BARS,
    train_end: int = TRAIN_END,
    rho: float = 0.65,
    df: float = 5.0,
    garch_alpha: float = 0.05,
    garch_beta: float = 0.92,
    crash_prob: float = 0.0014,
    funding_ar: float = 0.92,
    funding_sigma: float = 0.000022,
    kappa_mom: float = 0.022,
    kappa_fund: float = 0.042,
) -> dict[str, Any]:
    """Generate a deterministic synthetic USDT-M perpetual market dataset.

    Parameters
    ----------
    seed:
        Integer seed fed into ``numpy.random.SeedSequence(seed)``.
    mode:
        ``"null"`` (zero conditional predictability) or ``"planted_weak"``
        (strictly causal lagged momentum + funding carry signal targeting
        OOS ``h = 4h`` IC ≈ 0.07).
    n_coins:
        Number of perpetual contracts (default 10).
    t_bars:
        Total hourly bars (default 4,320 = 180 days).
    train_end:
        Train/OOS split index (default 2,160 = 90 days).
    rho:
        Cross-coin equicorrelation target (default 0.65).
    df:
        Student-t degrees of freedom (default 5.0).
    garch_alpha, garch_beta:
        GARCH(1,1) parameters with persistence ``alpha + beta = 0.98``.
    crash_prob:
        Per-hour Bernoulli probability of a joint flash crash (~7 per 180d).
    funding_ar, funding_sigma:
        AR(1) persistence and unconditional std of hourly-scaled funding rate.
    kappa_mom, kappa_fund:
        Causal drift amplitudes used only when ``mode == "planted_weak"``.
    """
    if mode not in ("null", "planted_weak"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'null' or 'planted_weak'.")
    if n_coins != len(DEFAULT_COIN_SPECS):
        raise ValueError(
            f"n_coins={n_coins} does not match DEFAULT_COIN_SPECS length {len(DEFAULT_COIN_SPECS)}."
        )

    ss = np.random.SeedSequence(int(seed))
    s_innov, s_crash, s_subbar, s_bounce, s_fund, s_vol, s_wick = ss.spawn(7)
    rng_innov = np.random.default_rng(s_innov)
    rng_crash = np.random.default_rng(s_crash)
    rng_subbar = np.random.default_rng(s_subbar)
    rng_bounce = np.random.default_rng(s_bounce)
    rng_fund = np.random.default_rng(s_fund)
    rng_vol = np.random.default_rng(s_vol)
    rng_wick = np.random.default_rng(s_wick)

    specs = [_enrich_spec(s) for s in DEFAULT_COIN_SPECS[:n_coins]]
    symbols = [s["symbol"] for s in specs]
    specs_by_symbol = {s["symbol"]: s for s in specs}

    base_vol = np.array([s["base_vol_1h"] for s in specs], dtype=np.float64)
    init_price = np.array([s["init_price"] for s in specs], dtype=np.float64)
    spread_bps = np.array([s["spread_bps"] for s in specs], dtype=np.float64)
    intervals_h = np.array([s["funding_interval_h"] for s in specs], dtype=np.float64)

    timestamps = pd.date_range(START_UTC, periods=t_bars, freq="1h", tz="UTC")
    ts_ms = (timestamps.asi8 // 1_000_000).astype(np.int64)

    # 1. Funding process (strictly exogenous AR(1), independent of future noise)
    # funding_hourly[t, i] is the per-hour equivalent rate observable at bar t close.
    # Realistic Binance-scale std: 0.000022/h ≈ 1.76 bps per 8h. Zero mean removes
    # spurious static short-carry edge in null and planted worlds alike.
    fund_mean = 0.0
    z_fund = np.zeros((t_bars, n_coins), dtype=np.float64)
    fund_common = rng_fund.standard_normal(t_bars)
    fund_idio = rng_fund.standard_normal((t_bars, n_coins))
    fund_shock = np.sqrt(0.60) * fund_common[:, None] + np.sqrt(0.40) * fund_idio
    for t in range(1, t_bars):
        z_fund[t] = funding_ar * z_fund[t - 1] + np.sqrt(1.0 - funding_ar**2) * fund_shock[t]
    funding_hourly = fund_mean + funding_sigma * z_fund
    funding_hourly = np.clip(funding_hourly, -0.0015, 0.0015)

    # Realized discrete funding payments at 8h / 4h boundaries with ±47ms jitter
    funding_payment = np.zeros((t_bars, n_coins), dtype=np.float64)
    funding_events: list[dict[str, Any]] = []
    for i in range(n_coins):
        iv = int(intervals_h[i])
        for t in range(t_bars):
            hour_of_day = int(timestamps[t].hour)
            if hour_of_day % iv == 0:
                rate = float(funding_hourly[t, i] * iv)
                funding_payment[t, i] = rate
                jitter_ms = int(rng_fund.integers(-47, 48))
                funding_events.append(
                    {
                        "symbol": symbols[i],
                        "bar_index": t,
                        "snapped_time_ms": int(ts_ms[t]),
                        "calc_time_ms": int(ts_ms[t] + jitter_ms),
                        "jitter_ms": jitter_ms,
                        "funding_rate": rate,
                        "interval_h": iv,
                    }
                )

    # 2. Multivariate Student-t innovations & rare unconditioned flash crashes
    chol = _equicorr_cholesky(n_coins, rho)
    eps = _draw_multivariate_t(rng_innov, t_bars, chol, df=df)

    # Flash crashes: joint negative shock, strictly i.i.d. in time (no predictability)
    crash_mask = rng_crash.random(t_bars) < crash_prob
    n_crashes = int(crash_mask.sum())
    crash_shock = np.zeros((t_bars, n_coins), dtype=np.float64)
    if n_crashes > 0:
        beta_scale = np.clip(base_vol / base_vol[0], 0.85, 1.50)
        crash_mag = rng_crash.uniform(0.035, 0.080, size=(n_crashes, 1))
        crash_idio = rng_crash.uniform(0.75, 1.25, size=(n_crashes, n_coins))
        crash_shock[crash_mask] = -crash_mag * beta_scale[None, :] * crash_idio

    # 3. GARCH(1,1) latent volatility + strictly causal returns
    omega = (base_vol**2) * (1.0 - garch_alpha - garch_beta)
    sigma_true = np.zeros((t_bars, n_coins), dtype=np.float64)
    r_true = np.zeros((t_bars, n_coins), dtype=np.float64)
    r_norm = np.zeros((t_bars, n_coins), dtype=np.float64)
    drift_1bar = np.zeros((t_bars, n_coins), dtype=np.float64)

    sigma_true[0] = base_vol
    for t in range(1, t_bars):
        # Update GARCH variance on regular innovation (excluding exogenous flash-crash jump
        # and softly capping extreme t(5) outliers so vol stays in realistic crypto range).
        prev_innov = r_true[t - 1] - drift_1bar[t - 1] - crash_shock[t - 1]
        prev_innov_capped = np.clip(prev_innov, -4.0 * sigma_true[t - 1], 4.0 * sigma_true[t - 1])
        var_t = omega + garch_alpha * (prev_innov_capped**2) + garch_beta * (sigma_true[t - 1] ** 2)
        sigma_true[t] = np.clip(np.sqrt(var_t), 0.0015, 0.028)

        if mode == "planted_weak":
            # Strictly causal signal constructed ONLY from data observable at bar t-1 close
            w_start = max(0, t - 4)
            w_len = t - w_start
            mom_4h = np.sum(r_norm[w_start:t], axis=0) / np.sqrt(max(w_len, 1))
            mom_4h = np.clip(mom_4h, -3.0, 3.0)
            fund_sig = -np.clip(z_fund[t - 1], -3.0, 3.0)
            drift_1bar[t] = (kappa_mom * mom_4h + kappa_fund * fund_sig) * sigma_true[t]
        else:
            drift_1bar[t] = 0.0

        r_true[t] = drift_1bar[t] + sigma_true[t] * eps[t] + crash_shock[t]
        r_norm[t] = np.clip(r_true[t] / sigma_true[t], -10.0, 10.0)

    # 4. Exact non-overlapping 1m sub-bar decomposition for P_bar (+1..+5m after close)
    # Within hour t, minutes 1..5 immediately follow close of bar t-1, so P_bar[t-1]
    # is strictly in the future of P_close[t-1] and strictly disjoint from bounce[t-1].
    # We generate (t_bars + 1) hours' worth of head 5m moves so P_bar[t_bars - 1] is exact.
    sub_std_1m = sigma_true / np.sqrt(60.0)
    # Extra trailing hour volatility = last bar volatility
    sub_std_last = sigma_true[-1] / np.sqrt(60.0)
    head_1m = rng_subbar.normal(0.0, 1.0, size=(t_bars, 5, n_coins))
    extra_head_1m = rng_subbar.normal(0.0, 1.0, size=(5, n_coins))

    # Build Brownian-bridge-consistent head/tail split inside each hour t >= 1:
    # r_true[t] = sum(head_5m[t]) + tail_55m[t], preserving exact total return r_true[t]
    # and zero spurious autocorrelation from P_bar overlap.
    head_ret_5m = np.zeros((t_bars, 5, n_coins), dtype=np.float64)
    p_mid_close = np.zeros((t_bars, n_coins), dtype=np.float64)
    p_mid_close[0] = init_price
    for t in range(1, t_bars):
        # Conditional mean of each of the 5 minutes given total hourly return r_true[t]:
        # E[r_m | sum_{k=1}^{60} r_k = r_true] = r_true / 60
        mean_1m = r_true[t] / 60.0
        # Draw independent Brownian fluctuations orthogonalized to sum over 60m implicitly
        # by scaling exact conditional variance: for 1m in hour, draw 5m deviations around
        # mean_1m with std = sigma_true[t] / sqrt(60) * sqrt(59/60) for noise-matched micro paths.
        # In null mode r_true[t] is strictly independent of past, so head_ret_5m[t] is too.
        head_ret_5m[t] = mean_1m[None, :] + head_1m[t] * (
            sub_std_1m[t][None, :] * np.sqrt(55.0 / 60.0)
        )
        p_mid_close[t] = p_mid_close[t - 1] * np.exp(r_true[t])

    # Trailing 5m after final bar t_bars - 1 (pure zero-drift continuation for P_bar[T-1])
    last_head_ret = extra_head_1m * sub_std_last[None, :]

    # Compute P_bar_1m[t, i, m] = post-close minute m+1 (m=0..4) after bar t close
    p_bar_1m = np.zeros((t_bars, n_coins, 5), dtype=np.float64)
    for t in range(t_bars - 1):
        cum_head = np.cumsum(head_ret_5m[t + 1], axis=0)  # (5, N)
        p_bar_1m[t] = (p_mid_close[t][None, :] * np.exp(cum_head)).T
    cum_last = np.cumsum(last_head_ret, axis=0)
    p_bar_1m[t_bars - 1] = (p_mid_close[t_bars - 1][None, :] * np.exp(cum_last)).T
    p_bar = p_bar_1m.mean(axis=2)

    # 5. Bid-ask bounce noise applied ONLY to observed P_close (NOT to P_bar!)
    # Realistic bounce amplitude >= 4 bps half-spread equivalent in bounce noise so
    # Test 3(b) (substituting P_close for P_bar) produces a clean bounce distortion.
    bounce_half_bps = np.maximum(spread_bps * 0.5, 2.5)
    bounce_sign = rng_bounce.choice(np.array([-1.0, 1.0]), size=(t_bars, n_coins))
    bounce_log = bounce_sign * (bounce_half_bps[None, :] * 1e-4)
    p_close = p_mid_close * np.exp(bounce_log)

    p_open = np.empty_like(p_close)
    p_open[0] = init_price
    p_open[1:] = p_mid_close[:-1]

    # Intra-bar wicks (guaranteed H >= max(O, C, P_bar_1m_prev), L <= min(O, C, P_bar_1m_prev))
    wick_up = np.abs(rng_wick.standard_normal((t_bars, n_coins))) * sigma_true * 0.45
    wick_dn = np.abs(rng_wick.standard_normal((t_bars, n_coins))) * sigma_true * 0.45
    base_hi = np.maximum(p_open, p_close)
    base_lo = np.minimum(p_open, p_close)
    p_high = base_hi * np.exp(wick_up)
    p_low = base_lo * np.exp(-wick_dn)
    # Reflect flash crash intra-bar downward spike accurately
    p_low = np.where(crash_shock < 0.0, p_low * np.exp(-0.005), p_low)

    # Synthetic volume & trade counts (positive, correlated with |r_true| / sigma)
    abs_z = np.abs(r_norm)
    base_qvol = np.array([s["l1_depth_usdt"] * 25.0 for s in specs], dtype=np.float64)
    vol_mult = np.exp(rng_vol.normal(0.0, 0.45, size=(t_bars, n_coins))) * (1.0 + 0.5 * abs_z)
    quote_volume = base_qvol[None, :] * vol_mult
    volume = quote_volume / np.maximum(p_close, 1e-12)
    trades = np.maximum(50, np.round(vol_mult * 1500.0)).astype(np.int64)

    # Mark price ≈ latent mid close; premium index proxy tied to funding rate
    mark_close = p_mid_close.copy()
    premium_index = funding_hourly * intervals_h * 0.85

    # Exact hours until next scheduled funding settlement at each bar (strictly causal schedule)
    time_to_next_funding = np.zeros((t_bars, n_coins), dtype=np.float64)
    hours_of_day = np.asarray(timestamps.hour, dtype=np.int64)
    for i in range(n_coins):
        iv = int(intervals_h[i])
        rem = (iv - (hours_of_day % iv)) % iv
        time_to_next_funding[:, i] = rem.astype(np.float64)

    # Causal observed volatility from observed close-to-close log returns
    log_rets_close = np.full((t_bars, n_coins), np.nan, dtype=np.float64)
    log_rets_close[1:] = np.log(p_close[1:] / p_close[:-1])
    sigma_obs = _causal_ewma_vol(log_rets_close, halflife_h=24.0)

    # Achieved correlation diagnostics
    r_valid = log_rets_close[1:]
    corr_mat = np.corrcoef(r_valid, rowvar=False)
    off_diag = corr_mat[~np.eye(n_coins, dtype=bool)]
    achieved_rho = float(np.mean(off_diag))

    # Empirical diagnostic of planted h=4h predictability (on mid/p_bar, zero model fitting)
    pbar_r4 = np.full((t_bars, n_coins), np.nan, dtype=np.float64)
    pbar_r4[:-4] = np.log(p_bar[4:] / p_bar[:-4]) / (sigma_obs[:-4] * 2.0)

    meta = {
        "mode": mode,
        "seed": int(seed),
        "n_coins": n_coins,
        "t_bars": t_bars,
        "train_end": train_end,
        "target_rho": float(rho),
        "achieved_rho": achieved_rho,
        "df": float(df),
        "n_flash_crashes": n_crashes,
        "max_jitter_ms": int(max(abs(e["jitter_ms"]) for e in funding_events)),
        "alt5_max_min_order_usdt": float(
            max(specs[i]["smallest_valid_order_usdt"] for i in ALT5_INDICES)
        ),
        "alt5_max_step_usdt": float(max(specs[i]["lot_step_usdt"] for i in ALT5_INDICES)),
    }
    if mode == "planted_weak":
        # Measure approximate oracle IC of the causal generator driver on OOS h=4h
        driver = np.zeros((t_bars, n_coins), dtype=np.float64)
        for t in range(4, t_bars):
            mom_4h = np.clip(np.sum(r_norm[t - 3 : t + 1], axis=0) / 2.0, -3.0, 3.0)
            fund_sig = -np.clip(z_fund[t], -3.0, 3.0)
            driver[t] = kappa_mom * mom_4h + kappa_fund * fund_sig
        sl = slice(train_end, t_bars - 5)
        x_d = driver[sl].ravel()
        y_d = pbar_r4[sl].ravel()
        ok = np.isfinite(x_d) & np.isfinite(y_d)
        meta["oracle_oos_h4_ic"] = float(np.corrcoef(x_d[ok], y_d[ok])[0, 1])

    return {
        "timestamps": timestamps,
        "symbols": symbols,
        "alt5_indices": list(ALT5_INDICES),
        "alt5_symbols": list(ALT5_SYMBOLS),
        "open": p_open,
        "high": p_high,
        "low": p_low,
        "close": p_close,
        "mid_close": p_mid_close,
        "volume": volume,
        "quote_volume": quote_volume,
        "trades": trades,
        "p_bar": p_bar,
        "p_bar_1m": p_bar_1m,
        "mark_close": mark_close,
        "premium_index": premium_index,
        "funding_rate": funding_payment,
        "funding_payment": funding_payment,
        "funding_hourly": funding_hourly,
        "funding_per_h": funding_hourly,
        "time_to_next_funding": time_to_next_funding,
        "funding_interval_h": intervals_h,
        "funding_events": funding_events,
        "sigma_true": sigma_true,
        "sigma_obs": sigma_obs,
        "specs": specs,
        "specs_by_symbol": specs_by_symbol,
        "train_end": train_end,
        "mode": mode,
        "seed": int(seed),
        "meta": meta,
    }


def inject_feature_shift_leak(
    X: np.ndarray,
    close: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    target_col: str = "r_1h",
    seed: int = SEED_LEAK,
    sigma_obs: np.ndarray | None = None,
) -> np.ndarray:
    """Deliberate-leak helper (Test 3a): leak 1-bar future return into ``r_1h``.

    Handles ``X`` of shape ``(T, N, F)``. For bars ``t < T - 1``, replaces
    feature ``target_col`` (or index 0 if absent) with the strictly future
    1-bar close-to-close log return (vol-normalized if ``sigma_obs`` provided).
    """
    _ = np.random.default_rng(np.random.SeedSequence(int(seed)))
    X_leaked = np.array(X, dtype=np.float64, copy=True)
    if target_col in feature_names:
        col_idx = list(feature_names).index(target_col)
    else:
        col_idx = 0

    t_bars = close.shape[0]
    fut_ret = np.full_like(close, np.nan, dtype=np.float64)
    fut_ret[:-1] = np.log(close[1:] / close[:-1])
    if sigma_obs is not None:
        fut_ret[:-1] = fut_ret[:-1] / np.maximum(sigma_obs[:-1], 1e-6)
    X_leaked[: t_bars - 1, :, col_idx] = fut_ret[: t_bars - 1]
    return X_leaked


def inject_close_fill_leak(
    market: dict[str, Any],
    seed: int = SEED_LEAK,
) -> dict[str, Any]:
    """Deliberate-leak helper (Test 3b): substitute candle-close ``P_t`` for ``P_bar_t``.

    Returns a shallow copy of ``market`` with ``p_bar`` replaced by ``close``
    (which contains synthetic bid-ask bounce noise) and ``p_bar_1m`` replaced
    by constant ``close`` copies so fill-proxy auditors flag it deterministically.
    """
    _ = np.random.default_rng(np.random.SeedSequence(int(seed)))
    leaked = dict(market)
    leaked["p_bar"] = np.array(market["close"], dtype=np.float64, copy=True)
    leaked["p_bar_1m"] = np.repeat(market["close"][:, :, None], 5, axis=2)
    leaked["meta"] = copy.deepcopy(market.get("meta", {}))
    leaked["meta"]["injected_leak"] = "close_fill_substitution"
    return leaked


def inject_scaler_leak(
    X: np.ndarray,
    seed: int = SEED_LEAK,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deliberate-leak helper (Test 3c): scale ``X`` using full-sample mean/std.

    Computes mean and standard deviation across the ENTIRE timeline (train + OOS)
    and returns ``(X_scaled, scaler_stats)`` where ``scaler_stats`` explicitly
    records the full-sample ``fit_end = T`` so causality auditors catch it.
    """
    _ = np.random.default_rng(np.random.SeedSequence(int(seed)))
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 3:
        axes = (0, 1)
    elif arr.ndim == 2:
        axes = (0,)
    else:
        raise ValueError(f"Expected 2D or 3D feature array, got shape {arr.shape}.")

    mean_full = np.nanmean(arr, axis=axes)
    std_full = np.nanstd(arr, axis=axes)
    std_safe = np.where(np.isfinite(std_full) & (std_full > 1e-12), std_full, 1.0)
    mean_safe = np.where(np.isfinite(mean_full), mean_full, 0.0)

    X_scaled = (arr - mean_safe) / std_safe
    scaler_stats = {
        "mean": mean_safe,
        "std": std_safe,
        "fit_start": 0,
        "fit_end": int(arr.shape[0]),
        "uses_future_data": True,
        "n_total": int(arr.shape[0]),
    }
    return X_scaled, scaler_stats
