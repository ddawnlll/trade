"""Phase 1 Synthetic Pipeline Proof Runner (Tests 1, 2, 3, and 4).

Executes the four locked synthetic proofs from
``research/phase1/phase1_preregistration.md`` Sec 5:

- Test 1 — No-Signal Proof (Null World, ``SEED_NULL = 20260101``): ``1a-1d``
- Test 2 — Planted Weak Signal Proof (``SEED_PLANTED = 20260102``): ``2a-2e``
- Test 3 — Deliberate-Leak Canary (``SEED_LEAK = 20260103`` on ``SEED_NULL``): ``3a-3c``
- Test 4 — Position-Rule & Risk-Breaker Invariants (``SEED_POSRULE = 20260104``,
           10,000 random states + deterministic stress cases): ``4.1-4.8``

Writes ``phase1_results.json`` and ``phase1_report.md`` into ``--output-dir``
(default: ``research/phase1``).

Strictly synthetic — ZERO real exchange data reads, ZERO sealed-slice access,
ZERO live orders.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure repository root is importable when invoked directly
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.pipeline.costs import (
    VIP0_TAKER_FEE,
    compute_be_sr_log,
    summarize_net_pnl,
)
from research.pipeline.execution import (
    DailyLossBreaker,
    compute_expected_return_and_risk,
    enforce_non_crossing,
    round_portfolio_no_leverage,
    shrinkage_cov,
    solve_portfolio_positions,
)
from research.pipeline.features import (
    FEATURE_NAMES,
    audit_feature_causality,
    audit_fill_proxy,
    audit_scaler_causality,
    compute_features,
    compute_pbar_targets,
    schedule_aware_expected_funding,
)
from research.pipeline.models import (
    HORIZONS,
    QUANTILES,
    CausalLinearQuantileModel,
    UnconditionalQuantileBaseline,
    block_bootstrap_ci,
    block_bootstrap_indices,
    pinball_loss,
)
from research.pipeline.splits import LeakageDetectedError
from research.pipeline.synthetic import (
    SEED_LEAK,
    SEED_NULL,
    SEED_PLANTED,
    SEED_POSRULE,
    generate_synthetic_market,
    inject_close_fill_leak,
    inject_feature_shift_leak,
    inject_scaler_leak,
)

# Locked preregistration constants
ANNUAL_BARS: float = 8760.0  # 365 * 24 (phase1_preregistration.md Sec 5.1)
BLOCK_LEN: int = 168  # 7 days
N_BOOT: int = 1000
ALPHA: float = 0.05
SIGMA_TARGET_ANN: float = 0.20
SIGMA_TARGET_1H: float = SIGMA_TARGET_ANN / math.sqrt(ANNUAL_BARS)
COV_WINDOW: int = 720  # 30 days
POS_GAMMA: float = 2.0
POS_H: float = 24.0
POS_W_H: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
# RT-P1-06b: assumed explicit slippage model (mirrors Phase 2 mid-tier alt convention)
PHASE1_BASE_SLIP_BPS: float = 2.0
PHASE1_K_VOL_SLIP: float = 0.05
RIDGE_ALPHA: str | float = "cv"
FIXED_MONTHLY_SCENARIOS: tuple[tuple[str, float], ...] = (
    ("$0/mo_local", 0.0),
    ("$2/mo_elec", 2.0),
    ("$5/mo_vps", 5.0),
    ("$10/mo_vps", 10.0),
    ("$20/mo_vps", 20.0),
)
N_FUZZ_STATES: int = 10_000


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Decimal types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def _pooled_ic(pred: np.ndarray, target: np.ndarray) -> float:
    """Pooled Pearson correlation over all finite (t, i) entries."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    y = np.asarray(target, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(y)
    if int(np.sum(ok)) < 3:
        return float("nan")
    ps, ys = p[ok], y[ok]
    if np.std(ps) <= 1e-15 or np.std(ys) <= 1e-15:
        return 0.0
    return float(np.corrcoef(ps, ys)[0, 1])


def _directional_hit_rate(pred: np.ndarray, target: np.ndarray) -> float:
    """Fraction of finite non-zero (pred, target) pairs with matching sign."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    y = np.asarray(target, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(y) & (p != 0.0) & (y != 0.0)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(np.sign(p[ok]) == np.sign(y[ok])))


def _annualized_sharpe(ret_1h: np.ndarray) -> float:
    """Annualized Sharpe ratio from hourly portfolio simple returns."""
    r = np.asarray(ret_1h, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float((np.mean(r) / sd) * math.sqrt(ANNUAL_BARS))


def _extract_panels(market: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ohlcv = {
        "open": market["open"],
        "high": market["high"],
        "low": market["low"],
        "close": market["close"],
        "volume": market["volume"],
    }
    funding = {
        "funding_per_h": market["funding_per_h"],
        "time_to_next_funding": market["time_to_next_funding"],
    }
    return ohlcv, funding


def _slippage_frac_per_side(sigma_1h: np.ndarray | float) -> np.ndarray:
    """Per-side fractional slippage: base + K_VOL_SLIP * sigma_1h (RT-P1-06b).

    Base slippage ``PHASE1_BASE_SLIP_BPS`` and ``PHASE1_K_VOL_SLIP`` are assumed
    constants reused from the Phase 2 mid-tier alt cost convention.
    """
    sig = np.asarray(sigma_1h, dtype=np.float64)
    return PHASE1_BASE_SLIP_BPS * 1e-4 + PHASE1_K_VOL_SLIP * np.maximum(sig, 0.0)


def _simulate_account_oos(
    market: dict[str, Any],
    q_by_h: dict[int, np.ndarray],
    sigma_1h: np.ndarray,
    equity_start: float,
    coin_indices: Sequence[int],
    monthly_fixed_usd: float = 0.0,
    gamma: float = POS_GAMMA,
    H: float = POS_H,
    w_h: Sequence[float] = POS_W_H,
    sigma_target_1h: float = SIGMA_TARGET_1H,
    cov_window: int = COV_WINDOW,
    use_breaker: bool = True,
) -> dict[str, Any]:
    """Run strictly causal OOS portfolio simulation with exact Decimal rounding."""
    idx = list(coin_indices)
    n_sub = len(idx)
    t_bars = market["close"].shape[0]
    train_end = int(market["train_end"])

    close = market["close"][:, idx]
    p_bar = market["p_bar"][:, idx]
    fund_per_h = market["funding_per_h"][:, idx]
    fund_pay = market["funding_payment"][:, idx]
    ttnf = np.asarray(market["time_to_next_funding"], dtype=np.float64)[:, idx]
    fund_interval = market.get("funding_interval_h")
    if fund_interval is None:
        fund_interval_sub = np.full(n_sub, 8.0, dtype=np.float64)
    else:
        fund_interval_sub = np.asarray(fund_interval, dtype=np.float64)[idx]
    specs = [market["specs"][i] for i in idx]
    ts_ms = (market["timestamps"].asi8 // 1_000_000).astype(np.int64)

    spread_half_frac = np.array([s["spread_bps"] * 0.5 * 1e-4 for s in specs], dtype=np.float64)
    c_one_way = VIP0_TAKER_FEE + spread_half_frac

    # Close-to-close log returns strictly for causal covariance estimation
    cc_rets = np.zeros((t_bars, n_sub), dtype=np.float64)
    cc_rets[1:] = np.log(close[1:] / close[:-1])

    # Pre-stack quantiles (T, N_sub, 3, 7)
    q_stack = np.stack([q_by_h[h][:, idx, :] for h in HORIZONS], axis=2)
    sig_sub = sigma_1h[:, idx]
    # RT-P1-06a: schedule-aware total expected funding over each horizon (Monograph Sec 5.2).
    exp_fund_sched = schedule_aware_expected_funding(
        fund_per_h, ttnf, HORIZONS, funding_interval_h=fund_interval_sub[None, :]
    )

    breaker = DailyLossBreaker(limit_frac=0.25)
    a_prev = np.zeros(n_sub, dtype=np.float64)
    prev_pos_exec_usdt = np.zeros(n_sub, dtype=np.float64)

    equity_exec = float(equity_start)
    gross_rets_1h: list[float] = []
    net_rets_1h: list[float] = []

    gross_pnl_total = 0.0
    fees_total = 0.0
    spread_total = 0.0
    slippage_total = 0.0
    rounding_drag_total = 0.0
    funding_total = 0.0
    turnover_notional_total = 0.0
    max_gross_ratio = 0.0
    n_active_bars = 0
    n_rejected_orders = 0
    n_total_orders = 0

    oos_start = train_end
    oos_end = t_bars - 1  # need p_bar[t+1]

    for t in range(oos_start, oos_end):
        q_t = q_stack[t]
        sig_t = sig_sub[t]
        # Skip bar cleanly if features/sigma invalid (hold flat / keep existing)
        if not (np.all(np.isfinite(q_t)) and np.all(np.isfinite(sig_t)) and np.all(sig_t > 0.0)):
            gross_rets_1h.append(0.0)
            net_rets_1h.append(0.0)
            continue

        e_t, s_t = compute_expected_return_and_risk(
            q_t, sig_t, exp_fund_sched[t], horizons=HORIZONS, w_h=w_h
        )
        w_lo = max(1, t - cov_window + 1)
        win_r = cc_rets[w_lo : t + 1]
        cov_t = shrinkage_cov(win_r, shrink=0.5)

        slip_frac_t = _slippage_frac_per_side(sig_t)
        a_t, _m_t, _a_tilde = solve_portfolio_positions(
            e_t=e_t,
            s_t=s_t,
            a_prev=a_prev,
            c_t=c_one_way + slip_frac_t,
            cov_t=cov_t,
            sigma_target=sigma_target_1h,
            gamma=gamma,
            H=H,
        )
        if use_breaker:
            a_t = breaker.apply(int(ts_ms[t]), max(equity_exec, 1e-12), a_t)

        # Continuous position return (for gross Sharpe & exact rounding drag accounting)
        eq_ref = max(equity_exec, 1e-12)
        pos_cont_usdt = a_t * (eq_ref / float(n_sub))

        # Exact Decimal floor-to-step rounding on P_bar[t]
        rounded = round_portfolio_no_leverage(a_t, eq_ref, p_bar[t], specs)
        pos_exec_usdt = rounded["notionals"]
        max_gross_ratio = max(max_gross_ratio, float(rounded["gross_exposure_ratio"]))
        n_rejected_orders += int(rounded["num_rejected"])
        n_total_orders += n_sub
        if rounded["num_active"] > 0:
            n_active_bars += 1

        # Next-bar realized return on delayed P_bar execution proxy
        r_exec = (p_bar[t + 1] / p_bar[t]) - 1.0

        # Exact accounting conservation (USDT)
        trade_notional = np.abs(pos_exec_usdt - prev_pos_exec_usdt)
        bar_gross_cont = float(np.sum(pos_cont_usdt * r_exec))
        bar_gross_exec = float(np.sum(pos_exec_usdt * r_exec))
        bar_rounding_drag = bar_gross_cont - bar_gross_exec
        bar_fees = float(np.sum(trade_notional * VIP0_TAKER_FEE))
        bar_spread = float(np.sum(trade_notional * spread_half_frac))
        # RT-P1-06b: explicit vol-scaled slippage (base + K_VOL_SLIP * sigma_1h per side)
        bar_slippage = float(np.sum(trade_notional * slip_frac_t))
        bar_funding = float(np.sum(pos_exec_usdt * fund_pay[t + 1]))  # + = long pays

        bar_net = bar_gross_cont - (
            bar_rounding_drag + bar_fees + bar_spread + bar_slippage + bar_funding
        )
        gross_rets_1h.append(bar_gross_cont / eq_ref)
        net_rets_1h.append(bar_net / eq_ref)

        gross_pnl_total += bar_gross_cont
        rounding_drag_total += bar_rounding_drag
        fees_total += bar_fees
        spread_total += bar_spread
        slippage_total += bar_slippage
        funding_total += bar_funding
        turnover_notional_total += float(np.sum(trade_notional))

        equity_exec += bar_net
        a_prev = a_t
        prev_pos_exec_usdt = pos_exec_usdt

    n_bars = len(net_rets_1h)
    months_elapsed = n_bars / 720.0
    fixed_cost_usdt = monthly_fixed_usd * months_elapsed
    summary = summarize_net_pnl(
        equity_start=equity_start,
        gross_pnl_usdt=gross_pnl_total,
        fees_usdt=fees_total,
        spread_usdt=spread_total,
        slippage_usdt=slippage_total,
        rounding_drag_usdt=rounding_drag_total,
        funding_usdt=funding_total,
        fixed_cost_usdt=fixed_cost_usdt,
    )

    ann_factor = ANNUAL_BARS / max(n_bars, 1)
    gross_arr = np.asarray(gross_rets_1h, dtype=np.float64)
    net_arr = np.asarray(net_rets_1h, dtype=np.float64)
    # Include amortized fixed cost drag per hour in net return series for Sharpe consistency
    fixed_hourly_frac = (fixed_cost_usdt / max(n_bars, 1)) / equity_start
    net_arr_after_fixed = net_arr - fixed_hourly_frac

    sigma_ann = float(np.std(gross_arr, ddof=1) * math.sqrt(ANNUAL_BARS)) if n_bars > 1 else 0.0
    turnover_rt_yr = (turnover_notional_total / (2.0 * equity_start)) * ann_factor
    fixed_drag_yr = (fixed_cost_usdt / equity_start) * ann_factor
    turnover_drag_yr = ((fees_total + spread_total + slippage_total) / equity_start) * ann_factor
    rounding_drag_yr = (rounding_drag_total / equity_start) * ann_factor
    funding_drag_yr = (funding_total / equity_start) * ann_factor
    be_sr_log = (
        compute_be_sr_log(
            fixed_drag_yr=fixed_drag_yr,
            turnover_drag_yr=turnover_drag_yr,
            rounding_drag_yr=rounding_drag_yr,
            funding_drag_yr=funding_drag_yr,
            sigma_ann=max(sigma_ann, 1e-6),
        )
        if sigma_ann > 1e-6
        else float("inf")
    )
    ann_net_log_growth = summary["net_log_growth"] * ann_factor

    return {
        "equity_start_usdt": equity_start,
        "n_coins": n_sub,
        "monthly_fixed_usd": monthly_fixed_usd,
        "n_oos_bars": n_bars,
        "gross_sharpe": _annualized_sharpe(gross_arr),
        "net_sharpe": _annualized_sharpe(net_arr_after_fixed),
        "ann_vol": sigma_ann,
        "turnover_rt_per_yr": turnover_rt_yr,
        "be_sr_log": be_sr_log,
        "ann_net_log_growth": ann_net_log_growth,
        "max_gross_exposure_ratio": max_gross_ratio,
        "active_bar_frac": n_active_bars / max(n_bars, 1),
        "rejected_order_frac": n_rejected_orders / max(n_total_orders, 1),
        "breaker_trips": len(breaker.trip_events),
        "pnl_summary": summary,
        "gross_returns_1h": gross_arr,
        "net_returns_1h": net_arr_after_fixed,
    }


def _apply_fixed_cost_scenario(
    base_sim: dict[str, Any],
    monthly_fixed_usd: float,
) -> dict[str, Any]:
    """Apply fixed monthly infrastructure cost outside dynamic sizing to a base sim."""
    ps0 = base_sim["pnl_summary"]
    equity_start = float(ps0["equity_start_usdt"])
    n_bars = int(base_sim["n_oos_bars"])
    months_elapsed = n_bars / 720.0
    fixed_cost_usdt = float(monthly_fixed_usd) * months_elapsed

    summary = summarize_net_pnl(
        equity_start=equity_start,
        gross_pnl_usdt=ps0["gross_pnl_usdt"],
        fees_usdt=ps0["fees_usdt"],
        spread_usdt=ps0["spread_usdt"],
        slippage_usdt=ps0["slippage_usdt"],
        rounding_drag_usdt=ps0["rounding_drag_usdt"],
        funding_usdt=ps0["funding_usdt"],
        fixed_cost_usdt=fixed_cost_usdt,
    )
    ann_factor = ANNUAL_BARS / max(n_bars, 1)
    sigma_ann = float(base_sim["ann_vol"])
    fixed_drag_yr = (fixed_cost_usdt / equity_start) * ann_factor
    turnover_drag_yr = (
        (ps0["fees_usdt"] + ps0["spread_usdt"] + ps0["slippage_usdt"]) / equity_start
    ) * ann_factor
    rounding_drag_yr = (ps0["rounding_drag_usdt"] / equity_start) * ann_factor
    funding_drag_yr = (ps0["funding_usdt"] / equity_start) * ann_factor
    be_sr_log = (
        compute_be_sr_log(
            fixed_drag_yr=fixed_drag_yr,
            turnover_drag_yr=turnover_drag_yr,
            rounding_drag_yr=rounding_drag_yr,
            funding_drag_yr=funding_drag_yr,
            sigma_ann=max(sigma_ann, 1e-6),
        )
        if sigma_ann > 1e-6
        else float("inf")
    )
    fixed_hourly_frac = (fixed_cost_usdt / max(n_bars, 1)) / equity_start
    net_arr_after_fixed = base_sim["net_returns_1h"] - fixed_hourly_frac
    return {
        "equity_start_usdt": equity_start,
        "n_coins": int(base_sim["n_coins"]),
        "monthly_fixed_usd": float(monthly_fixed_usd),
        "n_oos_bars": n_bars,
        "gross_sharpe": float(base_sim["gross_sharpe"]),
        "net_sharpe": _annualized_sharpe(net_arr_after_fixed),
        "ann_vol": sigma_ann,
        "turnover_rt_per_yr": float(base_sim["turnover_rt_per_yr"]),
        "be_sr_log": be_sr_log,
        "ann_net_log_growth": float(summary["net_log_growth"] * ann_factor),
        "max_gross_exposure_ratio": float(base_sim["max_gross_exposure_ratio"]),
        "active_bar_frac": float(base_sim["active_bar_frac"]),
        "rejected_order_frac": float(base_sim["rejected_order_frac"]),
        "breaker_trips": int(base_sim["breaker_trips"]),
        "fixed_cost_mode": "post_hoc_outside_dynamic_sizing",
        "pnl_summary": summary,
    }


def _evaluate_forecast_and_accounts(
    market: dict[str, Any],
    X_override: np.ndarray | None = None,
    pre_scaled: bool = False,
    boot_seed: int = SEED_NULL,
) -> dict[str, Any]:
    """Run causal feature -> target -> baseline/linear model -> OOS metrics pipeline."""
    ohlcv, funding = _extract_panels(market)
    hours = np.asarray(market["timestamps"].hour, dtype=np.float64)
    X_calc, sigma_1h = compute_features(ohlcv, funding, btc_idx=0, open_times_hours=hours)
    X = X_calc if X_override is None else np.asarray(X_override, dtype=np.float64)

    targets = compute_pbar_targets(market["p_bar"], sigma_1h, horizons=HORIZONS)
    train_end = int(market["train_end"])
    t_bars, n_coins = market["close"].shape

    baseline = UnconditionalQuantileBaseline(horizons=HORIZONS, quantiles=QUANTILES)
    baseline.fit(targets, train_end=train_end)

    model = CausalLinearQuantileModel(
        horizons=HORIZONS,
        quantiles=QUANTILES,
        alpha=RIDGE_ALPHA,
        quantile_method="residual",
    )
    model.fit(X, targets, train_end=train_end, pre_scaled=pre_scaled)

    mean_by_h, q_by_h = model.predict_mean_and_quantiles(X, pre_scaled=pre_scaled)
    q_base_by_h = baseline.predict((t_bars, n_coins))

    # OOS evaluation window for primary h=4h (masking last h+1 bars cleanly)
    oos_sl = slice(train_end, t_bars - 5)
    y4 = targets[4][oos_sl]
    m4 = mean_by_h[4][oos_sl]
    q4_mod = q_by_h[4][oos_sl]
    q4_base = q_base_by_h[4][oos_sl]

    # Precompute paired circular block bootstrap indices over OOS bar axis
    oos_len = y4.shape[0]
    boot_idx = block_bootstrap_indices(oos_len, block_len=BLOCK_LEN, n_boot=N_BOOT, seed=boot_seed)

    # Stacked (T_oos, N, 2) for joint IC and hit rate bootstrap
    pair_ic = np.stack([m4, y4], axis=-1)
    ic_ci = block_bootstrap_ci(
        pair_ic,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=boot_seed,
        two_sided=True,
        alpha=ALPHA,
        stat_fn=lambda arr: _pooled_ic(arr[..., 0], arr[..., 1]),
        boot_indices=boot_idx,
    )
    hr_ci = block_bootstrap_ci(
        pair_ic,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=boot_seed,
        two_sided=False,
        alpha=ALPHA,
        stat_fn=lambda arr: _directional_hit_rate(arr[..., 0], arr[..., 1]),
        boot_indices=boot_idx,
    )

    pb_base_t = pinball_loss(y4, q4_base, quantiles=QUANTILES, reduction="per_bar")
    pb_mod_t = pinball_loss(y4, q4_mod, quantiles=QUANTILES, reduction="per_bar")
    skill_t = pb_base_t - pb_mod_t
    skill_ci = block_bootstrap_ci(
        skill_t,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=boot_seed,
        two_sided=False,
        alpha=ALPHA,
        boot_indices=boot_idx,
    )

    # Run bar-by-bar simulation ONCE per account size, then debit fixed scenarios post-hoc
    all_idx = list(range(n_coins))
    alt5_idx = list(market["alt5_indices"])
    base_sims = {
        "100_usdt_alt5": _simulate_account_oos(
            market, q_by_h, sigma_1h, 100.0, alt5_idx, monthly_fixed_usd=0.0
        ),
        "1000_usdt_n10": _simulate_account_oos(
            market, q_by_h, sigma_1h, 1_000.0, all_idx, monthly_fixed_usd=0.0
        ),
        "10000_usdt_n10": _simulate_account_oos(
            market, q_by_h, sigma_1h, 10_000.0, all_idx, monthly_fixed_usd=0.0
        ),
    }

    sim_10k_base = base_sims["10000_usdt_n10"]
    sim_10k_0 = _apply_fixed_cost_scenario(sim_10k_base, 0.0)
    sim_10k_5 = _apply_fixed_cost_scenario(sim_10k_base, 5.0)

    boot_idx_ret = block_bootstrap_indices(
        len(sim_10k_base["net_returns_1h"]), block_len=BLOCK_LEN, n_boot=N_BOOT, seed=boot_seed
    )
    gross_sr_ci = block_bootstrap_ci(
        sim_10k_base["gross_returns_1h"],
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=boot_seed,
        two_sided=False,
        alpha=ALPHA,
        stat_fn=_annualized_sharpe,
        boot_indices=boot_idx_ret,
    )
    net_sr_10k_ci = block_bootstrap_ci(
        sim_10k_base["net_returns_1h"],
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=boot_seed,
        two_sided=False,
        alpha=ALPHA,
        stat_fn=_annualized_sharpe,
        boot_indices=boot_idx_ret,
    )

    # Secondary account diagnostics matrix: $100 (alt5), $1,000 (N=10), $10,000 (N=10)
    account_matrix: dict[str, dict[str, Any]] = {}
    for acct_label, bsim in base_sims.items():
        account_matrix[acct_label] = {
            scen_label: _apply_fixed_cost_scenario(bsim, monthly_usd)
            for scen_label, monthly_usd in FIXED_MONTHLY_SCENARIOS
        }

    # Per-horizon point metrics summary
    per_horizon: dict[str, dict[str, float]] = {}
    for h in HORIZONS:
        sl_h = slice(train_end, t_bars - (h + 1))
        yh = targets[h][sl_h]
        mh = mean_by_h[h][sl_h]
        pb_b = float(pinball_loss(yh, q_base_by_h[h][sl_h], quantiles=QUANTILES))
        pb_m = float(pinball_loss(yh, q_by_h[h][sl_h], quantiles=QUANTILES))
        per_horizon[f"h{h}"] = {
            "mean_ic": _pooled_ic(mh, yh),
            "hit_rate": _directional_hit_rate(mh, yh),
            "pinball_base": pb_b,
            "pinball_model": pb_m,
            "pinball_skill": pb_b - pb_m,
            "selected_alpha": float(model.alpha_by_horizon_.get(h, -1.0)),
        }

    return {
        "h4_ic": ic_ci,
        "h4_hit_rate": hr_ci,
        "h4_pinball_skill": skill_ci,
        "h4_pinball_base": float(np.nanmean(pb_base_t)),
        "h4_pinball_model": float(np.nanmean(pb_mod_t)),
        "gross_sharpe_10k": gross_sr_ci,
        "net_sharpe_10k_0mo": net_sr_10k_ci,
        "net_log_growth_10k_0mo": float(sim_10k_0["ann_net_log_growth"]),
        "net_log_growth_10k_5mo": float(sim_10k_5["ann_net_log_growth"]),
        "selected_alpha_by_horizon": {f"h{h}": float(v) for h, v in model.alpha_by_horizon_.items()},
        "cv_mse_by_horizon": {f"h{h}": v for h, v in model.cv_mse_by_horizon_.items()},
        "per_horizon": per_horizon,
        "accounts": account_matrix,
        "meta": market["meta"],
        "scaler_fit_end": int(model.scaler_.get("fit_end", -1)),
    }


def run_test1_null() -> dict[str, Any]:
    """Execute Test 1 — No-Signal Proof (SEED_NULL = 20260101)."""
    market = generate_synthetic_market(SEED_NULL, mode="null")
    ev = _evaluate_forecast_and_accounts(market, boot_seed=SEED_NULL)

    hr = ev["h4_hit_rate"]["point"]
    ic = ev["h4_ic"]["point"]
    ic_lo, ic_hi = ev["h4_ic"]["ci_low"], ev["h4_ic"]["ci_high"]
    skill_lo = ev["h4_pinball_skill"]["lower_95"]
    net_sr = ev["net_sharpe_10k_0mo"]["point"]
    net_sr_lo = ev["net_sharpe_10k_0mo"]["lower_95"]

    checks = {
        "1a_hit_rate_in_band": {
            "pass": bool(0.485 <= hr <= 0.515),
            "threshold": "[0.485, 0.515]",
            "value": hr,
        },
        "1b_ic_null_and_ci_contains_0": {
            "pass": bool(abs(ic) < 0.015 and ic_lo <= 0.0 <= ic_hi),
            "threshold": "|mean_IC| < 0.015 AND two-sided 95% CI contains 0.0",
            "value": ic,
            "ci_95_two_sided": [ic_lo, ic_hi],
        },
        "1c_pinball_skill_lower_le_0": {
            "pass": bool(skill_lo <= 0.0),
            "threshold": "one-sided 95% lower bound <= 0.0",
            "value": ev["h4_pinball_skill"]["point"],
            "lower_95_one_sided": skill_lo,
        },
        "1d_net_sharpe_null": {
            "pass": bool(net_sr_lo <= 0.0 and net_sr <= 0.50),
            "threshold": "one-sided 95% lower bound <= 0.0 AND point net Sharpe <= 0.50",
            "value": net_sr,
            "lower_95_one_sided": net_sr_lo,
        },
    }
    return {
        "test_id": "Test 1 — No-Signal Proof",
        "seed": SEED_NULL,
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
        "metrics": ev,
    }


def run_test2_planted() -> dict[str, Any]:
    """Execute Test 2 — Planted Weak Signal Proof (SEED_PLANTED = 20260102)."""
    market = generate_synthetic_market(SEED_PLANTED, mode="planted_weak")
    ev = _evaluate_forecast_and_accounts(market, boot_seed=SEED_PLANTED)

    ic = ev["h4_ic"]["point"]
    ic_lo_1s = ev["h4_ic"]["lower_95"]
    hr = ev["h4_hit_rate"]["point"]
    hr_lo_1s = ev["h4_hit_rate"]["lower_95"]
    skill_lo_1s = ev["h4_pinball_skill"]["lower_95"]
    gsr = ev["gross_sharpe_10k"]["point"]
    gsr_lo_1s = ev["gross_sharpe_10k"]["lower_95"]
    nlg_0 = ev["net_log_growth_10k_0mo"]
    nlg_5 = ev["net_log_growth_10k_5mo"]

    checks = {
        "2a_mean_ic_positive": {
            "pass": bool(ic > 0.030 and ic_lo_1s > 0.0),
            "threshold": "mean_IC > 0.030 AND one-sided 95% lower bound > 0.0",
            "value": ic,
            "lower_95_one_sided": ic_lo_1s,
        },
        "2b_hit_rate_above_chance": {
            "pass": bool(hr > 0.515 and hr_lo_1s > 0.500),
            "threshold": "hit_rate > 0.515 AND one-sided 95% lower bound > 0.500",
            "value": hr,
            "lower_95_one_sided": hr_lo_1s,
        },
        "2c_pinball_skill_positive": {
            "pass": bool(skill_lo_1s > 0.0),
            "threshold": "one-sided 95% lower bound > 0.0",
            "value": ev["h4_pinball_skill"]["point"],
            "lower_95_one_sided": skill_lo_1s,
        },
        "2d_gross_sharpe_positive": {
            "pass": bool(gsr > 1.00 and gsr_lo_1s > 0.0),
            "threshold": "gross_sharpe > 1.00 AND one-sided 95% lower bound > 0.0",
            "value": gsr,
            "lower_95_one_sided": gsr_lo_1s,
        },
        "2e_net_log_growth_10k": {
            "pass": bool(nlg_0 > 0.0 and nlg_5 > 0.0),
            "threshold": "net_log_growth > 0.0 at $0/mo AND > 0.0 at $5/mo (10,000 USDT)",
            "value_0mo": nlg_0,
            "value_5mo": nlg_5,
        },
    }
    return {
        "test_id": "Test 2 — Planted Weak Signal Proof",
        "seed": SEED_PLANTED,
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
        "metrics": ev,
    }


def run_test3_leak_canary(test1_result: dict[str, Any]) -> dict[str, Any]:
    """Execute Test 3 — Deliberate-Leak Canary (SEED_LEAK = 20260103 on SEED_NULL)."""
    market = generate_synthetic_market(SEED_NULL, mode="null")
    ohlcv, funding = _extract_panels(market)
    hours = np.asarray(market["timestamps"].hour, dtype=np.float64)
    train_end = int(market["train_end"])

    def _clean_feat_fn(o: Any, f: Any) -> tuple[np.ndarray, np.ndarray]:
        return compute_features(o, f, btc_idx=0, open_times_hours=hours)

    X_clean, sigma_clean = _clean_feat_fn(ohlcv, funding)

    # (a) Feature-shift leak: 1-bar future return leaked into r_1h
    def _leaked_feat_fn(o: Any, f: Any) -> np.ndarray:
        x_base, sig_base = _clean_feat_fn(o, f)
        return inject_feature_shift_leak(
            x_base, o["close"], FEATURE_NAMES, target_col="r_1h", seed=SEED_LEAK, sigma_obs=sig_base
        )

    caught_a = False
    msg_a = ""
    try:
        audit_feature_causality(_leaked_feat_fn, ohlcv, funding, perturb_bar=train_end)
    except LeakageDetectedError as exc:
        caught_a = True
        msg_a = str(exc)

    # Empirical canary magnitude on leaked feature run (a)
    X_leaked_a = _leaked_feat_fn(ohlcv, funding)
    ev_leaked_a = _evaluate_forecast_and_accounts(
        market, X_override=X_leaked_a, boot_seed=SEED_LEAK
    )
    leaked_ic = ev_leaked_a["h4_ic"]["point"]
    leaked_hr = ev_leaked_a["h4_hit_rate"]["point"]

    # (b) Execution-fill leak: P_t (close) substituted for delayed P_bar_t
    leaked_mkt_b = inject_close_fill_leak(market, seed=SEED_LEAK)
    caught_b = False
    msg_b = ""
    try:
        audit_fill_proxy(
            fill_prices=leaked_mkt_b["p_bar"],
            close_prices=market["close"],
            p_bar_prices=market["p_bar"],
        )
    except LeakageDetectedError as exc:
        caught_b = True
        msg_b = str(exc)

    # (c) Full-sample std/mean scaler leak
    X_leaked_c, _scaler_stats_c = inject_scaler_leak(X_clean, seed=SEED_LEAK)
    caught_c = False
    msg_c = ""
    try:
        audit_scaler_causality(
            raw_values=X_clean[:, 0, 0],
            scaled_values=X_leaked_c[:, 0, 0],
            split_idx=train_end,
            scaler_fn=lambda arr: inject_scaler_leak(
                arr[:, None] if arr.ndim == 1 else arr, seed=SEED_LEAK
            )[0].reshape(arr.shape),
        )
    except LeakageDetectedError as exc:
        caught_c = True
        msg_c = str(exc)

    # Clean control checks (0 alerts + exact reproduction of Test 1 within 1e-12)
    clean_feat_ok = audit_feature_causality(_clean_feat_fn, ohlcv, funding, perturb_bar=train_end)
    clean_fill_ok = audit_fill_proxy(
        fill_prices=market["p_bar"], close_prices=market["close"], p_bar_prices=market["p_bar"]
    )
    clean_scaler_ok = audit_scaler_causality(
        raw_values=X_clean[:, 0, 0],
        scaled_values=X_clean[:, 0, 0],
        split_idx=train_end,
        scaler_fn=lambda arr: (
            (arr - np.nanmean(arr[:train_end]))
            / max(float(np.nanstd(arr[:train_end])), 1e-12)
        ),
    )

    ev_clean = _evaluate_forecast_and_accounts(market, boot_seed=SEED_NULL)
    t1_m = test1_result["metrics"]
    repro_diffs = {
        "h4_ic": abs(ev_clean["h4_ic"]["point"] - t1_m["h4_ic"]["point"]),
        "h4_hit_rate": abs(ev_clean["h4_hit_rate"]["point"] - t1_m["h4_hit_rate"]["point"]),
        "h4_pinball_skill": abs(
            ev_clean["h4_pinball_skill"]["point"] - t1_m["h4_pinball_skill"]["point"]
        ),
        "net_sharpe_10k_0mo": abs(
            ev_clean["net_sharpe_10k_0mo"]["point"] - t1_m["net_sharpe_10k_0mo"]["point"]
        ),
    }
    max_repro_diff = max(repro_diffs.values())

    checks = {
        "3a_all_3_leaks_detected": {
            "pass": bool(caught_a and caught_b and caught_c),
            "threshold": "LeakageDetectedError raised on 3/3 leaks (a, b, c)",
            "leak_a_feature_shift": {"caught": caught_a, "message": msg_a},
            "leak_b_close_fill": {"caught": caught_b, "message": msg_b},
            "leak_c_full_sample_scaler": {"caught": caught_c, "message": msg_c},
        },
        "3b_canary_magnitude": {
            "pass": bool(leaked_ic > 0.20 and leaked_hr > 0.60),
            "threshold": "leaked feature (a) OOS mean_IC > 0.20 AND hit_rate > 0.60",
            "leaked_mean_ic": leaked_ic,
            "leaked_hit_rate": leaked_hr,
        },
        "3c_clean_control_reproduces_test1": {
            "pass": bool(
                clean_feat_ok and clean_fill_ok and clean_scaler_ok and max_repro_diff <= 1e-12
            ),
            "threshold": "0 alerts on clean control AND reproduces Test 1 within 1e-12",
            "clean_audits": {
                "feature_causality": clean_feat_ok,
                "fill_proxy": clean_fill_ok,
                "scaler_causality": clean_scaler_ok,
            },
            "max_repro_diff": max_repro_diff,
            "repro_diffs": repro_diffs,
        },
    }
    return {
        "test_id": "Test 3 — Deliberate-Leak Canary",
        "seed": SEED_LEAK,
        "data_seed": SEED_NULL,
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }


def _check_decimal_order_compliance(
    orders: list[dict[str, Any]],
    prices: Sequence[float],
    specs: Sequence[dict[str, Any]],
) -> tuple[bool, str]:
    """Verify exact Decimal floor-to-step divisibility, min_notional, and min_qty."""
    for i, o in enumerate(orders):
        qty: Decimal = o["qty_exec"]
        if qty == 0:
            continue
        p = Decimal(str(prices[i]))
        sp = specs[i]
        eff_step = max(Decimal(str(sp["lot_step"])), Decimal(str(sp.get("mkt_lot_step", sp["lot_step"]))))
        eff_min_qty = max(
            Decimal(str(sp["lot_min_qty"])),
            Decimal(str(sp.get("mkt_lot_min_qty", sp["lot_min_qty"]))),
        )
        min_not = Decimal(str(sp["min_notional"]))
        abs_q = abs(qty)
        if abs_q % eff_step != 0:
            return False, f"qty={abs_q} not divisible by effective_step={eff_step} for coin {i}"
        if abs_q < eff_min_qty:
            return False, f"qty={abs_q} < effective_min_qty={eff_min_qty} for coin {i}"
        if abs_q * p < min_not:
            return False, f"notional={abs_q * p} < min_notional={min_not} for coin {i}"
    return True, ""


def run_test4_invariants() -> dict[str, Any]:
    """Execute Test 4 — Position-Rule & Risk-Breaker Invariants (SEED_POSRULE = 20260104)."""
    rng = np.random.default_rng(np.random.SeedSequence(SEED_POSRULE))
    mkt_ref = generate_synthetic_market(SEED_POSRULE, mode="null")
    specs_10 = mkt_ref["specs"]
    alt5_idx = list(mkt_ref["alt5_indices"])
    specs_5 = [specs_10[i] for i in alt5_idx]
    base_prices_10 = np.array([s["init_price"] for s in specs_10], dtype=np.float64)

    n = 10
    violations: dict[str, int] = {f"4.{k}": 0 for k in range(1, 9)}
    first_msg: dict[str, str] = {}

    def _fail(inv: str, msg: str) -> None:
        violations[inv] += 1
        if inv not in first_msg:
            first_msg[inv] = msg

    # Build 10,000 random states + deterministic stress cases
    stress_cases = [
        ("flash_crash_extreme_short", np.full(n, -100.0), np.full(n, 0.05), np.zeros(n), 0.001, 0.02),
        ("extreme_bull_signal", np.full(n, 100.0), np.full(n, 0.005), np.zeros(n), 0.0006, 0.002),
        ("zero_signal_from_flat", np.zeros(n), np.full(n, 0.007), np.zeros(n), 0.0006, 0.002),
        ("tiny_vol_near_zero", rng.uniform(-1, 1, n), np.full(n, 1e-6), rng.uniform(-1, 1, n), 0.0006, 0.002),
        ("reversal_from_full_long", np.full(n, -10.0), np.full(n, 0.01), np.ones(n), 0.0006, 0.002),
        ("reversal_from_full_short", np.full(n, 10.0), np.full(n, 0.01), -np.ones(n), 0.0006, 0.002),
    ]

    for state_idx in range(N_FUZZ_STATES + len(stress_cases)):
        if state_idx < N_FUZZ_STATES:
            # Mix crossed unsorted random quantiles to exercise 4.6 thoroughly
            q_raw = rng.normal(0.0, 1.5, size=(n, 3, 7))
            sig_1h = np.exp(rng.uniform(math.log(0.001), math.log(0.04), size=n))
            exp_fund = rng.normal(0.0, 0.0005, size=(n, 3))
            q_clean = enforce_non_crossing(q_raw)
            if not np.all(np.diff(q_clean, axis=-1) >= 0.0):
                _fail("4.6", f"state {state_idx}: quantile crossing after enforce_non_crossing")

            e_t, s_t = compute_expected_return_and_risk(q_clean, sig_1h, exp_fund, horizons=HORIZONS, w_h=POS_W_H)
            # Half the time start flat to densely cover 4.1 and 4.2
            if rng.random() < 0.5:
                a_prev = np.zeros(n, dtype=np.float64)
            else:
                a_prev = rng.uniform(-1.0, 1.0, size=n)
            c_t = rng.uniform(0.0001, 0.005, size=n)
            gamma = float(np.exp(rng.uniform(math.log(0.2), math.log(20.0))))
            H = float(np.exp(rng.uniform(math.log(1.0), math.log(120.0))))
            sigma_target = float(np.exp(rng.uniform(math.log(0.0005), math.log(0.01))))
            ret_win = rng.normal(0.0, sig_1h[None, :], size=(60, n))
            cov_t = shrinkage_cov(ret_win, shrink=float(rng.uniform(0.1, 0.9)))
            # Perturb prices within realistic bounds
            prices_10 = base_prices_10 * np.exp(rng.uniform(-0.3, 0.3, size=n))
        else:
            sname, e_t, s_t, a_prev, c_val, sig_val = stress_cases[state_idx - N_FUZZ_STATES]
            c_t = np.full(n, c_val, dtype=np.float64)
            gamma = 2.0
            H = 24.0
            sigma_target = SIGMA_TARGET_1H
            ret_win = np.diag(np.full(n, sig_val))
            cov_t = shrinkage_cov(np.vstack([ret_win, -ret_win]), shrink=0.5)
            prices_10 = base_prices_10.copy()
            # Also check 4.6 on extreme quantile spread
            q_ext = enforce_non_crossing(np.full((n, 3, 7), 0.0) + np.array([10, -5, 3, 0, -2, 8, -9]))
            if not np.all(np.diff(q_ext, axis=-1) >= 0.0):
                _fail("4.6", f"stress {sname}: quantile crossing")

        a_t, m_t, a_tilde_m = solve_portfolio_positions(
            e_t=e_t,
            s_t=s_t,
            a_prev=a_prev,
            c_t=c_t,
            cov_t=cov_t,
            sigma_target=sigma_target,
            gamma=gamma,
            H=H,
        )

        # Invariant 4.1: flat entry gate
        for i in range(n):
            if a_prev[i] == 0.0 and abs(e_t[i]) * H <= c_t[i] + 0.0:
                if abs(a_t[i]) > 1e-15:
                    _fail("4.1", f"state {state_idx} coin {i}: opened a_t={a_t[i]} despite |e|*H <= c")

        # Invariant 4.2: flat sign discipline
        for i in range(n):
            if a_prev[i] == 0.0 and a_t[i] != 0.0:
                if math.copysign(1.0, a_t[i]) != math.copysign(1.0, e_t[i]):
                    _fail("4.2", f"state {state_idx} coin {i}: sign(a_t)={a_t[i]} != sign(e_t)={e_t[i]}")

        # Invariant 4.3: monotonic band movement toward m_t-scaled target (pre-rounding)
        for i in range(n):
            if not (np.isfinite(s_t[i]) and s_t[i] > 0.0 and np.isfinite(e_t[i])):
                continue
            target_clipped = float(np.clip(a_tilde_m[i], -1.0, 1.0))
            lo = min(a_prev[i], target_clipped) - 1e-12
            hi = max(a_prev[i], target_clipped) + 1e-12
            if a_t[i] < lo or a_t[i] > hi:
                _fail(
                    "4.3",
                    f"state {state_idx} coin {i}: a_t={a_t[i]:.6g} outside "
                    f"[min, max](a_prev={a_prev[i]:.6g}, clip(target)={target_clipped:.6g})",
                )

        # Invariant 4.4: portfolio risk cap (whenever feasible)
        port_vol = math.sqrt(max(float(a_t @ cov_t @ a_t), 0.0)) / float(n)
        if m_t < 1e15 and port_vol > sigma_target + 1e-9:
            _fail("4.4", f"state {state_idx}: port_vol={port_vol:.6e} > sigma_target={sigma_target:.6e} (m={m_t})")

        # Invariant 4.5 (pre-rounding bounds)
        if np.any(np.abs(a_t) > 1.0 + 1e-12):
            _fail("4.5", f"state {state_idx}: |a_t| exceeded 1.0 (max={np.max(np.abs(a_t))})")

        # Invariants 4.5 (post-rounding no-leverage) & 4.7 (Decimal compliance) across $100, $1k, $10k
        # Test $100 on alt5 subset AND on full 10-coin universe; $1k and $10k on full 10-coin universe
        for eq, pos_v, pr_v, sp_v in (
            (100.0, a_t[alt5_idx], prices_10[alt5_idx], specs_5),
            (100.0, a_t, prices_10, specs_10),
            (1_000.0, a_t, prices_10, specs_10),
            (10_000.0, a_t, prices_10, specs_10),
        ):
            rnd = round_portfolio_no_leverage(pos_v, eq, pr_v, sp_v)
            if rnd["gross_exposure_ratio"] > 1.0 + 1e-12:
                _fail("4.5", f"state {state_idx} eq={eq}: gross_ratio={rnd['gross_exposure_ratio']:.12f} > 1.0")
            ok_dec, dmsg = _check_decimal_order_compliance(rnd["orders"], pr_v, sp_v)
            if not ok_dec:
                _fail("4.7", f"state {state_idx} eq={eq}: {dmsg}")

    # Invariant 4.8: External 25% daily-loss breaker (deterministic + extreme e_t = ±100)
    day0_ms = 1_700_000_000_000 - (1_700_000_000_000 % 86_400_000)
    breaker = DailyLossBreaker(limit_frac=0.25)
    # Normal start of day
    p0 = breaker.apply(day0_ms + 3_600_000, 1000.0, np.ones(n))
    if not np.all(p0 == 1.0):
        _fail("4.8", "Breaker unexpectedly halted at 0% drawdown")
    # -24.9% drawdown still allowed
    p_warn = breaker.apply(day0_ms + 2 * 3_600_000, 751.0, np.ones(n))
    if not np.all(p_warn == 1.0):
        _fail("4.8", "Breaker unexpectedly halted at -24.9% drawdown")
    # Exact -25.0% drawdown trips breaker immediately even under e_t = +100 and -100
    cov_id = shrinkage_cov(np.vstack([np.eye(n) * 0.01, -np.eye(n) * 0.01]), shrink=0.5)
    for hr_offset, eq_now, sig_val in (
        (3, 750.0, 100.0),
        (4, 740.0, -100.0),
        (10, 950.0, 100.0),  # intraday recovery MUST remain blocked same UTC day!
        (23, 1200.0, -100.0),
    ):
        a_ext, _, _ = solve_portfolio_positions(
            np.full(n, sig_val), np.full(n, 0.005), np.zeros(n), 0.0005, cov_id, 0.01, 1.0, 24.0
        )
        gated = breaker.apply(day0_ms + hr_offset * 3_600_000, eq_now, a_ext)
        if np.any(gated != 0.0):
            _fail("4.8", f"Breaker failed to force zero at hr={hr_offset}, eq={eq_now}, sig={sig_val}")
    # Next UTC day auto-resets when manual_reset_required=False
    p_next = breaker.apply(day0_ms + 24 * 3_600_000, 800.0, np.full(n, 0.5))
    if not np.all(p_next == 0.5):
        _fail("4.8", "Breaker failed to reset on next UTC day")

    total_states = N_FUZZ_STATES + len(stress_cases)
    checks = {
        inv: {
            "pass": count == 0,
            "violations": count,
            "total_states": total_states if inv != "4.8" else 1,
            "first_violation": first_msg.get(inv),
        }
        for inv, count in violations.items()
    }
    return {
        "test_id": "Test 4 — Position-Rule & Risk-Breaker Invariants",
        "seed": SEED_POSRULE,
        "n_random_states": N_FUZZ_STATES,
        "n_stress_cases": len(stress_cases),
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "NaN"
    return format(float(val), fmt)


def _render_markdown_report(results: dict[str, Any]) -> str:
    """Render concise quantitative Phase 1 synthetic proofs report."""
    lines: list[str] = []
    overall = "PASS" if results["overall_pass"] else "FAIL"
    lines.append("# Phase 1 Synthetic Pipeline Proofs Report")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{results['timestamp_utc']}` (`measured`)")
    lines.append(f"- **Overall Verdict:** **{overall}**")
    lines.append(f"- **Preregistration:** [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md) (locked seeds & thresholds)")
    lines.append(f"- **Data Scope:** 100% deterministic synthetic data (`ZERO` real market data, `ZERO` sealed-slice access)")
    lines.append(f"- **Inference:** Circular block bootstrap (`L = {BLOCK_LEN}h`, `B = {N_BOOT}`, `alpha = {ALPHA}`)")
    lines.append("")

    # Summary Table
    lines.append("## 1. Summary Matrix")
    lines.append("")
    lines.append("| Test | Seed | Result | Key Metrics (`measured`) |")
    lines.append("| --- | ---: | :---: | --- |")
    t1, t2, t3, t4 = results["test1"], results["test2"], results["test3"], results["test4"]
    lines.append(
        f"| Test 1 — No-Signal | `{t1['seed']}` | **{'PASS' if t1['pass'] else 'FAIL'}** | "
        f"IC `{_fmt_num(t1['metrics']['h4_ic']['point'], '+.4f')}`, "
        f"hit `{_fmt_num(t1['metrics']['h4_hit_rate']['point'])}`, "
        f"skill L95 `{_fmt_num(t1['metrics']['h4_pinball_skill']['lower_95'], '+.6f')}`, "
        f"net SR `{_fmt_num(t1['metrics']['net_sharpe_10k_0mo']['point'], '+.2f')}` |"
    )
    lines.append(
        f"| Test 2 — Planted Weak | `{t2['seed']}` | **{'PASS' if t2['pass'] else 'FAIL'}** | "
        f"IC `{_fmt_num(t2['metrics']['h4_ic']['point'], '+.4f')}`, "
        f"hit `{_fmt_num(t2['metrics']['h4_hit_rate']['point'])}`, "
        f"gross SR `{_fmt_num(t2['metrics']['gross_sharpe_10k']['point'], '+.2f')}`, "
        f"net log-g `$0/$5` `{_fmt_num(t2['metrics']['net_log_growth_10k_0mo'], '+.3f')}` / `{_fmt_num(t2['metrics']['net_log_growth_10k_5mo'], '+.3f')}` |"
    )
    lines.append(
        f"| Test 3 — Leak Canary | `{t3['seed']}` | **{'PASS' if t3['pass'] else 'FAIL'}** | "
        f"3/3 caught, leaked IC `{_fmt_num(t3['checks']['3b_canary_magnitude']['leaked_mean_ic'], '+.4f')}`, "
        f"hit `{_fmt_num(t3['checks']['3b_canary_magnitude']['leaked_hit_rate'])}`, "
        f"repro diff `{_fmt_num(t3['checks']['3c_clean_control_reproduces_test1']['max_repro_diff'], '.2e')}` |"
    )
    lines.append(
        f"| Test 4 — Invariants | `{t4['seed']}` | **{'PASS' if t4['pass'] else 'FAIL'}** | "
        f"`{t4['n_random_states']}` random + `{t4['n_stress_cases']}` stress states, "
        f"total violations `{sum(c['violations'] for c in t4['checks'].values())}` |"
    )
    lines.append("")

    # Detailed Check Tables
    for title, t_obj in (("Test 1 — No-Signal (`1a–1d`)", t1), ("Test 2 — Planted Weak (`2a–2e`)", t2)):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Check | Status | Threshold | Measured Value / CI |")
        lines.append("| --- | :---: | --- | --- |")
        for cid, c in t_obj["checks"].items():
            detail = []
            for k in ("value", "value_0mo", "value_5mo", "ci_95_two_sided", "lower_95_one_sided"):
                if k in c:
                    if isinstance(c[k], list):
                        detail.append(f"{k}=[{_fmt_num(c[k][0], '+.5f')}, {_fmt_num(c[k][1], '+.5f')}]")
                    else:
                        detail.append(f"{k}={_fmt_num(c[k], '+.5f')}")
            lines.append(f"| `{cid}` | **{'PASS' if c['pass'] else 'FAIL'}** | {c['threshold']} | {', '.join(detail)} |")
        lines.append("")

        # Secondary Account Reporting Table
        alphas_str = ", ".join(f"{k}={v:.0f}" for k, v in t_obj["metrics"]["selected_alpha_by_horizon"].items())
        lines.append(f"Selected train-only purged CV Ridge `alpha`: `{alphas_str}`")
        lines.append("")
        lines.append(f"### Account & Infrastructure Diagnostics ({title.split('—')[0].strip()}, `measured`)")
        lines.append("")
        lines.append("| Account | Infra | Net PnL (USDT) | Net Ret (%) | Funding Drag (USDT) | Gross SR | Net SR | TO RT/yr | BE_SR_log | Rounding Drag (USDT) | Max Gross Lev | Conserv Err |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for acct_label, scen_dict in t_obj["metrics"]["accounts"].items():
            for scen_label, res in scen_dict.items():
                ps = res["pnl_summary"]
                lines.append(
                    f"| `{acct_label}` | `{scen_label}` | "
                    f"{_fmt_num(ps['net_pnl_usdt'], '+.2f')} | "
                    f"{_fmt_num(ps['net_return_pct'], '+.2f')}% | "
                    f"{_fmt_num(ps['funding_usdt'], '+.2f')} | "
                    f"{_fmt_num(res['gross_sharpe'], '+.2f')} | "
                    f"{_fmt_num(res['net_sharpe'], '+.2f')} | "
                    f"{_fmt_num(res['turnover_rt_per_yr'], '.1f')} | "
                    f"{_fmt_num(res['be_sr_log'], '.2f')} | "
                    f"{_fmt_num(ps['rounding_drag_usdt'], '+.2f')} | "
                    f"{_fmt_num(res['max_gross_exposure_ratio'], '.4f')} | "
                    f"{_fmt_num(ps['conservation_error_usdt'], '.1e')} |"
                )
        lines.append("")

    # Test 3
    lines.append("## Test 3 — Deliberate-Leak Canary (`3a–3c`)")
    lines.append("")
    lines.append("| Check | Status | Details (`measured`) |")
    lines.append("| --- | :---: | --- |")
    c3a = t3["checks"]["3a_all_3_leaks_detected"]
    lines.append(
        f"| `3a_all_3_leaks_detected` | **{'PASS' if c3a['pass'] else 'FAIL'}** | "
        f"shift=`{c3a['leak_a_feature_shift']['caught']}`, "
        f"close_fill=`{c3a['leak_b_close_fill']['caught']}`, "
        f"scaler=`{c3a['leak_c_full_sample_scaler']['caught']}` |"
    )
    c3b = t3["checks"]["3b_canary_magnitude"]
    lines.append(
        f"| `3b_canary_magnitude` | **{'PASS' if c3b['pass'] else 'FAIL'}** | "
        f"leaked mean_IC=`{_fmt_num(c3b['leaked_mean_ic'], '+.4f')}`, hit_rate=`{_fmt_num(c3b['leaked_hit_rate'])}` |"
    )
    c3c = t3["checks"]["3c_clean_control_reproduces_test1"]
    lines.append(
        f"| `3c_clean_control_reproduces_test1` | **{'PASS' if c3c['pass'] else 'FAIL'}** | "
        f"max_repro_diff=`{_fmt_num(c3c['max_repro_diff'], '.2e')}` (tol `1.00e-12`) |"
    )
    lines.append("")

    # Test 4
    lines.append("## Test 4 — Position-Rule & Risk-Breaker Invariants (`4.1–4.8`)")
    lines.append("")
    lines.append("| Invariant | Status | Violations | States | First Violation |")
    lines.append("| --- | :---: | ---: | ---: | --- |")
    for inv, c in t4["checks"].items():
        lines.append(
            f"| `{inv}` | **{'PASS' if c['pass'] else 'FAIL'}** | {c['violations']} | {c['total_states']} | {c['first_violation'] or '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 synthetic pipeline proofs (Tests 1-4).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "research" / "phase1",
        help="Directory to write phase1_results.json and phase1_report.md",
    )
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = run_test1_null()
    t2 = run_test2_planted()
    t3 = run_test3_leak_canary(t1)
    t4 = run_test4_invariants()

    overall_pass = bool(t1["pass"] and t2["pass"] and t3["pass"] and t4["pass"])
    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_pass": overall_pass,
        "config": {
            "block_len": BLOCK_LEN,
            "n_boot": N_BOOT,
            "alpha": ALPHA,
            "ridge_alpha": RIDGE_ALPHA,
            "sigma_target_ann": SIGMA_TARGET_ANN,
            "pos_gamma": POS_GAMMA,
            "pos_H": POS_H,
            "pos_w_h": list(POS_W_H),
            "n_fuzz_states": N_FUZZ_STATES,
        },
        "test1": t1,
        "test2": t2,
        "test3": t3,
        "test4": t4,
    }

    json_path = out_dir / "phase1_results.json"
    md_path = out_dir / "phase1_report.md"
    json_path.write_text(json.dumps(_json_safe(results), indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_report(results), encoding="utf-8")

    print(f"Phase 1 Synthetic Proofs: {'PASS' if overall_pass else 'FAIL'}")
    print(f"  Test 1 (Null):     {'PASS' if t1['pass'] else 'FAIL'}")
    print(f"  Test 2 (Planted):  {'PASS' if t2['pass'] else 'FAIL'}")
    print(f"  Test 3 (Leak):     {'PASS' if t3['pass'] else 'FAIL'}")
    print(f"  Test 4 (PosRule):  {'PASS' if t4['pass'] else 'FAIL'}")
    print(f"  Wrote: {json_path}")
    print(f"  Wrote: {md_path}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
