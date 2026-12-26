"""Phase 4B — Leveraged E6, Asymmetric R:R Stops, Trailing-Stop Ablation & Binance MMR Liquidation.

Strictly implements locked ``research/phase4b/phase4b_preregistration.md``
(SHA-256 verified against ``research/phase4b/phase4b_preregistration.sha256`` at runtime).

Locked 7 variants (zero threshold tuning, zero OI features, strictly causal):
  - L1_e6_lev2x_s24:   E6, VolNorm(sigma_target=0.24, G_max=2.0), daily 00:00Z, buffer delta(0.24).
  - L2_e6_lev3x_s36:   E6, VolNorm(sigma_target=0.36, G_max=3.0), daily 00:00Z, buffer delta(0.36).
  - L3_e6_lev5x_s60:   E6, VolNorm(sigma_target=0.60, G_max=5.0), daily 00:00Z, buffer delta(0.60).
  - R1_tsmom_2R_1R:    |s|>=0.50, 1.5% eq/1R, 1R=2*ATR_24, G_max=3.0, fixed SL=1R, TP=2R.
  - R2_tsmom_3R_1R:    Identical to R1, fixed SL=1R, TP=3R.
  - R3_tsmom_trail_1R: Identical to R1, SL_0=1R, TP=inf, Chandelier trail 2.5*ATR_24.
  - R4_e6_lev2x_trail: L1 base + Chandelier trail 2.5*ATR_24 (ablation isolating trail value at 2x).

Execution mechanics (pessimistic, zero favorable look-ahead):
  - Same-bar SL+TP tie-break: SL ALWAYS wins (TP ignored).
  - Gap-through SL/trail fill: min(open_u, stop_u) long / max(open_u, stop_u) short.
  - Conservative TP cap: exact tp_u (zero favorable gap improvement).
  - Asymmetric exit friction: SL/trail/liquidation/breaker exits pay 2x base slip + 2x k_vol*sigma_1h;
    entry/rebalance/TP exits pay 1x base slip + 1x k_vol*sigma_1h (scaled by m in {1.0, 2.0}).
  - Cross-margin Tier 1 MMR liquidation: BTCUSDT/ETHUSDT=0.50%, alts=1.00% (Maint Amt=0),
    dual check (intra-bar adverse extreme AND close mark), 0.50% clearance fee, ruin=True, halt slice.
  - External 25.0% UTC daily-loss breaker (runs outside all 7 variants).

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    K_VOL_SLIP,
    MC_HORIZON_H,
    N_BOOT,
    N_MC_PATHS,
    PANEL_DIR,
    TRIALS_HEADER,
    TRIALS_PARQUET,
    PanelData,
    _circular_block_boot_sharpe,
    _compute_cost_arrays_1x,
    _compute_dsr,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
)
from research.phase2.run_phase2_postfix_check import load_alt5_nosurv_matrix, make_nosurv_panel
from research.phase2.run_phase2_round2 import (
    KAPPA_B_R2,
    R2Features,
    _get_sigma_r2_ann,
    build_r2_features,
)
from research.phase4.run_phase4_portfolio import (
    _psr_k1,
    mc_dd_diagnostics,
    paired_block_boot_p4,
    simulate_portfolio as simulate_p4_portfolio,
)
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import VIP0_TAKER_FEE, summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker, _to_decimal, round_order_decimal
from research.pipeline.splits import assert_unsealed

# ---------------------------------------------------------------------------
# Phase 4B Immutable Constants & Locked Paths
# ---------------------------------------------------------------------------

PHASE4B_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE4B_DIR / "phase4b_preregistration.md"
PREREG_SHA_PATH = PHASE4B_DIR / "phase4b_preregistration.sha256"
PHASE4_RESULTS_JSON = ROOT / "research" / "phase4" / "phase4_results.json"

SEED_P4B_BOOT: int = 20260451
SEED_P4B_MC_DD: int = 20260452
DAILY_BREAKER_FRAC: float = 0.25
LIQ_CLEARANCE_FEE: float = 0.005  # 50 bps (assumed conservative bound)
MMR_BTC_ETH: float = 0.005        # 0.50% Tier 1 BTCUSDT/ETHUSDT
MMR_ALT: float = 0.010            # 1.00% Tier 1 all alts
R_RISK_FRAC: float = 0.015        # 1.5% equity per 1R
R_SIGNAL_THRESH: float = 0.50     # |s_{i,t}| >= 0.50
R_INIT_ATR_MULT: float = 2.0      # 1R = 2.0 * ATR_24
TRAIL_ATR_MULT: float = 2.5       # Chandelier trail = 2.5 * ATR_24
ATR_WINDOW: int = 24
ATR_MIN_VALID: int = 18

EXPECTED_TRIALS_BEFORE: int = 2997
EXPECTED_ROWS_APPEND: int = 378
K_NOMINAL_ENTERING: int = 216
K_NOMINAL_NEW: int = 42
K_NOMINAL_EXITING: int = 258
K_NOMINAL_AUDIT_GRID: int = 265   # +7 Phase 4 Pre-training grid points

BAR_A_SEL_MONTHLY_PCT: float = 10.0
BAR_A_PRE_MONTHLY_PCT: float = 3.0
BAR_B_MAX_P_DD30: float = 0.05

VARIANTS: tuple[str, ...] = (
    "L1_e6_lev2x_s24",
    "L2_e6_lev3x_s36",
    "L3_e6_lev5x_s60",
    "R1_tsmom_2R_1R",
    "R2_tsmom_3R_1R",
    "R3_tsmom_trail_1R",
    "R4_e6_lev2x_trail",
)

VARIANT_CFG: dict[str, dict[str, Any]] = {
    "L1_e6_lev2x_s24":   {"family": "lev_e6", "sigma_target": 0.24, "g_max": 2.0, "tp_r": None, "trail": False, "stop_init_mult": None},
    "L2_e6_lev3x_s36":   {"family": "lev_e6", "sigma_target": 0.36, "g_max": 3.0, "tp_r": None, "trail": False, "stop_init_mult": None},
    "L3_e6_lev5x_s60":   {"family": "lev_e6", "sigma_target": 0.60, "g_max": 5.0, "tp_r": None, "trail": False, "stop_init_mult": None},
    "R1_tsmom_2R_1R":    {"family": "rr_disc", "sigma_target": None, "g_max": 3.0, "tp_r": 2.0, "trail": False, "stop_init_mult": R_INIT_ATR_MULT},
    "R2_tsmom_3R_1R":    {"family": "rr_disc", "sigma_target": None, "g_max": 3.0, "tp_r": 3.0, "trail": False, "stop_init_mult": R_INIT_ATR_MULT},
    "R3_tsmom_trail_1R": {"family": "rr_disc", "sigma_target": None, "g_max": 3.0, "tp_r": None, "trail": True, "stop_init_mult": R_INIT_ATR_MULT},
    "R4_e6_lev2x_trail": {"family": "lev_e6", "sigma_target": 0.24, "g_max": 2.0, "tp_r": None, "trail": True, "stop_init_mult": TRAIL_ATR_MULT},
}

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)

COST_REGIMES: tuple[str, ...] = ("taker_1x", "taker_2x")

# ---------------------------------------------------------------------------
# Integrity & Pure Execution Helpers (reused by unit tests & simulator)
# ---------------------------------------------------------------------------

def verify_prereg_lock() -> str:
    """Verify phase4b_preregistration.md SHA-256 matches external .sha256 file."""
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 4B prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def _cost_mult(cost_regime: str) -> float:
    if cost_regime == "taker_1x":
        return 1.0
    if cost_regime == "taker_2x":
        return 2.0
    if cost_regime == "taker_3x":
        return 3.0
    raise ValueError(f"Unsupported cost_regime: {cost_regime!r}")


def compute_exit_cost_components(
    half_spread_bps: float,
    base_slip_bps: float,
    sigma_1h: float,
    cost_mult: float,
    stressed_stop: bool,
) -> tuple[float, float, float, float]:
    """Compute one-way taker cost (total, fee, spread, slip).

    - Normal / entry / rebalance / TP (stressed_stop=False):
        m * (0.0005 + half_spread + 1.0 * base_slip + 1.0 * K_VOL_SLIP * sigma_1h)
    - Stressed stop / trail / breaker / liquidation (stressed_stop=True):
        m * (0.0005 + half_spread + 2.0 * base_slip + 2.0 * K_VOL_SLIP * sigma_1h)
    """
    v = float(sigma_1h) if (math.isfinite(sigma_1h) and sigma_1h >= 0.0) else 0.0
    slip_mult = 2.0 if stressed_stop else 1.0
    fee = cost_mult * VIP0_TAKER_FEE
    spr = cost_mult * half_spread_bps * 1e-4
    slp = cost_mult * slip_mult * (base_slip_bps * 1e-4 + K_VOL_SLIP * v)
    return (fee + spr + slp, fee, spr, slp)


def evaluate_intrabar_stop_tp(
    direction: int,
    open_u: float,
    high_u: float,
    low_u: float,
    stop_u: float | None,
    tp_u: float | None,
) -> tuple[str | None, float | None]:
    """Pessimistic causal intra-bar SL/TP check (SL-first tie-break, gap-through SL, capped TP).

    Args:
        direction: +1 for long, -1 for short.
        open_u, high_u, low_u: Bar u OHLC.
        stop_u: Causal stop threshold fixed strictly before bar u opens (or None).
        tp_u: Causal TP threshold fixed strictly before bar u opens (or None).

    Returns:
        (event, fill_price) where event in {None, "SL", "TP"}.
    """
    if direction > 0:
        if stop_u is not None and (open_u <= stop_u or low_u <= stop_u):
            return "SL", float(min(open_u, stop_u))
        if tp_u is not None and (open_u >= tp_u or high_u >= tp_u):
            return "TP", float(tp_u)
    elif direction < 0:
        if stop_u is not None and (open_u >= stop_u or high_u >= stop_u):
            return "SL", float(max(open_u, stop_u))
        if tp_u is not None and (open_u <= tp_u or low_u <= tp_u):
            return "TP", float(tp_u)
    return None, None


def compute_symbol_mmr_array(symbols: list[str]) -> np.ndarray:
    """Binance Tier 1 conservative MMR array (Maint Amt = 0): BTC/ETH 0.50%, alts 1.00%."""
    mmr = np.full(len(symbols), MMR_ALT, dtype=np.float64)
    for i, sym in enumerate(symbols):
        if sym in ("BTCUSDT", "ETHUSDT"):
            mmr[i] = MMR_BTC_ETH
    return mmr


def check_cross_margin_liquidation(
    qtys: np.ndarray,
    ref_px: np.ndarray,
    mark_px: np.ndarray,
    equity_ref: float,
    mmr_arr: np.ndarray,
) -> tuple[bool, float, float, float]:
    """Check cross-margin Tier 1 maintenance margin: Equity_mark <= sum(|Q_i|*P_mark_i*MMR_i).

    Returns:
        (liquidated, eq_mark, mm_req, margin_ratio_mm_over_eq)
    """
    held = np.flatnonzero(qtys != 0.0)
    if len(held) == 0:
        return False, equity_ref, 0.0, 0.0
    q_h = qtys[held]
    p0 = ref_px[held]
    pm = mark_px[held]
    ok = np.isfinite(p0) & (p0 > 0.0) & np.isfinite(pm) & (pm > 0.0)
    if not np.any(ok):
        return False, equity_ref, 0.0, 0.0
    q_ok = q_h[ok]
    p0_ok = p0[ok]
    pm_ok = pm[ok]
    mmr_ok = mmr_arr[held[ok]]
    unrealized = float(np.sum(q_ok * (pm_ok - p0_ok)))
    eq_mark = equity_ref + unrealized
    mm_req = float(np.sum(np.abs(q_ok) * pm_ok * mmr_ok))
    ratio = (mm_req / eq_mark) if eq_mark > 0.0 else float("inf")
    return bool(eq_mark <= mm_req), float(eq_mark), float(mm_req), float(ratio)


def vol_norm_gmax(
    w_raw: np.ndarray,
    cov_mat: np.ndarray,
    sigma_target: float,
    g_max: float,
) -> np.ndarray:
    """Parameterized VolNorm operator allowing gross exposure up to g_max."""
    gross_raw = float(np.sum(np.abs(w_raw)))
    if gross_raw <= 1e-12:
        return np.zeros_like(w_raw, dtype=np.float64)
    port_var = float(w_raw @ cov_mat @ w_raw)
    port_vol = math.sqrt(max(port_var, 0.0))
    s_vol = min(sigma_target / max(port_vol, 1e-8), g_max / max(gross_raw, 1e-8))
    return s_vol * w_raw


def round_portfolio_gmax(
    target_notionals_usdt: np.ndarray,
    equity_usdt: float,
    g_max: float,
    prices: list[float],
    specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact Decimal ROUND_FLOOR quantization enforcing total gross <= g_max * equity."""
    n = len(target_notionals_usdt)
    if n == 0:
        return {"orders": [], "qtys": [], "gross_notional_usdt": 0.0, "gross_ratio": 0.0, "num_rejected": 0}
    d_eq = _to_decimal(equity_usdt)
    d_cap = _to_decimal(g_max) * d_eq

    orders: list[dict[str, Any]] = []
    d_prices: list[Decimal] = []
    for i in range(n):
        p = _to_decimal(prices[i])
        d_prices.append(p)
        sp = specs[i]
        o = round_order_decimal(
            target_notional_usdt=_to_decimal(float(target_notionals_usdt[i])),
            price=p,
            min_notional=sp["min_notional"],
            lot_step=sp["lot_step"],
            mkt_lot_step=sp.get("mkt_lot_step", sp["lot_step"]),
            lot_min_qty=sp["lot_min_qty"],
            mkt_lot_min_qty=sp.get("mkt_lot_min_qty", sp["lot_min_qty"]),
        )
        orders.append(o)

    def _gross_dec() -> Decimal:
        return sum((abs(o["qty_exec"]) * p for o, p in zip(orders, d_prices)), Decimal("0"))

    gross = _gross_dec()
    while gross > d_cap:
        active = [i for i, o in enumerate(orders) if o["qty_exec"] != 0]
        if not active:
            break
        idx = max(active, key=lambda i: abs(orders[i]["qty_exec"]) * d_prices[i])
        o = orders[idx]
        step = o["effective_step"]
        min_qty = o["effective_min_qty"]
        min_not = _to_decimal(specs[idx]["min_notional"])
        sign = -1 if o["qty_exec"] < 0 else 1
        new_abs = abs(o["qty_exec"]) - step
        if new_abs <= 0 or new_abs < min_qty or new_abs * d_prices[idx] < min_not:
            o["qty_exec"] = Decimal("0")
            o["notional_exec"] = 0.0
            o["rejected"] = True
            o["floor_error_pct"] = 100.0
        else:
            o["qty_exec"] = -new_abs if sign < 0 else new_abs
            o["notional_exec"] = float(o["qty_exec"] * d_prices[idx])
        gross = _gross_dec()

    gross_f = float(gross)
    return {
        "orders": orders,
        "qtys": [o["qty_exec"] for o in orders],
        "gross_notional_usdt": gross_f,
        "gross_ratio": gross_f / float(equity_usdt) if equity_usdt > 0.0 else 0.0,
        "num_rejected": sum(1 for o in orders if o["rejected"]),
    }


def _buffer_delta(
    panel: PanelData,
    t: int,
    e_idxs: np.ndarray,
    w_tgt: np.ndarray,
    sigma_target: float,
    kappa_b: float = KAPPA_B_R2,
) -> np.ndarray:
    """Scale-invariant no-trade buffer (1204.6488)."""
    g_t = float(np.sum(np.abs(w_tgt)))
    n_act = max(len(e_idxs), 1)
    c_rt = 2.0 * _compute_cost_arrays_1x(panel, t, e_idxs)
    frac = np.clip(kappa_b * np.power(c_rt, 1.0 / 3.0) * (sigma_target ** (2.0 / 3.0)), 0.10, 0.40)
    return (max(g_t, 0.05) / float(n_act)) * frac


# ---------------------------------------------------------------------------
# Causal Stateless ATR_24 (SMA-24 of True Range, same contract_epoch)
# ---------------------------------------------------------------------------

def build_atr24(panel: PanelData) -> np.ndarray:
    """Compute strictly causal stateless SMA-24 of True Range per (T, N).

    A bar u has valid TR iff:
      - u and u-1 are present, non-frozen, in same contract_epoch >= 0
      - H[u], L[u], C[u-1] are finite and H[u] >= L[u]
    At bar t, ATR_24[t, i] is mean(TR[u]) over valid u in [t-23..t] with
    contract_epoch[u] == contract_epoch[t], requiring >= 18 valid bars and ATR > 0.
    """
    t_len, n_sym = panel.close.shape
    tr = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    same_ep = (
        panel.present[1:]
        & panel.present[:-1]
        & (~panel.is_frozen[1:])
        & (~panel.is_frozen[:-1])
        & (panel.contract_epoch[1:] >= 0)
        & (panel.contract_epoch[1:] == panel.contract_epoch[:-1])
    )
    h1 = panel.high[1:]
    l1 = panel.low[1:]
    c0 = panel.close[:-1]
    ok = same_ep & np.isfinite(h1) & np.isfinite(l1) & np.isfinite(c0) & (h1 >= l1) & (c0 > 0.0)
    tr_val = np.maximum(h1 - l1, np.maximum(np.abs(h1 - c0), np.abs(l1 - c0)))
    tr[1:] = np.where(ok, tr_val, np.nan)

    # Track consecutive bars in current contract_epoch to enforce same-epoch window cleanly
    atr = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    ep = panel.contract_epoch
    # Detect epoch change rows
    ep_chg = np.zeros((t_len, n_sym), dtype=bool)
    ep_chg[1:] = ep[1:] != ep[:-1]
    # Use rolling mean with min_periods=18, then mask out any bar where an epoch change occurred
    # inside the trailing 24 bars (instead, compute exact same-epoch sum/count on epoch transitions).
    tr_df = pd.DataFrame(tr)
    r_cnt = tr_df.rolling(ATR_WINDOW, min_periods=1).count().to_numpy(dtype=np.float64)
    r_mean = tr_df.rolling(ATR_WINDOW, min_periods=ATR_MIN_VALID).mean().to_numpy(dtype=np.float64)

    # Flag bars with zero epoch change inside trailing ATR_WINDOW-1 steps (fast path)
    chg_df = pd.DataFrame(ep_chg.astype(np.int32))
    has_chg = chg_df.rolling(ATR_WINDOW, min_periods=1).sum().to_numpy(dtype=np.float64) > 0.0
    fast_ok = (~has_chg) & (r_cnt >= float(ATR_MIN_VALID)) & np.isfinite(r_mean) & (r_mean > 0.0) & (ep >= 0)
    atr[fast_ok] = r_mean[fast_ok]

    # Exact fallback on bars where an epoch boundary falls inside [t-23..t]
    slow_rows, slow_cols = np.nonzero(has_chg & (ep >= 0))
    for t_i, j_i in zip(slow_rows, slow_cols):
        lo = max(0, int(t_i) - ATR_WINDOW + 1)
        ep_cur = ep[t_i, j_i]
        m = (ep[lo : t_i + 1, j_i] == ep_cur) & np.isfinite(tr[lo : t_i + 1, j_i])
        cnt = int(np.sum(m))
        if cnt >= ATR_MIN_VALID:
            val = float(np.mean(tr[lo : t_i + 1, j_i][m]))
            if val > 0.0 and math.isfinite(val):
                atr[t_i, j_i] = val
    return atr


# ---------------------------------------------------------------------------
# 5 Mandatory Synthetic Unit Tests (MUST PASS before real data runs!)
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict[str, Any]:
    """Run and assert ALL 5 preregistered synthetic unit tests."""
    results: dict[str, Any] = {}

    # Test 1: Same-bar SL + TP tie-break picks SL (long & short)
    ev_l, px_l = evaluate_intrabar_stop_tp(direction=+1, open_u=100.0, high_u=115.0, low_u=90.0, stop_u=95.0, tp_u=110.0)
    assert ev_l == "SL" and px_l == 95.0, f"Long SL-first failed: {(ev_l, px_l)}"
    ev_s, px_s = evaluate_intrabar_stop_tp(direction=-1, open_u=100.0, high_u=110.0, low_u=85.0, stop_u=105.0, tp_u=90.0)
    assert ev_s == "SL" and px_s == 105.0, f"Short SL-first failed: {(ev_s, px_s)}"
    results["test1_sl_first_tiebreak"] = {"status": "PASS", "long": [ev_l, px_l], "short": [ev_s, px_s]}

    # Test 2: Gap-through SL fill (min(open, SL) / max(open, SL)) + conservative TP cap (no gap gain)
    ev_gl, px_gl = evaluate_intrabar_stop_tp(direction=+1, open_u=88.0, high_u=100.0, low_u=87.0, stop_u=95.0, tp_u=110.0)
    assert ev_gl == "SL" and px_gl == 88.0, f"Long gap SL failed: {(ev_gl, px_gl)}"
    ev_gs, px_gs = evaluate_intrabar_stop_tp(direction=-1, open_u=112.0, high_u=115.0, low_u=100.0, stop_u=105.0, tp_u=90.0)
    assert ev_gs == "SL" and px_gs == 112.0, f"Short gap SL failed: {(ev_gs, px_gs)}"
    ev_tpl, px_tpl = evaluate_intrabar_stop_tp(direction=+1, open_u=114.0, high_u=116.0, low_u=112.0, stop_u=95.0, tp_u=110.0)
    assert ev_tpl == "TP" and px_tpl == 110.0, f"Long capped TP failed: {(ev_tpl, px_tpl)}"
    ev_tps, px_tps = evaluate_intrabar_stop_tp(direction=-1, open_u=86.0, high_u=89.0, low_u=84.0, stop_u=105.0, tp_u=90.0)
    assert ev_tps == "TP" and px_tps == 90.0, f"Short capped TP failed: {(ev_tps, px_tps)}"
    results["test2_gap_through_sl_and_tp_cap"] = {
        "status": "PASS",
        "long_gap_sl": px_gl,
        "short_gap_sl": px_gs,
        "long_tp_cap": px_tpl,
        "short_tp_cap": px_tps,
    }

    # Test 3: 2x stressed stop slippage on SL/trail vs 1x on TP (both m=1.0 and m=2.0)
    hs, bs, sig = 2.0, 3.0, 0.01  # 2 bps hs, 3 bps bs, 0.01 sigma_1h -> k_vol*sig = 5 bps
    for m in (1.0, 2.0):
        tot_tp, f_tp, sp_tp, sl_tp = compute_exit_cost_components(hs, bs, sig, m, stressed_stop=False)
        tot_sl, f_sl, sp_sl, sl_sl = compute_exit_cost_components(hs, bs, sig, m, stressed_stop=True)
        exp_tp = m * (0.0005 + 0.0002 + 0.0003 + K_VOL_SLIP * sig)
        exp_sl = m * (0.0005 + 0.0002 + 2.0 * (0.0003 + K_VOL_SLIP * sig))
        assert abs(tot_tp - exp_tp) < 1e-12, f"TP cost mismatch m={m}: {tot_tp} vs {exp_tp}"
        assert abs(tot_sl - exp_sl) < 1e-12, f"SL cost mismatch m={m}: {tot_sl} vs {exp_sl}"
        assert abs(sl_sl - 2.0 * sl_tp) < 1e-12, f"Stop slip not 2x normal slip m={m}"
        assert abs(f_sl - f_tp) < 1e-12 and abs(sp_sl - sp_tp) < 1e-12
    results["test3_stressed_stop_slippage"] = {
        "status": "PASS",
        "m1_tp_bps": compute_exit_cost_components(hs, bs, sig, 1.0, False)[0] * 1e4,
        "m1_sl_bps": compute_exit_cost_components(hs, bs, sig, 1.0, True)[0] * 1e4,
        "m2_sl_bps": compute_exit_cost_components(hs, bs, sig, 2.0, True)[0] * 1e4,
    }

    # Test 4: Cross-margin MMR liquidation on intra-bar adverse extreme + 0.50% clearance fee
    eq0 = 100.0
    qtys = np.array([5.0], dtype=np.float64)     # 5x long at $100 notional $500
    ref_px = np.array([100.0], dtype=np.float64)
    mmr = np.array([MMR_ALT], dtype=np.float64)  # 1.0% MMR
    # Bar low plunges to 80.5 -> unrealized = -97.5 -> eq_adv = 2.5 <= MM = 5*80.5*0.01 = 4.025 -> LIQUIDATED!
    low_px = np.array([80.5], dtype=np.float64)
    close_px = np.array([98.0], dtype=np.float64)  # close recovers, MUST STILL liquidate on low!
    liq_adv, eq_adv, mm_adv, _ = check_cross_margin_liquidation(qtys, ref_px, low_px, eq0, mmr)
    liq_cls, eq_cls, mm_cls, _ = check_cross_margin_liquidation(qtys, ref_px, close_px, eq0, mmr)
    assert liq_adv and (not liq_cls), f"Adverse extreme liq failed: adv={liq_adv}, cls={liq_cls}"
    not_liq = float(np.sum(np.abs(qtys) * low_px))
    c_sl, _, _, _ = compute_exit_cost_components(2.0, 2.0, 0.01, 1.0, stressed_stop=True)
    fee_clr = not_liq * LIQ_CLEARANCE_FEE
    eq_after = max(0.0, eq_adv - not_liq * c_sl - fee_clr)
    assert fee_clr > 0.0 and eq_after == 0.0
    # Short adverse extreme test (high triggers liq even if close recovers)
    qtys_s = np.array([-5.0], dtype=np.float64)
    high_px = np.array([119.0], dtype=np.float64)
    liq_s, eq_s, mm_s, _ = check_cross_margin_liquidation(qtys_s, ref_px, high_px, eq0, mmr)
    assert liq_s and eq_s <= mm_s, f"Short adverse extreme liq failed: eq={eq_s}, mm={mm_s}"
    results["test4_cross_margin_liquidation"] = {
        "status": "PASS",
        "long_eq_adv": eq_adv,
        "long_mm_adv": mm_adv,
        "clearance_fee_usdt": fee_clr,
        "eq_after_floor": eq_after,
        "short_liq_triggered": bool(liq_s),
    }

    # Test 5: External 25% UTC daily-loss breaker fires, flattens, locks same day, resets next 00:00Z
    brk = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)
    day0_ts = 1_700_000_000_000 - (1_700_000_000_000 % 86_400_000)
    assert not brk.update(day0_ts, 100.0)
    assert not brk.update(day0_ts + 3_600_000, 76.0)
    assert brk.update(day0_ts + 7_200_000, 74.5)           # -25.5% -> TRIP!
    assert brk.update(day0_ts + 10_800_000, 95.0)          # stays locked rest of UTC day
    assert not brk.update(day0_ts + 86_400_000, 74.5)      # resets at next 00:00Z
    assert len(brk.trip_events) == 1
    results["test5_daily_loss_breaker"] = {"status": "PASS", "trip_count": len(brk.trip_events)}

    return results


# ---------------------------------------------------------------------------
# E6 Signal Vector Helper
# ---------------------------------------------------------------------------

def _compute_e6_signal_and_vol(
    panel: PanelData,
    r2: R2Features,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (e_idxs, s_vec, sigma_ann_vec) for eligible E6 coins at bar t."""
    elig = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.sigma_720[t, u_idxs])
        & (panel.sigma_720[t, u_idxs] > 0.0)
        & panel.valid_72h[t, u_idxs]
        & panel.valid_168h[t, u_idxs]
        & panel.valid_336h[t, u_idxs]
        & r2.valid_720h[t, u_idxs]
        & can_hold_all[t, u_idxs]
    )
    e_idxs = u_idxs[elig]
    if len(e_idxs) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    sig720 = panel.sigma_720[t, e_idxs]
    sig_ann = panel.sigma_ann[t, e_idxs]
    s = 0.25 * (
        np.tanh(panel.r_72h[t, e_idxs] / (sig720 * math.sqrt(72.0)))
        + np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
        + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
        + np.tanh(r2.r_720h[t, e_idxs] / (sig720 * math.sqrt(720.0)))
    )
    return e_idxs, s, sig_ann


# ---------------------------------------------------------------------------
# Unified Phase 4B Causal Simulator (L1-L3, R1-R4)
# ---------------------------------------------------------------------------

def simulate_phase4b(
    panel: PanelData,
    r2: R2Features,
    atr24: np.ndarray,
    mmr_arr: np.ndarray,
    variant_id: str,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    *,
    skip_mc_boot: bool = False,
    mc_tail_shock: bool = False,
    tail_mask_override: np.ndarray | None = None,
    r_mkt_override: np.ndarray | None = None,
    sigma_mkt_override: np.ndarray | None = None,
    boot_seed: int = SEED_P4B_BOOT,
    mc_seed: int = SEED_P4B_MC_DD,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run strictly causal hourly simulation for one Phase 4B variant/track/regime/slice."""
    cfg = VARIANT_CFG[variant_id]
    family: str = cfg["family"]
    g_max: float = float(cfg["g_max"])
    sigma_tgt: float | None = cfg["sigma_target"]
    tp_r: float | None = cfg["tp_r"]
    use_trail: bool = bool(cfg["trail"])
    stop_init_mult: float | None = cfg["stop_init_mult"]
    cost_m = _cost_mult(cost_regime)

    equity_start = float(track["equity"])
    univ_name = str(track["universe"])
    is_top30 = univ_name == "top30_pit"
    univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
    can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5

    if slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    elif slice_name == "selection":
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    else:
        raise ValueError(f"Unsupported slice_name: {slice_name!r}")

    t_steps = e_idx - s_idx + 1
    years = t_steps / HOURS_PER_YEAR
    months_len = t_steps / HOURS_PER_MONTH
    n_sym = len(panel.symbols)

    # Portfolio & per-position states
    qty_exec = np.zeros(n_sym, dtype=np.float64)
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)

    # Per-position stop / TP / trail / lockout / episode trackers
    entry_t = np.full(n_sym, -1, dtype=np.int64)
    pos_dir = np.zeros(n_sym, dtype=np.int8)
    stop_px = np.full(n_sym, np.nan, dtype=np.float64)
    stop_init_px = np.full(n_sym, np.nan, dtype=np.float64)
    tp_px = np.full(n_sym, np.nan, dtype=np.float64)
    hh_ll = np.full(n_sym, np.nan, dtype=np.float64)
    trail_ratcheted = np.zeros(n_sym, dtype=bool)
    locked_until_00z = np.zeros(n_sym, dtype=bool)
    ep_pnl = np.zeros(n_sym, dtype=np.float64)

    closed_pnls: list[float] = []
    closed_reasons: list[str] = []

    equity = equity_start
    ruin = False
    liquidations = 0
    breaker_trips = 0
    n_trades_orders = 0
    n_forced_closes = 0
    n_rejected_orders = 0
    n_fills_ohlc4 = 0
    n_fills_5m_fb = 0
    breaker = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)

    hourly_net_r = np.zeros(t_steps, dtype=np.float64)
    hourly_gross_r = np.zeros(t_steps, dtype=np.float64)
    hourly_non_price_r = np.zeros(t_steps, dtype=np.float64)
    w_pre_list: list[tuple[np.ndarray, np.ndarray]] = [] if mc_tail_shock else []
    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start
    gross_series = np.zeros(t_steps, dtype=np.float64)

    tot_price_pnl = 0.0
    tot_funding_drag = 0.0
    tot_fees = 0.0
    tot_spread = 0.0
    tot_slip = 0.0
    tot_liq_clear = 0.0
    tot_traded_notional = 0.0
    tot_abs_dw = 0.0
    max_gross_trade = 0.0
    max_gross_hourly = 0.0
    min_margin_ratio_eq_over_mm = float("inf")

    def _clear_pos_state(g: int) -> None:
        qty_exec[g] = 0.0
        entry_t[g] = -1
        pos_dir[g] = 0
        stop_px[g] = np.nan
        stop_init_px[g] = np.nan
        tp_px[g] = np.nan
        hh_ll[g] = np.nan
        trail_ratcheted[g] = False
        ep_pnl[g] = 0.0

    def _close_episode(g: int, reason: str) -> None:
        closed_pnls.append(float(ep_pnl[g]))
        closed_reasons.append(reason)
        _clear_pos_state(g)

    def _liquidate_all_cross_margin(t_bar: int, mark_arr: np.ndarray, eq_ref: float, bar_eq_before: float) -> float:
        """Close all open positions at stressed taker + 0.50% clearance fee, ruin=True."""
        nonlocal equity, ruin, liquidations, tot_fees, tot_spread, tot_slip, tot_liq_clear
        nonlocal tot_price_pnl, tot_traded_notional, tot_abs_dw, n_trades_orders, n_forced_closes
        held = np.flatnonzero(qty_exec != 0.0)
        tot_liq_cost = 0.0
        for g_np in held:
            g = int(g_np)
            px_m = float(mark_arr[g])
            if not (math.isfinite(px_m) and px_m > 0.0):
                px_m = float(last_fill_px[g])
            dp = float(qty_exec[g] * (px_m - last_fill_px[g]))
            trd_not = abs(qty_exec[g]) * px_m
            tot_c, f_f, s_f, sl_f = compute_exit_cost_components(
                float(panel.tier_half_spread_bps[t_bar, g]) if math.isfinite(panel.tier_half_spread_bps[t_bar, g]) else float(last_hs_bps[g]),
                float(panel.tier_base_slip_bps[t_bar, g]) if math.isfinite(panel.tier_base_slip_bps[t_bar, g]) else float(last_bs_bps[g]),
                float(panel.sigma_720[t_bar, g]) if math.isfinite(panel.sigma_720[t_bar, g]) else float(last_sig720[g]),
                cost_m,
                stressed_stop=True,
            )
            c_tx = trd_not * tot_c
            c_clr = trd_not * LIQ_CLEARANCE_FEE
            tot_price_pnl += dp
            tot_fees += trd_not * f_f
            tot_spread += trd_not * s_f
            tot_slip += trd_not * sl_f
            tot_liq_clear += c_clr
            tot_liq_cost += c_tx + c_clr
            tot_traded_notional += trd_not
            if bar_eq_before > 0.0:
                tot_abs_dw += trd_not / bar_eq_before
            n_trades_orders += 1
            n_forced_closes += 1
            ep_pnl[g] += dp - c_tx - c_clr
            _close_episode(g, "LIQ")
        liquidations += 1
        ruin = True
        equity = max(0.0, eq_ref - tot_liq_cost)
        return tot_liq_cost

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity

        if ruin or eq_before <= 0.0:
            eq_curve[step_i + 1] = equity
            if mc_tail_shock:
                w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
            continue

        # Record pre-bar weights for optional tail-shock MC
        if mc_tail_shock:
            if step_i > 0:
                hp = np.flatnonzero(qty_exec != 0.0)
                if len(hp) > 0:
                    w_pre_list.append((hp.copy(), ((qty_exec[hp] * last_fill_px[hp]) / eq_before).copy()))
                else:
                    w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
            else:
                w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))

        # Reset daily same-day stop lockout at 00:00Z (locks created during bar t itself happen AFTER this!)
        if panel.is_day_00[t]:
            locked_until_00z.fill(False)

        bar_price_pnl = 0.0
        bar_funding_drag = 0.0
        bar_fee = 0.0
        bar_spr = 0.0
        bar_slp = 0.0

        # STEP 1: Causal trailing stop ratchet (strictly using bar t-1 data BEFORE bar t opens!)
        if use_trail and step_i > 0:
            held_tr = np.flatnonzero(qty_exec != 0.0)
            for g_np in held_tr:
                g = int(g_np)
                if t >= entry_t[g] + 2:
                    d_g = int(pos_dir[g])
                    atr_prev = float(atr24[t - 1, g])
                    if math.isfinite(panel.high[t - 1, g]) and math.isfinite(panel.low[t - 1, g]) and not panel.is_frozen[t - 1, g]:
                        if d_g > 0:
                            if not math.isfinite(hh_ll[g]) or panel.high[t - 1, g] > hh_ll[g]:
                                hh_ll[g] = float(panel.high[t - 1, g])
                            if math.isfinite(atr_prev) and atr_prev > 0.0:
                                cand = float(hh_ll[g] - TRAIL_ATR_MULT * atr_prev)
                                if not math.isfinite(stop_px[g]) or cand > stop_px[g] + 1e-12:
                                    stop_px[g] = cand
                                    if math.isfinite(stop_init_px[g]) and cand > stop_init_px[g] + 1e-12:
                                        trail_ratcheted[g] = True
                        elif d_g < 0:
                            if not math.isfinite(hh_ll[g]) or panel.low[t - 1, g] < hh_ll[g]:
                                hh_ll[g] = float(panel.low[t - 1, g])
                            if math.isfinite(atr_prev) and atr_prev > 0.0:
                                cand = float(hh_ll[g] + TRAIL_ATR_MULT * atr_prev)
                                if not math.isfinite(stop_px[g]) or cand < stop_px[g] - 1e-12:
                                    stop_px[g] = cand
                                    if math.isfinite(stop_init_px[g]) and cand < stop_init_px[g] - 1e-12:
                                        trail_ratcheted[g] = True

        # STEP 2: Intra-bar worst-case adverse cross-margin liquidation check (longs at low_t, shorts at high_t)
        if step_i > 0:
            held_liq = np.flatnonzero(qty_exec != 0.0)
            if len(held_liq) > 0:
                valid_cont = panel.next_bar_contiguous_same_epoch[t - 1, held_liq]
                h_adv = held_liq[valid_cont]
                if len(h_adv) > 0:
                    adv_px = np.where(pos_dir[h_adv] > 0, panel.low[t, h_adv], panel.high[t, h_adv])
                    adv_ok = np.isfinite(adv_px) & (adv_px > 0.0)
                    if np.any(adv_ok):
                        h_check = h_adv[adv_ok]
                        full_adv = last_fill_px.copy()
                        full_adv[h_check] = adv_px[adv_ok]
                        # Only count contiguous valid open positions in mark check
                        q_tmp = np.zeros(n_sym, dtype=np.float64)
                        q_tmp[h_check] = qty_exec[h_check]
                        is_liq, eq_adv, mm_adv, _ = check_cross_margin_liquidation(
                            q_tmp, last_fill_px, full_adv, eq_before, mmr_arr
                        )
                        if mm_adv > 0.0:
                            min_margin_ratio_eq_over_mm = min(min_margin_ratio_eq_over_mm, eq_adv / mm_adv)
                        if is_liq:
                            # Mark surviving non-contiguous positions at last_fill_px
                            liq_cost = _liquidate_all_cross_margin(t, full_adv, eq_adv, eq_before)
                            eq_curve[step_i + 1] = equity
                            hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                            hourly_gross_r[step_i] = (eq_adv - eq_before) / eq_before if eq_before > 0.0 else 0.0
                            hourly_non_price_r[step_i] = -liq_cost / eq_before if eq_before > 0.0 else 0.0
                            continue

        # STEP 3: Intra-bar SL / TP / Trailing-Stop check (strictly u >= t_entry + 2)
        if step_i > 0 and (stop_init_mult is not None or use_trail):
            held_st = np.flatnonzero(qty_exec != 0.0)
            for g_np in held_st:
                g = int(g_np)
                if t >= entry_t[g] + 2 and panel.next_bar_contiguous_same_epoch[t - 1, g]:
                    op_u = float(panel.open_[t, g])
                    hi_u = float(panel.high[t, g])
                    lo_u = float(panel.low[t, g])
                    if not (math.isfinite(op_u) and math.isfinite(hi_u) and math.isfinite(lo_u) and op_u > 0.0):
                        continue
                    s_u = float(stop_px[g]) if math.isfinite(stop_px[g]) else None
                    tp_u = float(tp_px[g]) if math.isfinite(tp_px[g]) else None
                    ev, fill_px = evaluate_intrabar_stop_tp(int(pos_dir[g]), op_u, hi_u, lo_u, s_u, tp_u)
                    if ev is not None and fill_px is not None:
                        dp = float(qty_exec[g] * (fill_px - last_fill_px[g]))
                        trd_not = abs(qty_exec[g]) * fill_px
                        stressed = (ev == "SL")
                        _, f_f, s_f, sl_f = compute_exit_cost_components(
                            float(panel.tier_half_spread_bps[t, g]),
                            float(panel.tier_base_slip_bps[t, g]),
                            float(panel.sigma_720[t, g]),
                            cost_m,
                            stressed_stop=stressed,
                        )
                        c_f = trd_not * f_f
                        c_s = trd_not * s_f
                        c_sl = trd_not * sl_f
                        bar_price_pnl += dp
                        bar_fee += c_f
                        bar_spr += c_s
                        bar_slp += c_sl
                        tot_traded_notional += trd_not
                        if eq_before > 0.0:
                            tot_abs_dw += trd_not / eq_before
                        n_trades_orders += 1
                        ep_pnl[g] += dp - (c_f + c_s + c_sl)
                        if ev == "TP":
                            reason = "TP"
                        else:
                            if family == "lev_e6":
                                reason = "TRAIL"  # R4 has no separate fixed SL
                            elif use_trail and trail_ratcheted[g]:
                                reason = "TRAIL"
                            else:
                                reason = "SL"
                        _close_episode(g, reason)
                        locked_until_00z[g] = True

        # STEP 4: Realize t-1 -> t holding PnL, funding & unexpected halt liquidation for surviving coins
        if step_i > 0:
            held_in = np.flatnonzero(qty_exec != 0.0)
            if len(held_in) > 0:
                valid_in = panel.next_bar_contiguous_same_epoch[t - 1, held_in]
                hv = held_in[valid_in]
                if len(hv) > 0:
                    p0 = last_fill_px[hv]
                    p1 = panel.p_fill[t, hv]
                    dp_vec = qty_exec[hv] * (p1 - p0)
                    bar_price_pnl += float(np.sum(dp_vec))
                    ep_pnl[hv] += dp_vec

                    f_set = panel.funding_settles[t, hv]
                    if np.any(f_set):
                        hf = hv[f_set]
                        f_rate = np.where(np.isfinite(panel.funding_event_rate[t, hf]), panel.funding_event_rate[t, hf], 0.0)
                        mk = panel.mark_close[t, hf]
                        mk = np.where(np.isfinite(mk) & (mk > 0.0), mk, panel.p_fill[t, hf])
                        fd_vec = qty_exec[hf] * mk * f_rate
                        bar_funding_drag += float(np.sum(fd_vec))
                        ep_pnl[hf] -= fd_vec

                hbad = held_in[~valid_in]
                for g_np in hbad:
                    g = int(g_np)
                    px_liq = float(last_fill_px[g])
                    trd_not = abs(qty_exec[g]) * px_liq
                    _, f_f, s_f, sl_f = compute_exit_cost_components(
                        float(last_hs_bps[g]),
                        float(last_bs_bps[g]),
                        float(last_sig720[g]),
                        cost_m,
                        stressed_stop=True,
                    )
                    c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
                    bar_fee += c_f
                    bar_spr += c_s
                    bar_slp += c_sl
                    tot_traded_notional += trd_not
                    if eq_before > 0.0:
                        tot_abs_dw += trd_not / eq_before
                    n_trades_orders += 1
                    n_forced_closes += 1
                    ep_pnl[g] -= (c_f + c_s + c_sl)
                    _close_episode(g, "FORCED")

        equity = max(eq_before + bar_price_pnl - bar_funding_drag - (bar_fee + bar_spr + bar_slp), 0.0)
        tot_price_pnl += bar_price_pnl
        tot_funding_drag += bar_funding_drag
        tot_fees += bar_fee
        tot_spread += bar_spr
        tot_slip += bar_slp

        # Update surviving positions' reference fill price to bar t p_fill
        held_surv = np.flatnonzero(qty_exec != 0.0)
        if len(held_surv) > 0:
            ps = panel.p_fill[t, held_surv]
            ok_ps = np.isfinite(ps) & (ps > 0.0)
            last_fill_px[held_surv[ok_ps]] = ps[ok_ps]

        if equity <= 0.0:
            ruin = True
            eq_curve[step_i + 1] = 0.0
            hourly_net_r[step_i] = -1.0
            hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
            hourly_non_price_r[step_i] = (-bar_funding_drag - (bar_fee + bar_spr + bar_slp)) / eq_before if eq_before > 0.0 else 0.0
            continue

        # STEP 5: Close-bar cross-margin liquidation check (marked at C_t)
        if len(held_surv) > 0:
            c_arr = panel.close[t]
            valid_c = np.isfinite(c_arr[held_surv]) & (c_arr[held_surv] > 0.0)
            if np.any(valid_c):
                hc = held_surv[valid_c]
                q_tmp = np.zeros(n_sym, dtype=np.float64)
                q_tmp[hc] = qty_exec[hc]
                is_liq_c, eq_c, mm_c, _ = check_cross_margin_liquidation(
                    q_tmp, last_fill_px, c_arr, equity, mmr_arr
                )
                if mm_c > 0.0:
                    min_margin_ratio_eq_over_mm = min(min_margin_ratio_eq_over_mm, eq_c / mm_c)
                if is_liq_c:
                    liq_cost_c = _liquidate_all_cross_margin(t, c_arr, eq_c, eq_before)
                    eq_curve[step_i + 1] = equity
                    hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                    hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
                    hourly_non_price_r[step_i] = (-bar_funding_drag - (bar_fee + bar_spr + bar_slp) - liq_cost_c) / eq_before if eq_before > 0.0 else 0.0
                    continue

        # STEP 6: External 25% UTC daily-loss breaker
        halted_now = breaker.update(ts_now, equity)

        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)
        p_t = panel.p_fill[t]

        trade_fee = 0.0
        trade_spr = 0.0
        trade_slp = 0.0
        did_trade_this_bar = False

        def _exec_close_one(g: int, reason: str, stressed_exit: bool) -> None:
            nonlocal trade_fee, trade_spr, trade_slp, tot_traded_notional, tot_abs_dw
            nonlocal n_trades_orders, n_forced_closes, n_fills_ohlc4, n_fills_5m_fb
            px = float(p_t[g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(panel.ohlc4[t, g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(last_fill_px[g])
            trd_not = abs(qty_exec[g]) * px
            _, f_f, s_f, sl_f = compute_exit_cost_components(
                float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g]),
                float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g]),
                float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g]),
                cost_m,
                stressed_stop=stressed_exit,
            )
            c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
            trade_fee += c_f
            trade_spr += c_s
            trade_slp += c_sl
            tot_traded_notional += trd_not
            if equity > 0.0:
                tot_abs_dw += trd_not / equity
            n_trades_orders += 1
            if reason in ("FORCED", "BREAKER"):
                n_forced_closes += 1
            if panel.fill_is_ohlc4[t, g]:
                n_fills_ohlc4 += 1
            elif panel.pbar_fallback_5m[t, g]:
                n_fills_5m_fb += 1
            ep_pnl[g] -= (c_f + c_s + c_sl)
            _close_episode(g, reason)

        if halted_now:
            if len(held_idxs) > 0:
                for g_np in held_idxs:
                    _exec_close_one(int(g_np), "BREAKER", stressed_exit=True)
                breaker_trips += 1
        else:
            # Forced structural exits (delisting / halt / epoch / monthly universe exit)
            for g_np in held_idxs:
                g = int(g_np)
                if not can_hold_all[t, g]:
                    _exec_close_one(g, "FORCED", stressed_exit=False)

            # Daily 00:00Z decision
            if panel.is_day_00[t]:
                held_now_d = np.flatnonzero(qty_exec != 0.0)
                cur_w_full = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / equity, 0.0)

                if family == "lev_e6":
                    assert sigma_tgt is not None
                    e_idxs, s_vec, sig_ann = _compute_e6_signal_and_vol(panel, r2, t, u_idxs, can_hold_all)
                    target_w_full = np.zeros(n_sym, dtype=np.float64)
                    do_trade: set[int] = set()
                    if len(e_idxs) > 0:
                        cov_mat = _get_sigma_r2_ann(panel, t, e_idxs, cov_cache)
                        w_raw = s_vec / sig_ann
                        w_tgt = vol_norm_gmax(w_raw, cov_mat, sigma_tgt, g_max)
                        delta = _buffer_delta(panel, t, e_idxs, w_tgt, sigma_target=sigma_tgt, kappa_b=KAPPA_B_R2)
                        w_prev = cur_w_full[e_idxs]
                        exec_mask = (
                            (np.abs(w_tgt - w_prev) > delta)
                            | (w_tgt == 0.0)
                            | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                        )
                        for loc_i, g_i in enumerate(e_idxs):
                            g = int(g_i)
                            target_w_full[g] = w_tgt[loc_i]
                            if exec_mask[loc_i] and (not locked_until_00z[g] or w_tgt[loc_i] == 0.0):
                                do_trade.add(g)
                    e_set = set(int(x) for x in e_idxs)
                    for g_np in held_now_d:
                        g = int(g_np)
                        if g not in e_set:
                            target_w_full[g] = 0.0
                            do_trade.add(g)

                    if do_trade:
                        old_qty = qty_exec.copy()
                        new_qty = qty_exec.copy()
                        round_cands: list[int] = []
                        for g in sorted(do_trade):
                            if target_w_full[g] == 0.0:
                                new_qty[g] = 0.0
                            elif not locked_until_00z[g]:
                                round_cands.append(g)

                        # Keep untouched coins' notional against G_max cap
                        if round_cands:
                            kept_idxs = [int(i) for i in np.flatnonzero(new_qty != 0.0) if int(i) not in do_trade]
                            kept_gross = sum(
                                abs(new_qty[g]) * float(p_t[g])
                                for g in kept_idxs
                                if math.isfinite(p_t[g]) and p_t[g] > 0.0
                            )
                            avail_eq = max(g_max * equity - kept_gross, 0.0)
                            if avail_eq <= 0.0:
                                for g in round_cands:
                                    new_qty[g] = 0.0
                                    n_rejected_orders += 1
                                max_gross_trade = max(max_gross_trade, kept_gross / equity)
                            else:
                                tgt_nots = np.array([target_w_full[g] * equity for g in round_cands], dtype=np.float64)
                                q_res = round_portfolio_gmax(
                                    tgt_nots, avail_eq, 1.0,
                                    [float(p_t[g]) for g in round_cands],
                                    [panel.specs[g] for g in round_cands],
                                )
                                tot_g_ratio = (kept_gross + q_res["gross_notional_usdt"]) / equity
                                assert tot_g_ratio <= g_max + 1e-12, f"G_max violated: {tot_g_ratio} > {g_max}"
                                max_gross_trade = max(max_gross_trade, float(tot_g_ratio))
                                for k, g in enumerate(round_cands):
                                    new_qty[g] = float(q_res["qtys"][k])
                                    if q_res["orders"][k]["rejected"]:
                                        n_rejected_orders += 1

                        changed = np.flatnonzero(np.abs(new_qty - old_qty) > 1e-12)
                        for g_np in changed:
                            did_trade_this_bar = True
                            g = int(g_np)
                            q_old = float(old_qty[g])
                            q_new = float(new_qty[g])
                            dq = abs(q_new - q_old)
                            px = float(p_t[g])
                            trd_not = dq * px
                            _, f_f, s_f, sl_f = compute_exit_cost_components(
                                float(panel.tier_half_spread_bps[t, g]),
                                float(panel.tier_base_slip_bps[t, g]),
                                float(panel.sigma_720[t, g]),
                                cost_m,
                                stressed_stop=False,
                            )
                            c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
                            c_tot = c_f + c_s + c_sl
                            trade_fee += c_f
                            trade_spr += c_s
                            trade_slp += c_sl
                            tot_traded_notional += trd_not
                            if equity > 0.0:
                                tot_abs_dw += trd_not / equity
                            n_trades_orders += 1
                            if panel.fill_is_ohlc4[t, g]:
                                n_fills_ohlc4 += 1
                            elif panel.pbar_fallback_5m[t, g]:
                                n_fills_5m_fb += 1

                            if q_old != 0.0 and q_new == 0.0:
                                ep_pnl[g] -= c_tot
                                _close_episode(g, "REBAL")
                            elif q_old != 0.0 and q_new != 0.0 and (q_old * q_new < 0.0):
                                # Sign flip: split cost proportionally between closing old & opening new episode
                                frac_close = abs(q_old) / dq
                                ep_pnl[g] -= c_tot * frac_close
                                _close_episode(g, "REBAL")
                                qty_exec[g] = q_new
                                pos_dir[g] = 1 if q_new > 0.0 else -1
                                entry_t[g] = t
                                ep_pnl[g] = -c_tot * (1.0 - frac_close)
                                if use_trail:
                                    atr_now = float(atr24[t, g])
                                    if math.isfinite(atr_now) and atr_now > 0.0:
                                        stop_init_px[g] = px - pos_dir[g] * TRAIL_ATR_MULT * atr_now
                                        stop_px[g] = stop_init_px[g]
                                        hh_ll[g] = px
                                        trail_ratcheted[g] = False
                            elif q_old == 0.0 and q_new != 0.0:
                                # New entry
                                qty_exec[g] = q_new
                                pos_dir[g] = 1 if q_new > 0.0 else -1
                                entry_t[g] = t
                                ep_pnl[g] = -c_tot
                                if use_trail:
                                    atr_now = float(atr24[t, g])
                                    if math.isfinite(atr_now) and atr_now > 0.0:
                                        stop_init_px[g] = px - pos_dir[g] * TRAIL_ATR_MULT * atr_now
                                        stop_px[g] = stop_init_px[g]
                                        hh_ll[g] = px
                                        trail_ratcheted[g] = False
                            else:
                                # Same-side rebalance nudge: DO NOT reset trailing stop!
                                qty_exec[g] = q_new
                                ep_pnl[g] -= c_tot

                else:
                    # Discrete asymmetric R:R family (R1, R2, R3): flat coins only, no pyramiding
                    e_idxs, s_vec, _ = _compute_e6_signal_and_vol(panel, r2, t, u_idxs, can_hold_all)
                    g_open = float(np.sum(np.abs(cur_w_full[held_now_d]))) if len(held_now_d) > 0 else 0.0
                    cand_g: list[int] = []
                    cand_d: list[int] = []
                    cand_not: list[float] = []
                    cand_atr: list[float] = []
                    for loc_i, g_i in enumerate(e_idxs):
                        g = int(g_i)
                        if qty_exec[g] != 0.0 or locked_until_00z[g]:
                            continue
                        s_val = float(s_vec[loc_i])
                        atr_now = float(atr24[t, g])
                        if abs(s_val) < R_SIGNAL_THRESH or not (math.isfinite(atr_now) and atr_now > 0.0):
                            continue
                        d_g = 1 if s_val > 0.0 else -1
                        one_r = R_INIT_ATR_MULT * atr_now
                        q_raw = (R_RISK_FRAC * equity) / one_r
                        not_raw = q_raw * float(p_t[g])
                        cand_g.append(g)
                        cand_d.append(d_g)
                        cand_not.append(d_g * not_raw)
                        cand_atr.append(atr_now)

                    if cand_g:
                        g_new = sum(abs(x) for x in cand_not) / equity
                        room_w = max(0.0, g_max - g_open)
                        alpha_cap = min(1.0, room_w / max(g_new, 1e-12)) if (g_open + g_new > g_max) else 1.0
                        if alpha_cap > 0.0:
                            scaled_nots = np.array([x * alpha_cap for x in cand_not], dtype=np.float64)
                            avail_eq = max(g_max * equity - g_open * equity, 0.0)
                            if avail_eq > 0.0:
                                q_res = round_portfolio_gmax(
                                    scaled_nots, avail_eq, 1.0,
                                    [float(p_t[g]) for g in cand_g],
                                    [panel.specs[g] for g in cand_g],
                                )
                                tot_g_ratio = g_open + q_res["gross_notional_usdt"] / equity
                                assert tot_g_ratio <= g_max + 1e-12, f"R-series G_max violated: {tot_g_ratio} > {g_max}"
                                max_gross_trade = max(max_gross_trade, float(tot_g_ratio))
                                for k, g in enumerate(cand_g):
                                    q_new = float(q_res["qtys"][k])
                                    if q_res["orders"][k]["rejected"]:
                                        n_rejected_orders += 1
                                        continue
                                    if q_new == 0.0:
                                        continue
                                    did_trade_this_bar = True
                                    px = float(p_t[g])
                                    d_g = cand_d[k]
                                    atr_now = cand_atr[k]
                                    trd_not = abs(q_new) * px
                                    _, f_f, s_f, sl_f = compute_exit_cost_components(
                                        float(panel.tier_half_spread_bps[t, g]),
                                        float(panel.tier_base_slip_bps[t, g]),
                                        float(panel.sigma_720[t, g]),
                                        cost_m,
                                        stressed_stop=False,
                                    )
                                    c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
                                    trade_fee += c_f
                                    trade_spr += c_s
                                    trade_slp += c_sl
                                    tot_traded_notional += trd_not
                                    if equity > 0.0:
                                        tot_abs_dw += trd_not / equity
                                    n_trades_orders += 1
                                    if panel.fill_is_ohlc4[t, g]:
                                        n_fills_ohlc4 += 1
                                    elif panel.pbar_fallback_5m[t, g]:
                                        n_fills_5m_fb += 1

                                    qty_exec[g] = q_new
                                    pos_dir[g] = d_g
                                    entry_t[g] = t
                                    ep_pnl[g] = -(c_f + c_s + c_sl)
                                    one_r = R_INIT_ATR_MULT * atr_now
                                    stop_init_px[g] = px - d_g * one_r
                                    stop_px[g] = stop_init_px[g]
                                    tp_px[g] = (px + d_g * (tp_r * one_r)) if (tp_r is not None) else np.nan
                                    hh_ll[g] = px
                                    trail_ratcheted[g] = False
                        else:
                            n_rejected_orders += len(cand_g)

        tot_fees += trade_fee
        tot_spread += trade_spr
        tot_slip += trade_slp

        held_after = np.flatnonzero(qty_exec != 0.0)
        if len(held_after) > 0:
            pa = p_t[held_after]
            fin_a = np.isfinite(pa) & (pa > 0.0)
            last_fill_px[held_after[fin_a]] = pa[fin_a]
            last_hs_bps[held_after] = panel.tier_half_spread_bps[t, held_after]
            last_bs_bps[held_after] = panel.tier_base_slip_bps[t, held_after]
            last_sig720[held_after] = np.where(np.isfinite(panel.sigma_720[t, held_after]), panel.sigma_720[t, held_after], 0.0)
            gross_now = float(np.sum(np.abs(qty_exec[held_after]) * np.where(fin_a, pa, 0.0)))
            gross_series[step_i] = gross_now / equity if equity > 0.0 else 0.0
            max_gross_hourly = max(max_gross_hourly, gross_series[step_i])
            if did_trade_this_bar:
                max_gross_trade = max(max_gross_trade, gross_series[step_i])

        equity = max(equity - (trade_fee + trade_spr + trade_slp), 0.0)
        eq_curve[step_i + 1] = equity
        hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else 0.0
        hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
        hourly_non_price_r[step_i] = (
            (-bar_funding_drag - (bar_fee + bar_spr + bar_slp) - (trade_fee + trade_spr + trade_slp)) / eq_before
            if eq_before > 0.0
            else 0.0
        )

    # Summary statistics
    equity_end = float(eq_curve[-1])
    net_pnl = equity_end - equity_start
    net_ret_pct = (net_pnl / equity_start) * 100.0 if equity_start > 0.0 else 0.0
    if equity_end > 0.0 and equity_start > 0.0:
        ann_log_growth = math.log(equity_end / equity_start) / years
        monthly_comp_pct = (math.exp(ann_log_growth / 12.0) - 1.0) * 100.0
    else:
        ann_log_growth = -10.0
        monthly_comp_pct = -100.0

    std_net = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    std_gross = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    net_sr = float(np.mean(hourly_net_r) / std_net * math.sqrt(HOURS_PER_YEAR)) if std_net > 1e-15 else 0.0
    gross_sr = float(np.mean(hourly_gross_r) / std_gross * math.sqrt(HOURS_PER_YEAR)) if std_gross > 1e-15 else 0.0
    realized_vol_ann = float(std_net * math.sqrt(HOURS_PER_YEAR))

    peaks = np.maximum.accumulate(eq_curve)
    dds = np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 1.0)
    max_dd_pct = float(np.max(dds) * 100.0)

    turnover_rt_per_yr = (0.5 * tot_abs_dw) / years if years > 0.0 else 0.0
    tot_tx_cost = tot_fees + tot_spread + tot_slip + tot_liq_clear
    avg_cost_bps_rt = (2.0 * tot_tx_cost / tot_traded_notional * 1e4) if tot_traded_notional > 0.0 else 0.0
    funding_income = -tot_funding_drag
    pnl_recomp = tot_price_pnl + funding_income - tot_tx_cost
    conservation_err = abs(pnl_recomp - net_pnl)

    # Closed-trade diagnostics
    n_closed = len(closed_pnls)
    if n_closed > 0:
        cp_arr = np.asarray(closed_pnls, dtype=np.float64)
        wins = cp_arr[cp_arr > 0.0]
        losses = cp_arr[cp_arr < 0.0]
        win_rate_pct = float(len(wins) / n_closed * 100.0)
        realized_r = float(np.mean(wins) / np.mean(np.abs(losses))) if (len(wins) > 0 and len(losses) > 0) else None
        sl_hit_pct = float(sum(1 for x in closed_reasons if x == "SL") / n_closed * 100.0)
        tp_hit_pct = float(sum(1 for x in closed_reasons if x == "TP") / n_closed * 100.0)
        trail_hit_pct = float(sum(1 for x in closed_reasons if x == "TRAIL") / n_closed * 100.0)
        reason_counts = {rk: sum(1 for x in closed_reasons if x == rk) for rk in ("SL", "TP", "TRAIL", "REBAL", "FORCED", "BREAKER", "LIQ")}
    else:
        win_rate_pct = 0.0
        realized_r = None
        sl_hit_pct = 0.0
        tp_hit_pct = 0.0
        trail_hit_pct = 0.0
        reason_counts = {rk: 0 for rk in ("SL", "TP", "TRAIL", "REBAL", "FORCED", "BREAKER", "LIQ")}
    trades_per_month = float(n_closed / months_len) if months_len > 0.0 else 0.0

    # Kelly ceiling (optimistic GBM continuous-time bound)
    kelly_gmax = float((max(net_sr, 0.0) ** 2) / 2.0)
    kelly_monthly_pct = float((math.exp(kelly_gmax / 12.0) - 1.0) * 100.0)

    # Fixed-cost scenarios ($0 / $2 / $5 / $10 / $20 / month)
    fixed_sc = {
        f"${int(mc)}/mo": summarize_net_pnl(
            equity_start=equity_start,
            gross_pnl_usdt=tot_price_pnl,
            fees_usdt=tot_fees + tot_liq_clear,
            spread_usdt=tot_spread,
            slippage_usdt=tot_slip,
            rounding_drag_usdt=0.0,
            funding_usdt=tot_funding_drag,
            fixed_cost_usdt=mc * months_len,
        )
        for mc in FIXED_COSTS_MONTHLY
    }

    if skip_mc_boot:
        ci_low, ci_high, l95_1s = 0.0, 0.0, 0.0
        mc_base = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}
        mc_tail = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}
    else:
        b_seed = boot_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|boot") % 10000)
        m_seed_b = mc_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|mc") % 10000)
        m_seed_t = mc_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|tail") % 10000)
        boot_res = _circular_block_boot_sharpe(hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=b_seed)
        ci_low = float(boot_res["boot_ci_low"])
        ci_high = float(boot_res["boot_ci_high"])
        l95_1s = float(boot_res["boot_l95"])
        mc_base = mc_dd_diagnostics(
            hourly_net_r, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
            breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_b
        )
        if mc_tail_shock and tail_mask_override is not None and r_mkt_override is not None and sigma_mkt_override is not None:
            rr_tail = hourly_net_r.copy()
            for step_i in range(1, t_steps):
                if tail_mask_override[step_i] and sigma_mkt_override[step_i] > 1e-12:
                    h_idx, w_arr = w_pre_list[step_i]
                    if len(h_idx) > 0:
                        ti = s_idx + step_i
                        sig_i = panel.sigma_720[ti - 1, h_idx]
                        sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sigma_mkt_override[step_i])
                        r_sync = (sig_i / sigma_mkt_override[step_i]) * r_mkt_override[step_i]
                        rr_tail[step_i] = float(np.sum(w_arr * r_sync) + hourly_non_price_r[step_i])
            mc_tail = mc_dd_diagnostics(
                rr_tail, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
                breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_t
            )
        else:
            mc_tail = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}

    res: dict[str, Any] = {
        "variant_id": variant_id,
        "family": family,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "g_max": g_max,
        "sigma_target": sigma_tgt,
        "t_valid_hours": t_steps,
        "years": years,
        "months": months_len,
        "n_indep_168h_blocks": float(t_steps / 168.0),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": equity_end,
        "monthly_comp_return_pct": monthly_comp_pct,
        "ann_log_growth": ann_log_growth,
        "net_pnl_usdt": net_pnl,
        "net_return_pct": net_ret_pct,
        "net_sharpe": net_sr,
        "gross_sharpe": gross_sr,
        "net_sharpe_ci_low": ci_low,
        "net_sharpe_ci_high": ci_high,
        "net_sharpe_l95_1s": l95_1s,
        "realized_vol_ann": realized_vol_ann,
        "max_drawdown_pct": max_dd_pct,
        "p_dd30_12m": mc_base["p_dd30_12m"],
        "p_dd30_12m_tail_rho1": mc_tail["p_dd30_12m"],
        "mc_base": mc_base,
        "mc_tail_rho1": mc_tail,
        "liquidations": liquidations,
        "ruin": bool(ruin),
        "breaker_trips": breaker_trips,
        "win_rate_pct": win_rate_pct,
        "realized_R_multiple": realized_r,
        "sl_hit_pct": sl_hit_pct,
        "tp_hit_pct": tp_hit_pct,
        "trail_hit_pct": trail_hit_pct,
        "exit_reason_counts": reason_counts,
        "n_closed_trades": n_closed,
        "trades_per_month": trades_per_month,
        "turnover_rt_per_yr": turnover_rt_per_yr,
        "avg_cost_bps_rt": avg_cost_bps_rt,
        "kelly_ceiling_gmax": kelly_gmax,
        "kelly_ceiling_monthly_pct": kelly_monthly_pct,
        "avg_gross_exposure": float(np.mean(gross_series)),
        "max_gross_exposure_trade_time": float(max_gross_trade),
        "max_gross_exposure_hourly": float(max_gross_hourly),
        "min_eq_over_mm_ratio": None if not math.isfinite(min_margin_ratio_eq_over_mm) else float(min_margin_ratio_eq_over_mm),
        "pct_time_active": float(np.mean(gross_series > 1e-6) * 100.0),
        "price_pnl_usdt": tot_price_pnl,
        "funding_income_usdt": funding_income,
        "fees_usdt": tot_fees,
        "spread_usdt": tot_spread,
        "slippage_usdt": tot_slip,
        "liq_clearance_fee_usdt": tot_liq_clear,
        "conservation_err_usdt": conservation_err,
        "n_orders": n_trades_orders,
        "n_forced_close": n_forced_closes,
        "n_rejected_min_notional": n_rejected_orders,
        "fill_fallback_pct": (100.0 * (n_fills_ohlc4 + n_fills_5m_fb) / n_trades_orders) if n_trades_orders > 0 else 0.0,
        "fixed_cost_scenarios": fixed_sc,
    }
    return res, hourly_net_r


# ---------------------------------------------------------------------------
# Tail-Shock Market Helper (matching Phase 4 exactly)
# ---------------------------------------------------------------------------

def build_tail_shock_market(panel: PanelData, slice_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (tail_mask, r_mkt_slice, sigma_mkt_720_slice) where |z_mkt| > 2.0."""
    if slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    else:
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx

    t_all_mask = panel.in_top30 & np.isfinite(panel.r_1h)
    with np.errstate(invalid="ignore"):
        r_mkt_all = np.where(np.any(t_all_mask, axis=1), np.nanmean(np.where(t_all_mask, panel.r_1h, np.nan), axis=1), 0.0)
    r_mkt_all = np.where(np.isfinite(r_mkt_all), r_mkt_all, 0.0)
    sigma_720_all = pd.Series(r_mkt_all).rolling(720, min_periods=24).std(ddof=1).shift(1).to_numpy(dtype=np.float64)

    r_mkt_sl = r_mkt_all[s_idx : e_idx + 1]
    sig_sl = sigma_720_all[s_idx : e_idx + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        z_sl = np.where(np.isfinite(sig_sl) & (sig_sl > 1e-12), r_mkt_sl / sig_sl, 0.0)
    tail_mask = np.abs(z_sl) > 2.0
    return tail_mask, r_mkt_sl, sig_sl


# ---------------------------------------------------------------------------
# Markdown Report Writer
# ---------------------------------------------------------------------------

def _fmt_opt(val: float | None, fmt: str) -> str:
    return "n/a" if val is None else format(val, fmt)


def write_report(payload: dict[str, Any], out_path: Path) -> None:
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_selection"]}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_pretrain"]}
    p1_ref = payload["p1_reference"]
    bars = payload["evaluation_bars"]
    mt = payload["multiple_testing"]
    pd_r4 = payload["paired_diffs"]["r4_minus_l1"]
    pd_p1 = payload["paired_diffs"]["variants_minus_p1"]

    lines: list[str] = []
    lines.append("# Phase 4B Report — Leveraged `E6`, Asymmetric R:R Stops, Trailing-Stop Ablation & Real Binance MMR Liquidation")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase4b_preregistration.sha256`)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) `< {payload['meta']['sealed_cutoff_ms']}` (`measured`)")
    lines.append(f"- **Unit Tests (5/5):** **`PASS`** — SL-first tie-break, gap-through SL & capped TP, `2×` stressed stop slippage, cross-margin MMR liquidation + `0.50%` clearance fee, external `25%` daily-loss breaker (`measured`).")
    lines.append(f"- **Seeds (`assumed` locked):** `SEED_P4B_BOOT = {payload['seeds']['SEED_P4B_BOOT']}`, `SEED_P4B_MC_DD = {payload['seeds']['SEED_P4B_MC_DD']}`")
    lines.append(f"- **Multiple-Testing Ledger (`trials.parquet`):** `{mt['trials_rows_before']}` → **`{mt['trials_rows_after']}`** data rows (`+{mt['trials_rows_appended']}`, `K_nominal = {mt['k_nominal_entering']} → {mt['k_nominal_selection']}`, audit `K = {mt['k_nominal_audit_grid']}`, `phase = {mt['phase_tag']}`, prereg alias `phase4b_stop_lev`).")
    lines.append("")

    # Top-level honesty verdict
    bar_a_10k = [v for v in VARIANTS if bars["acct_10k_top30"][v]["bar_a_pass"]]
    bar_b_10k = [v for v in VARIANTS if bars["acct_10k_top30"][v]["bar_b_pass"]]
    bar_a_100 = [v for v in VARIANTS if bars["acct_100_alt5_nosurv"][v]["bar_a_pass"]]
    bar_b_100 = [v for v in VARIANTS if bars["acct_100_alt5_nosurv"][v]["bar_b_pass"]]
    lines.append("> [!CAUTION]")
    lines.append(
        f"> **HONEST BAR VERDICTS (Selection, `taker_1x`, `measured`):**\n"
        f"> - **Bar A — Owner Target (`+10.0%/mo`, no ruin, `2× > 0`, Pre-train `>= +3.0%/mo`):** "
        f"`acct_10k_top30`: **`{len(bar_a_10k)}/7` PASS** ({', '.join(bar_a_10k) if bar_a_10k else 'NONE'}); "
        f"`acct_100_alt5_nosurv`: **`{len(bar_a_100)}/7` PASS** ({', '.join(bar_a_100) if bar_a_100 else 'NONE'}).\n"
        f"> - **Bar B — Risk-Safe Promotion vs `P1_e6_base` (`LogG > P1`, `NSR > P1`, base & `ρ=1.0` `P(DD≥30%) < 5%`, no ruin, `2× > 0`):** "
        f"`acct_10k_top30`: **`{len(bar_b_10k)}/7` PASS** ({', '.join(bar_b_10k) if bar_b_10k else 'NONE'}); "
        f"`acct_100_alt5_nosurv`: **`{len(bar_b_100)}/7` PASS** ({', '.join(bar_b_100) if bar_b_100 else 'NONE'}).\n"
        f"> - **DSR Honesty Check:** Max `DSR(K=258)` across Selection `acct_10k_top30` `taker_1x` is **`{max(by_sel[('acct_10k_top30','taker_1x',v)]['dsr_k258'] for v in VARIANTS)*100:.2f}%`** (< `50%` → **`LOW_DSR_UNVALIDATED`**)."
    )
    lines.append("")

    # 1. Selection Pareto Frontier ($10k, taker_1x)
    lines.append("---")
    lines.append("")
    lines.append("## 1. Selection Pareto Frontier — `acct_10k_top30`, `taker_1x` (`14.17 mo`, `1.181 yr`, `measured`)")
    lines.append("")
    lines.append("| Variant | `G_max` | Mo % | Ann LogG | Net ($) | Net % | Net SR (`95% CI`) | Max DD | `P30` Base / `ρ=1` | Liq / Ruin / Brk | Win % | Real R | SL / TP / Trail % | Trd/mo | Turn/yr | Kelly `g_max` (Mo%) | `DSR(258)` | `PSR(1)` | Bar A / B |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    p1_10k = p1_ref[("acct_10k_top30", "taker_1x")]
    lines.append(
        f"| **`P1_e6_base` *(anchor)*** | `1.0×` | `{p1_10k['monthly_comp_return_pct']:+.2f}%` | `{p1_10k['net_log_growth_ann']:+.4f}` | `{fmt_usdt(p1_10k['net_pnl_usdt'])}` | `{fmt_pct(p1_10k['net_return_pct'])}` | "
        f"`{p1_10k['net_sharpe']:+.3f}` | `{p1_10k['max_drawdown_pct']:.2f}%` | `{p1_10k['p_dd30_12m']*100:.2f}%` / `{p1_10k['p_dd30_12m_tail_rho1']*100:.2f}%` | `0 / False / 0` | `—` | `—` | `—` | `—` | `{p1_10k['turnover_rt_per_yr']:.1f}` | `{p1_10k['kelly_ceiling_gmax']:.3f}` (`{p1_10k['kelly_ceiling_monthly_pct']:.2f}%`) | *`{p1_10k['dsr_k216']*100:.2f}%` (K=216)* | `{p1_10k['psr_k1']*100:.1f}%` | anchor |"
    )
    for vid in VARIANTS:
        r = by_sel[("acct_10k_top30", "taker_1x", vid)]
        b = bars["acct_10k_top30"][vid]
        lines.append(
            f"| `{vid}` | `{r['g_max']:.1f}×` | `{r['monthly_comp_return_pct']:+.2f}%` | `{r['ann_log_growth']:+.4f}` | `{fmt_usdt(r['net_pnl_usdt'])}` | `{fmt_pct(r['net_return_pct'])}` | "
            f"`{r['net_sharpe']:+.3f}` (`[{r['net_sharpe_ci_low']:+.2f},{r['net_sharpe_ci_high']:+.2f}]`) | `{r['max_drawdown_pct']:.2f}%` | `{r['p_dd30_12m']*100:.2f}%` / `{r['p_dd30_12m_tail_rho1']*100:.2f}%` | "
            f"`{r['liquidations']} / {r['ruin']} / {r['breaker_trips']}` | `{r['win_rate_pct']:.1f}%` | `{_fmt_opt(r['realized_R_multiple'], '.2f')}` | "
            f"`{r['sl_hit_pct']:.1f}/{r['tp_hit_pct']:.1f}/{r['trail_hit_pct']:.1f}` | `{r['trades_per_month']:.1f}` | `{r['turnover_rt_per_yr']:.1f}` | "
            f"`{r['kelly_ceiling_gmax']:.3f}` (`{r['kelly_ceiling_monthly_pct']:.2f}%`) | `{r['dsr_k258']*100:.2f}%` | `{r['psr_k1']*100:.1f}%` | "
            f"`{'PASS' if b['bar_a_pass'] else 'FAIL'} / {'PASS' if b['bar_b_pass'] else 'FAIL'}` |"
        )
    lines.append("")

    # 2. Selection Pareto — acct_1k_top30 & acct_100_alt5_nosurv (taker_1x & taker_2x)
    lines.append("## 2. Selection Summary — All `3` Tracks × `2` Cost Regimes (`taker_1x` & `taker_2x`, `measured`)")
    lines.append("")
    lines.append("| Track | Variant | `1×` Mo% / LogG / Net ($) / SR / DD / `P30`b/`ρ1` / Liq / Brk | `2×` Mo% / LogG / Net ($) / SR / DD / Liq / Brk | `1×` Win% / RealR / SL-TP-Trl% / Trd/m | `1×` `DSR(258)` / `DSR(265)` | `1×` Rej | `G_max_t / G_max_h` |")
    lines.append("| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: |")
    for trk in TRACKS:
        tid = trk["track_id"]
        if (tid, "taker_1x") in p1_ref:
            pa1 = p1_ref[(tid, "taker_1x")]
            pa2 = p1_ref[(tid, "taker_2x")]
            lines.append(
                f"| `{tid}` | **`P1_e6_base` *(anchor)*** | `{pa1['monthly_comp_return_pct']:+.2f}%` / `{pa1['net_log_growth_ann']:+.4f}` / `{fmt_usdt(pa1['net_pnl_usdt'])}` / `{pa1['net_sharpe']:+.2f}` / `{pa1['max_drawdown_pct']:.2f}%` / `{pa1['p_dd30_12m']*100:.2f}%` | "
                f"`{pa2['monthly_comp_return_pct']:+.2f}%` / `{pa2['net_log_growth_ann']:+.4f}` / `{fmt_usdt(pa2['net_pnl_usdt'])}` / `{pa2['net_sharpe']:+.2f}` / `{pa2['max_drawdown_pct']:.2f}%` | `—` | *`{pa1['dsr_k216']*100:.2f}%` (K=216)* | `—` | `≤1.0×` |"
            )
        for vid in VARIANTS:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            lines.append(
                f"| `{tid}` | `{vid}` | `{r1['monthly_comp_return_pct']:+.2f}%` / `{r1['ann_log_growth']:+.4f}` / `{fmt_usdt(r1['net_pnl_usdt'])}` / `{r1['net_sharpe']:+.2f}` / `{r1['max_drawdown_pct']:.2f}%` / `{r1['p_dd30_12m']*100:.1f}%`/`{r1['p_dd30_12m_tail_rho1']*100:.1f}%` / `{r1['liquidations']}` / `{r1['breaker_trips']}` | "
                f"`{r2['monthly_comp_return_pct']:+.2f}%` / `{r2['ann_log_growth']:+.4f}` / `{fmt_usdt(r2['net_pnl_usdt'])}` / `{r2['net_sharpe']:+.2f}` / `{r2['max_drawdown_pct']:.2f}%` / `{r2['liquidations']}` / `{r2['breaker_trips']}` | "
                f"`{r1['win_rate_pct']:.1f}%` / `{_fmt_opt(r1['realized_R_multiple'],'.2f')}` / `{r1['sl_hit_pct']:.0f}-{r1['tp_hit_pct']:.0f}-{r1['trail_hit_pct']:.0f}` / `{r1['trades_per_month']:.1f}` | "
                f"`{r1['dsr_k258']*100:.2f}%` / `{r1['dsr_k265']*100:.2f}%` | `{r1['n_rejected_min_notional']}` | `{r1['max_gross_exposure_trade_time']:.2f} / {r1['max_gross_exposure_hourly']:.2f}` |"
            )
    lines.append("")

    # 3. Supplementary taker_3x stress on acct_10k_top30
    lines.append("### Supplementary `taker_3x` Cost Stress (`acct_10k_top30`, Selection, NOT added to `trials.parquet`, `measured`)")
    lines.append("")
    lines.append("| Variant | `taker_3x` Mo% | Ann LogG | Net ($) | Net SR | Max DD | Liq / Brk | Avg Cost bps RT |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for vid in VARIANTS:
        r3 = payload["supp_taker_3x"][vid]
        lines.append(
            f"| `{vid}` | `{r3['monthly_comp_return_pct']:+.2f}%` | `{r3['ann_log_growth']:+.4f}` | `{fmt_usdt(r3['net_pnl_usdt'])}` | "
            f"`{r3['net_sharpe']:+.2f}` | `{r3['max_drawdown_pct']:.2f}%` | `{r3['liquidations']} / {r3['breaker_trips']}` | `{r3['avg_cost_bps_rt']:.2f}` |"
        )
    lines.append("")

    # 2b. Transaction Cost & Margin Decomposition (acct_10k_top30, taker_1x, Selection)
    lines.append("### Cost Decomposition & Margin Safety (`acct_10k_top30`, Selection, `taker_1x`, `measured`)")
    lines.append("")
    lines.append("| Variant | Price PnL ($) | Funding ($) | Fees ($) | Spread ($) | Slippage ($) | Liq Clr ($) | Total Tx Cost ($) | Avg Gross | Min `Eq/MM` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for vid in VARIANTS:
        r = by_sel[("acct_10k_top30", "taker_1x", vid)]
        tx_tot = r["fees_usdt"] + r["spread_usdt"] + r["slippage_usdt"] + r["liq_clearance_fee_usdt"]
        lines.append(
            f"| `{vid}` | `{fmt_usdt(r['price_pnl_usdt'])}` | `{fmt_usdt(r['funding_income_usdt'])}` | `{r['fees_usdt']:,.2f}` | `{r['spread_usdt']:,.2f}` | "
            f"`{r['slippage_usdt']:,.2f}` | `{r['liq_clearance_fee_usdt']:,.2f}` | `{tx_tot:,.2f}` | `{r['avg_gross_exposure']:.2f}×` | `{_fmt_opt(r['min_eq_over_mm_ratio'], '.2f')}×` |"
        )
    lines.append("")

    # 4. Pre-training Summary
    lines.append("---")
    lines.append("")
    lines.append("## 3. Pre-Training Summary (`2021-01-01 → 2022-10-09 22:00Z`, `21.26 mo`, `1.772 yr`, `measured`)")
    lines.append("")
    lines.append("| Track | Variant | `1×` Mo% | Ann LogG | Net ($) | Net SR | Max DD | `P30` Base / `ρ=1` | Liq / Ruin / Brk | `2×` Mo% / Net ($) / SR | Win% / RealR | `≥+3%/mo`? |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: |")
    for trk in TRACKS:
        tid = trk["track_id"]
        for vid in VARIANTS:
            r1 = by_pre[(tid, "taker_1x", vid)]
            r2 = by_pre[(tid, "taker_2x", vid)]
            ok3 = "YES" if r1["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT else "NO"
            lines.append(
                f"| `{tid}` | `{vid}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | `{fmt_usdt(r1['net_pnl_usdt'])}` | "
                f"`{r1['net_sharpe']:+.2f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']*100:.1f}%` / `{r1['p_dd30_12m_tail_rho1']*100:.1f}%` | "
                f"`{r1['liquidations']} / {r1['ruin']} / {r1['breaker_trips']}` | "
                f"`{r2['monthly_comp_return_pct']:+.2f}%` / `{fmt_usdt(r2['net_pnl_usdt'])}` / `{r2['net_sharpe']:+.2f}` | "
                f"`{r1['win_rate_pct']:.1f}%` / `{_fmt_opt(r1['realized_R_multiple'],'.2f')}` | `{ok3}` |"
            )
    lines.append("")

    # 5. Paired 168h Block-Bootstrap Ablations (R4 - L1, and Variants - P1)
    lines.append("---")
    lines.append("")
    lines.append("## 4. Paired `168h` Circular Block-Bootstrap Diffs (Selection, `taker_1x`, `B = 1,000`, `SEED_P4B_BOOT = 20260451`, `measured`)")
    lines.append("")
    lines.append("### 4.1 Trailing-Stop Ablation at `2×` Leverage: **`R4_e6_lev2x_trail − L1_e6_lev2x_s24`**")
    lines.append("")
    lines.append("| Track | `ΔLogG` | `95% CI (ΔLogG)` | `P(ΔLogG > 0)` | `ΔNSR` | `95% CI (ΔNSR)` | `P(ΔNSR > 0)` | `ΔMaxDD (pp)` |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for trk in TRACKS:
        tid = trk["track_id"]
        d = pd_r4[tid]
        lines.append(
            f"| `{tid}` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']*100:.1f}%` | "
            f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']*100:.1f}%` | `{d['delta_max_dd_pp']:+.2f}` |"
        )
    lines.append("")

    lines.append("### 4.2 Each Variant Minus `P1_e6_base` (`acct_10k_top30` & `acct_100_alt5_nosurv`, `taker_1x`)")
    lines.append("")
    lines.append("| Track | Comparison | `ΔLogG` | `95% CI (ΔLogG)` | `P(ΔLogG > 0)` | `ΔNSR` | `95% CI (ΔNSR)` | `P(ΔNSR > 0)` | `ΔMaxDD (pp)` |")
    lines.append("| --- | --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        for vid in VARIANTS:
            d = pd_p1[tid][vid]
            lines.append(
                f"| `{tid}` | `{vid} − P1` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']*100:.1f}%` | "
                f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']*100:.1f}%` | `{d['delta_max_dd_pp']:+.2f}` |"
            )
    lines.append("")

    # 6. Fixed Infra Costs ($0/$2/$5/$10/$20/mo)
    lines.append("---")
    lines.append("")
    lines.append("## 5. Fixed Infrastructure Cost Impact (`$0 / $2 / $5 / $10 / $20 / month`, `assumed`) — Selection `taker_1x` (`measured`)")
    lines.append("")
    lines.append("| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk in TRACKS:
        tid = trk["track_id"]
        for vid in VARIANTS:
            fc = by_sel[(tid, "taker_1x", vid)]["fixed_cost_scenarios"]
            vals = [f"{fmt_usdt(fc[f'${m}/mo']['net_pnl_usdt'])} ({fmt_pct(fc[f'${m}/mo']['net_return_pct'])})" for m in (0, 2, 5, 10, 20)]
            lines.append(f"| `{tid}` | `{vid}` | {' | '.join(vals)} |")
    lines.append("")

    # 7. Exact Bar A / Bar B Breakdown
    lines.append("---")
    lines.append("")
    lines.append("## 6. Exact Evaluation Bar Breakdown (`acct_10k_top30` & `acct_100_alt5_nosurv`, `measured`)")
    lines.append("")
    lines.append("| Track | Variant | `A1: Sel≥+10%/m` | `A2: NoRuin` | `A3: 2x>0` | `A4: Pre≥+3%/m` | **Bar A** | `B1: LogG>P1` | `B2: NSR>P1` | `B3: P30 b&ρ1<5%` | `B4: NoRuin` | `B5: 2x>0` | **Bar B** |")
    lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        for vid in VARIANTS:
            b = bars[tid][vid]
            tf = lambda x: "Y" if x else "N"
            lines.append(
                f"| `{tid}` | `{vid}` | {tf(b['a1_sel_10pct'])} | {tf(b['a2_no_ruin'])} | {tf(b['a3_2x_pos'])} | {tf(b['a4_pre_3pct'])} | **`{'PASS' if b['bar_a_pass'] else 'FAIL'}`** | "
                f"{tf(b['b1_logg_gt_p1'])} | {tf(b['b2_nsr_gt_p1'])} | {tf(b['b3_pdd30_both_lt5'])} | {tf(b['b4_no_ruin'])} | {tf(b['b5_2x_pos'])} | **`{'PASS' if b['bar_b_pass'] else 'FAIL'}`** |"
            )
    lines.append("")

    # 8. Accounting & Conservation Audit
    max_cons_err = max(r["conservation_err_usdt"] for r in payload["results_selection"] + payload["results_pretrain"])
    lines.append("---")
    lines.append("")
    lines.append("## 7. Integrity & Cost-Conservation Audit (`measured`)")
    lines.append("")
    lines.append(f"- **Max PnL conservation error (`|price + funding - tx_cost - clearance - net_pnl|`):** `{max_cons_err:.2e} USDT` (across all `84` runs).")
    lines.append(f"- **`P1_e6_base` in-memory parity check vs `phase4_results.json`:** max `|ΔNet PnL|` = `{payload['meta']['p1_parity_max_err_usdt']:.6f} USDT`.")
    lines.append(f"- **Pre-existing `trials.parquet` rows:** `{mt['trials_rows_before']}` (`K_nominal = {mt['k_nominal_entering']}`); appended: `{mt['trials_rows_appended']}` (`phase = {mt['phase_tag']}`); total: `{mt['trials_rows_after']}` (`K_nominal = {mt['k_nominal_selection']}`).")
    lines.append(f"- **`phase` tag note:** `trials.parquet` uses `phase = {mt['phase_tag']}` per execution instruction; `notes` preserves `prereg_phase_tag=phase4b_stop_lev` matching locked `phase4b_preregistration.md` Sec 5.")
    lines.append(f"- **Base fee source:** VIP 0 no BNB (`0.0500%` taker, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule)); `MMR` brackets (`sourced`: [FAQ `360033162192`](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192)).")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4B Leverage & R:R Stop Backtest")
    parser.add_argument("--output-dir", type=Path, default=PHASE4B_DIR, help="Output directory for JSON and MD report")
    parser.add_argument("--skip-trials-append", action="store_true", help="Do not append rows to research/trials.parquet")
    args = parser.parse_args()

    t_start = time.time()
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify prereg SHA-256 lock
    print("[1/7] Verifying phase4b_preregistration.md SHA-256 lock...", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"  -> OK: SHA-256 = {prereg_sha}", flush=True)

    # 2. Run & assert ALL 5 synthetic unit tests BEFORE loading real data
    print("[2/7] Running 5 preregistered synthetic unit tests...", flush=True)
    unit_tests = run_unit_tests()
    for k, v in unit_tests.items():
        print(f"  -> {k}: {v['status']}", flush=True)

    # 3. Load unsealed panel data + assert_unsealed()
    print("[3/7] Loading unsealed panel data, alt5_pit_nosurv, R2 features & ATR_24...", flush=True)
    panel, meta = load_panel_data()
    assert_unsealed(int(meta["max_open_time_ms"]))
    assert int(panel.ts_ms.max()) < 1702857600000, "Seal guard failed on panel.ts_ms!"
    ns_mask = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, ns_mask)
    r2_feats = build_r2_features(panel)
    atr24 = build_atr24(panel)
    mmr_arr = compute_symbol_mmr_array(panel.symbols)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    # Build tail-shock market series for Selection & Pre-training
    tail_mask_sel, r_mkt_sel, sig_mkt_sel = build_tail_shock_market(panel, "selection")
    tail_mask_pre, r_mkt_pre, sig_mkt_pre = build_tail_shock_market(panel, "pretrain")

    # 4. Load P1_e6_base reference anchor read-only from phase4_results.json + parity re-sim for paired diffs
    print("[4/7] Loading P1_e6_base reference anchor & verifying in-memory parity...", flush=True)
    p4_data = json.loads(PHASE4_RESULTS_JSON.read_text(encoding="utf-8"))
    p1_ref: dict[tuple[str, str], dict[str, Any]] = {}
    p1_sel_returns: dict[str, np.ndarray] = {}
    p1_parity_max_err = 0.0
    r_1440h_dummy = np.zeros_like(panel.close)
    valid_1440h_dummy = np.zeros_like(panel.valid_336h)
    for r in p4_data["results_primary"]:
        if r["candidate_id"] == "P1_e6_base" and r["cost_regime"] in ("taker_1x", "taker_2x"):
            tid, cr = r["track_id"], r["cost_regime"]
            ann_lg = float(r["net_log_growth_ann"])
            nsr = float(r["net_sharpe"])
            gmax = float((max(nsr, 0.0) ** 2) / 2.0)
            tail_p30 = (
                float(p4_data["stress_tests"]["corr_one"]["P1_e6_base"]["tail_shock_mc"]["p_dd30_12m"])
                if (tid == "acct_10k_top30" and cr == "taker_1x")
                else 0.0
            )
            p1_ref[(tid, cr)] = {
                "track_id": tid,
                "cost_regime": cr,
                "net_pnl_usdt": float(r["net_pnl_usdt"]),
                "net_return_pct": float(r["net_return_pct"]),
                "net_log_growth_ann": ann_lg,
                "monthly_comp_return_pct": float((math.exp(ann_lg / 12.0) - 1.0) * 100.0),
                "net_sharpe": nsr,
                "max_drawdown_pct": float(r["max_drawdown_pct"]),
                "p_dd30_12m": float(r["p_dd30_12m"]),
                "p_dd30_12m_tail_rho1": tail_p30,
                "turnover_rt_per_yr": float(r["turnover_rt_per_yr"]),
                "dsr_k216": float(r["dsr_k216"]),
                "psr_k1": float(r["psr_k1"]),
                "kelly_ceiling_gmax": gmax,
                "kelly_ceiling_monthly_pct": float((math.exp(gmax / 12.0) - 1.0) * 100.0),
            }
    for trk in TRACKS:
        pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        trk_eff = dict(trk)
        if trk_eff["universe"] == "alt5_pit_nosurv":
            trk_eff["universe"] = "alt5_pit"
        r_p1_chk, rr_p1, _ = simulate_p4_portfolio(
            pnl_u, r2_feats, r_1440h_dummy, valid_1440h_dummy,
            "P1_e6_base", trk_eff, "taker_1x", "selection", cov_cache, skip_mc_boot=True
        )
        p1_sel_returns[trk["track_id"]] = rr_p1
        err_p1 = abs(r_p1_chk["net_pnl_usdt"] - p1_ref[(trk["track_id"], "taker_1x")]["net_pnl_usdt"])
        p1_parity_max_err = max(p1_parity_max_err, err_p1)
        assert err_p1 < 0.05, f"P1 parity mismatch on {trk['track_id']}: {err_p1}"
    print(f"  -> OK: P1 parity max |ΔPnL| = {p1_parity_max_err:.6f} USDT", flush=True)

    # 5. Run ALL 7 variants across Pre-training & Selection, 3 tracks, 2 cost regimes (+ taker_3x stress)
    print("[5/7] Running 7 variants x 3 tracks x 2 regimes x 2 slices (84 runs + 7 taker_3x)...", flush=True)
    results_selection: list[dict[str, Any]] = []
    results_pretrain: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for slice_name in ("pretrain", "selection"):
        t_mask, r_mkt, s_mkt = (tail_mask_pre, r_mkt_pre, sig_mkt_pre) if slice_name == "pretrain" else (tail_mask_sel, r_mkt_sel, sig_mkt_sel)
        target_list = results_pretrain if slice_name == "pretrain" else results_selection
        for trk in TRACKS:
            pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
            trk_eff = dict(trk)
            if trk_eff["universe"] == "alt5_pit_nosurv":
                trk_eff["universe"] = "alt5_pit"
            for cr in COST_REGIMES:
                for vid in VARIANTS:
                    r, rr = simulate_phase4b(
                        pnl_u, r2_feats, atr24, mmr_arr, vid, trk_eff, cr, slice_name, cov_cache,
                        mc_tail_shock=True,
                        tail_mask_override=t_mask,
                        r_mkt_override=r_mkt,
                        sigma_mkt_override=s_mkt,
                    )
                    # Restore canonical track universe label in output dict
                    r["universe"] = trk["universe"]
                    target_list.append(r)
                    if slice_name == "selection":
                        sel_returns[(trk["track_id"], cr, vid)] = rr
                    print(
                        f"  [{slice_name:9s} | {trk['track_id']:20s} | {cr:8s} | {vid:18s}] "
                        f"Mo={r['monthly_comp_return_pct']:+6.2f}% Net={r['net_pnl_usdt']:+9.2f} SR={r['net_sharpe']:+5.2f} "
                        f"DD={r['max_drawdown_pct']:5.2f}% P30={r['p_dd30_12m']*100:5.1f}%/{r['p_dd30_12m_tail_rho1']*100:5.1f}% "
                        f"Liq={r['liquidations']} Brk={r['breaker_trips']}",
                        flush=True,
                    )

    # Supplementary taker_3x on acct_10k_top30 Selection (NOT appended to trials.parquet)
    supp_taker_3x: dict[str, Any] = {}
    trk_10k = TRACKS[0]
    for vid in VARIANTS:
        r3, _ = simulate_phase4b(
            panel, r2_feats, atr24, mmr_arr, vid, trk_10k, "taker_3x", "selection", cov_cache, skip_mc_boot=True
        )
        supp_taker_3x[vid] = r3

    # 6. Cumulative DSR(K=258 / K=265), paired block-bootstrap diffs, and Bar A / Bar B verdicts
    print("[6/7] Computing DSR(K=258/265), paired 168h block-bootstrap diffs & Bar A / B verdicts...", flush=True)
    prior_rows = pd.read_parquet(TRIALS_PARQUET).to_dict("records")
    assert len(prior_rows) == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE} rows in trials.parquet, got {len(prior_rows)}"
    sanitized_prior_phases = {"phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1", "phase4_portfolio"}
    prior_sr_hourly = [
        float(row["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for row in prior_rows
        if row["phase"] in sanitized_prior_phases and row["slice"] == "selection" and row["metric_name"] == "net_sharpe"
    ]
    assert len(prior_sr_hourly) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING} prior Selection configs, got {len(prior_sr_hourly)}"

    p4b_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    assert len(p4b_sr_hourly) == K_NOMINAL_NEW, f"Expected {K_NOMINAL_NEW} Phase 4B Selection configs, got {len(p4b_sr_hourly)}"
    all_258_sr = prior_sr_hourly + p4b_sr_hourly
    var_sr_hourly = float(np.var(all_258_sr, ddof=1))

    for r in results_selection:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        d258 = _compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_hourly)
        d265 = _compute_dsr(rr, k_trials=K_NOMINAL_AUDIT_GRID, var_sr_hourly=var_sr_hourly)
        psr1 = _psr_k1(rr)
        r["dsr_k258"] = float(d258["dsr"])
        r["dsr_k265"] = float(d265["dsr"])
        r["psr_k1"] = float(psr1)
        r["sr0_ann_k258"] = float(d258["sr_0_ann"])
        r["ret_skew"] = float(d258["skew"])
        r["ret_excess_kurt"] = float(d258["excess_kurt"])
        r["honesty_status"] = "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k258"] < 0.50 else "PASS_DSR")

    # Paired diffs (R4 - L1, and each variant - P1)
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_selection}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_pretrain}

    r4_minus_l1: dict[str, Any] = {}
    variants_minus_p1: dict[str, dict[str, Any]] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        rr_r4 = sel_returns[(tid, "taker_1x", "R4_e6_lev2x_trail")]
        rr_l1 = sel_returns[(tid, "taker_1x", "L1_e6_lev2x_s24")]
        pd_b = paired_block_boot_p4(
            rr_r4, rr_l1, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
            seed=SEED_P4B_BOOT + (hash_id_to_int(f"{tid}|R4-L1") % 1000)
        )
        r4_r = by_sel[(tid, "taker_1x", "R4_e6_lev2x_trail")]
        l1_r = by_sel[(tid, "taker_1x", "L1_e6_lev2x_s24")]
        r4_minus_l1[tid] = {
            "delta_logg": float(r4_r["ann_log_growth"] - l1_r["ann_log_growth"]),
            "delta_nsr": float(r4_r["net_sharpe"] - l1_r["net_sharpe"]),
            "delta_max_dd_pp": float(r4_r["max_drawdown_pct"] - l1_r["max_drawdown_pct"]),
            **pd_b,
        }
        variants_minus_p1[tid] = {}
        rr_p1 = p1_sel_returns[tid]
        p1_r = p1_ref[(tid, "taker_1x")]
        for vid in VARIANTS:
            rr_v = sel_returns[(tid, "taker_1x", vid)]
            rv = by_sel[(tid, "taker_1x", vid)]
            pd_v = paired_block_boot_p4(
                rr_v, rr_p1, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                seed=SEED_P4B_BOOT + (hash_id_to_int(f"{tid}|{vid}-P1") % 1000)
            )
            variants_minus_p1[tid][vid] = {
                "delta_logg": float(rv["ann_log_growth"] - p1_r["net_log_growth_ann"]),
                "delta_nsr": float(rv["net_sharpe"] - p1_r["net_sharpe"]),
                "delta_max_dd_pp": float(rv["max_drawdown_pct"] - p1_r["max_drawdown_pct"]),
                **pd_v,
            }

    # Evaluation Bars A & B
    evaluation_bars: dict[str, dict[str, Any]] = {}
    for tid in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5_nosurv"):
        evaluation_bars[tid] = {}
        p1_r = p1_ref[(tid, "taker_1x")]
        for vid in VARIANTS:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            rp1 = by_pre[(tid, "taker_1x", vid)]
            a1 = bool(r1["monthly_comp_return_pct"] >= BAR_A_SEL_MONTHLY_PCT)
            a2 = bool((not r1["ruin"]) and r1["liquidations"] == 0)
            a3 = bool(r2["ann_log_growth"] > 0.0)
            a4 = bool(rp1["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT)
            b1 = bool(r1["ann_log_growth"] > p1_r["net_log_growth_ann"])
            b2 = bool(r1["net_sharpe"] > p1_r["net_sharpe"])
            b3 = bool(r1["p_dd30_12m"] < BAR_B_MAX_P_DD30 and r1["p_dd30_12m_tail_rho1"] < BAR_B_MAX_P_DD30)
            b4 = bool((not r1["ruin"]) and r1["liquidations"] == 0)
            b5 = bool(r2["ann_log_growth"] > 0.0)
            evaluation_bars[tid][vid] = {
                "a1_sel_10pct": a1,
                "a2_no_ruin": a2,
                "a3_2x_pos": a3,
                "a4_pre_3pct": a4,
                "bar_a_pass": bool(a1 and a2 and a3 and a4),
                "b1_logg_gt_p1": b1,
                "b2_nsr_gt_p1": b2,
                "b3_pdd30_both_lt5": b3,
                "b4_no_ruin": b4,
                "b5_2x_pos": b5,
                "bar_b_pass": bool(b1 and b2 and b3 and b4 and b5),
            }

    # 7. Write JSON, Markdown Report & Append +378 rows to trials.parquet
    print("[7/7] Writing phase4b_results.json, phase4b_report.md & appending trials.parquet...", flush=True)
    phase_tag = "phase4b_leverage_rr"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows_to_append: list[dict[str, Any]] = []
    trial_num = EXPECTED_TRIALS_BEFORE
    metric_order = (
        "net_log_growth_ann",
        "net_sharpe",
        "gross_sharpe",
        "net_pnl_usdt",
        "max_drawdown_pct",
        "p_dd30_12m",
        "turnover_rt_per_yr",
        "avg_cost_bps_rt",
        "dsr_running",
    )
    for r in results_selection:
        notes_str = (
            f"phase={phase_tag};prereg_phase_tag=phase4b_stop_lev;cost_regime={r['cost_regime']};"
            f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit={K_NOMINAL_AUDIT_GRID};"
            f"dsr_k265={r['dsr_k265']:.4f};psr_k1={r['psr_k1']:.4f};"
            f"monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
            f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
            f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f}"
        )
        m_vals = {
            "net_log_growth_ann": (r["ann_log_growth"], "", ""),
            "net_sharpe": (r["net_sharpe"], f"{r['net_sharpe_ci_low']:.4f}", f"{r['net_sharpe_ci_high']:.4f}"),
            "gross_sharpe": (r["gross_sharpe"], "", ""),
            "net_pnl_usdt": (r["net_pnl_usdt"], "", ""),
            "max_drawdown_pct": (r["max_drawdown_pct"], "", ""),
            "p_dd30_12m": (r["p_dd30_12m"], "", ""),
            "turnover_rt_per_yr": (r["turnover_rt_per_yr"], "", ""),
            "avg_cost_bps_rt": (r["avg_cost_bps_rt"], "", ""),
            "dsr_running": (r["dsr_k258"], "", ""),
        }
        for mn in metric_order:
            trial_num += 1
            mv, cil, cih = m_vals[mn]
            rows_to_append.append({
                "trial_id": f"P4B-{trial_num:04d}",
                "phase": phase_tag,
                "date_utc": date_str,
                "author": "portfolio_execution",
                "variant_name": f"{r['variant_id']}|{r['cost_regime']}",
                "universe": r["universe"],
                "account_size_usdt": int(round(r["account_size_usdt"])),
                "slice": "selection",
                "metric_name": mn,
                "metric_value": f"{float(mv):.6f}",
                "ci_low": cil,
                "ci_high": cih,
                "status": r["honesty_status"],
                "notes": notes_str,
                "code_ref": "research/phase4b/run_phase4b_leverage_rr.py",
            })

    assert len(rows_to_append) == EXPECTED_ROWS_APPEND, f"Expected {EXPECTED_ROWS_APPEND} rows, got {len(rows_to_append)}"
    trials_after = EXPECTED_TRIALS_BEFORE if args.skip_trials_append else (EXPECTED_TRIALS_BEFORE + len(rows_to_append))

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(time.time() - t_start),
        "prereg_sha256": prereg_sha,
        "seeds": {"SEED_P4B_BOOT": SEED_P4B_BOOT, "SEED_P4B_MC_DD": SEED_P4B_MC_DD},
        "meta": {
            "max_open_time_ms": int(meta["max_open_time_ms"]),
            "max_open_time_utc": meta["max_open_time_utc"],
            "sealed_cutoff_ms": int(meta["sealed_cutoff_ms"]),
            "p1_parity_max_err_usdt": p1_parity_max_err,
            "tail_bars_selection_pct": float(np.mean(tail_mask_sel) * 100.0),
            "tail_bars_pretrain_pct": float(np.mean(tail_mask_pre) * 100.0),
        },
        "unit_tests": unit_tests,
        "p1_reference": {f"{k[0]}|{k[1]}": v for k, v in p1_ref.items()},
        "multiple_testing": {
            "phase_tag": phase_tag,
            "prereg_phase_tag": "phase4b_stop_lev",
            "k_nominal_entering": K_NOMINAL_ENTERING,
            "k_nominal_new": K_NOMINAL_NEW,
            "k_nominal_selection": K_NOMINAL_EXITING,
            "k_nominal_audit_grid": K_NOMINAL_AUDIT_GRID,
            "var_sr_hourly": var_sr_hourly,
            "trials_rows_before": EXPECTED_TRIALS_BEFORE,
            "trials_rows_appended": 0 if args.skip_trials_append else len(rows_to_append),
            "trials_rows_after": trials_after,
        },
        "paired_diffs": {
            "r4_minus_l1": r4_minus_l1,
            "variants_minus_p1": variants_minus_p1,
        },
        "evaluation_bars": evaluation_bars,
        "supp_taker_3x": supp_taker_3x,
        "results_selection": results_selection,
        "results_pretrain": results_pretrain,
    }

    json_path = out_dir / "phase4b_results.json"
    rep_path = out_dir / "phase4b_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Convert p1_ref keys back to tuple strictly for write_report
    payload_for_md = dict(payload)
    payload_for_md["p1_reference"] = p1_ref
    write_report(payload_for_md, rep_path)

    if not args.skip_trials_append:
        cur_n = count_trials_rows(TRIALS_PARQUET)
        assert cur_n == EXPECTED_TRIALS_BEFORE, f"Refusing append: expected {EXPECTED_TRIALS_BEFORE} rows, got {cur_n}"
        append_trials_rows(rows_to_append, TRIALS_PARQUET)
        after_n = count_trials_rows(TRIALS_PARQUET)
        assert after_n == EXPECTED_TRIALS_BEFORE + EXPECTED_ROWS_APPEND, f"Post-append mismatch: {after_n}"
        print(f"  -> Appended {EXPECTED_ROWS_APPEND} rows to {TRIALS_PARQUET} (total data rows now {after_n})", flush=True)
    else:
        print("  -> --skip-trials-append set; trials.parquet untouched.", flush=True)

    print(f"DONE in {time.time() - t_start:.1f}s.", flush=True)
    print(f"  JSON:   {json_path}", flush=True)
    print(f"  Report: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
