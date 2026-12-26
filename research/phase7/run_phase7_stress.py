"""Phase 7 — Locked Step 4 Stress & Concentration Suite (Pure Diagnostics).

Implements ``research/phase7/phase7_preregistration.md`` Sec 5.2 & 5.3:
  - Programmatically selects top blind-OOS M5/M6* models at 1x, 2x, 5x by Selection
    ``acct_10k_top30 taker_1x ann_log_growth`` (excluding POST_HOC_ABLATION_BENCHMARK S1).
  - Also evaluates reference anchors: P1_e6_base (1x), N4_btcspill_s12 (1x),
    N4_btcspill_lev5x_s60 (5x), S1_e6btc_s12 (1x, POST_HOC_ABLATION_BENCHMARK),
    and S1_e6btc_lev5x_s60 (5x, POST_HOC_ABLATION_BENCHMARK).
  - Runs ALL 7 mandatory stress & concentration checks across BOTH
    ``acct_10k_top30`` ($10,000) and ``acct_100_alt5_nosurv`` ($100) on Selection:
      1. taker_2x and taker_3x (m = 2.0, 3.0)
      2. Break-even cost multiplier m* where Selection ann_log_growth(m*) == 0.0
         (bisection on [0.5, 10.0], tol = 0.02)
      3. +1h execution delay (rebalance executes at t+1 using signal observed at t)
      4. -30% 1h flash crash + -25% daily breaker verification at peak-gross-exposure
         hour in Selection (primary: adverse -30% gap long/short; secondary: uniform -30% drop)
      5. rho = 1.0 tail-shock 10,000-path MC P(DD >= 30%, 12m) (SEED_P7_MC_DD = 20260712)
      6. 6h and 24h execution downtime (rebalance delayed +6h / +24h; hourly MTM/liq active)
      7. Concentration ablations: ex-SOLUSDT, ex-2023-01, ex-2023-03

CRITICAL CONSTRAINTS:
  - Pure diagnostics only: DOES NOT modify or append to ``research/trials.parquet``.
  - Enforces ``assert_unsealed(panel.ts_ms, "phase7_stress")`` and zero OI.
  - Verifies ``phase7_preregistration.md`` SHA-256 lock at runtime.
  - No live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.engine.backtest import BacktestEngine, build_signal_model
from trade.engine.metrics import compute_performance_summary
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import compute_exit_cost_components
from trade.risk.margin import check_cross_margin_liquidation, symbol_mmr
from trade.signals.base import SignalModel
from trade.signals.daily_mtf import DailyMTFSignal

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_MC_PATHS,
    TRIALS_PARQUET,
    hash_id_to_int,
)
from research.phase4.run_phase4_portfolio import mc_dd_diagnostics
from research.phase4b.run_phase4b_leverage_rr import build_tail_shock_market
from research.pipeline.artifacts import count_trials_rows

# ---------------------------------------------------------------------------
# Phase 7 Locked Stress Constants
# ---------------------------------------------------------------------------

PHASE7_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE7_DIR / "phase7_preregistration.md"
PREREG_SHA_PATH = PHASE7_DIR / "phase7_preregistration.sha256"
PHASE7_RESULTS_JSON = PHASE7_DIR / "phase7_results.json"
SIGNALS_NPZ = PHASE7_DIR / "checkpoints" / "signals_phase7.npz"
OUT_JSON = PHASE7_DIR / "phase7_stress_results.json"
OUT_MD = PHASE7_DIR / "phase7_stress_report.md"

SEED_P7_MC_DD: int = 20260712
DAILY_BREAKER_FRAC: float = 0.25
M_STAR_LO: float = 0.5
M_STAR_HI: float = 10.0
M_STAR_TOL: float = 0.02
FLASH_CRASH_FRAC: float = 0.30
EXCLUDED_SYMBOL: str = "SOLUSDT"
EXCLUDED_MONTHS: tuple[str, ...] = ("2023-01", "2023-03")

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)

# Gate P7-1X thresholds (phase7_preregistration.md Sec 5.3)
P1_SEL_LOGG_ANCHOR: float = 0.1524
P1_SEL_NSR_ANCHOR: float = 1.1590
P1_PRE_LOGG_ANCHOR: float = 0.1349
P30_MAX_LIMIT: float = 0.05


def verify_prereg_lock() -> str:
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 7 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def assert_zero_oi_panel(panel: MarketPanel) -> None:
    oi_hits = [f.name for f in dataclasses.fields(panel) if "oi" in f.name.lower() or "open_interest" in f.name.lower()]
    if oi_hits:
        raise RuntimeError(f"Zero-OI invariant violated: {oi_hits}")


def ts_to_iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()


def select_models_to_stress(p7_data: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Select top blind-OOS M5/M6* at 1x/2x/5x + locked reference anchors."""
    sel_10k = [
        r for r in p7_data["results_selection"]
        if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    ]
    top_blind: dict[str, str] = {}
    top_blind_rows: dict[str, dict[str, Any]] = {}
    for mode in ("1x", "2x", "5x"):
        cands = [
            r for r in sel_10k
            if r["mode"] == mode
            and r["role"] == "BLIND_OOS_CANDIDATE"
            and r["model"] in ("M5", "M6a", "M6b", "M6c")
        ]
        if not cands:
            raise RuntimeError(f"No blind-OOS candidate found for mode {mode}")
        best = max(cands, key=lambda x: float(x["ann_log_growth"]))
        top_blind[mode] = str(best["variant_id"])
        top_blind_rows[mode] = best

    pre_10k_map = {
        r["variant_id"]: r
        for r in p7_data["results_pretrain"]
        if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    }
    sel_map_by_track: dict[tuple[str, str], dict[str, Any]] = {
        (r["variant_id"], r["track_id"]): r
        for r in p7_data["results_selection"]
        if r["cost_regime"] == "taker_1x"
    }

    def _entry_from_p7(vid: str, preset_fallback: str | None = None, is_top_blind: bool = False) -> dict[str, Any]:
        row = sel_map_by_track[(vid, "acct_10k_top30")]
        pre_row = pre_10k_map.get(vid)
        model_key = str(row["model"])
        fam_map = {
            "S1": "s1_e6_btc",
            "M5": "m5_lin8",
            "M6a": "m6a_dmtf",
            "M6b": "m6b_dmtf",
            "M6c": "m6c_dmtf",
        }
        return {
            "variant_id": vid,
            "model": model_key,
            "mode": str(row["mode"]),
            "role": str(row["role"]),
            "sample_caveat": str(row["sample_caveat"]),
            "is_top_blind": is_top_blind,
            "preset_name": preset_fallback,
            "signal_family": fam_map[model_key],
            "sigma_target": float(row["sigma_target"]),
            "g_max": float(row["g_max"]),
            "pretrain_10k_logg": float(pre_row["ann_log_growth"]) if pre_row is not None else None,
            "pretrain_caveat": str(pre_row["sample_caveat"]) if pre_row is not None else None,
            "p7_sel_10k_logg": float(row["ann_log_growth"]),
            "p7_sel_10k_p30_base": float(row["p_dd30_12m"]),
            "p7_sel_10k_p30_tail": float(row["p_dd30_12m_tail_rho1"]),
            "p7_sel_100_p30_base": float(sel_map_by_track[(vid, "acct_100_alt5_nosurv")]["p_dd30_12m"]),
            "p7_sel_100_p30_tail": float(sel_map_by_track[(vid, "acct_100_alt5_nosurv")]["p_dd30_12m_tail_rho1"]),
        }

    # Build ordered stress panel: top blind-OOS (1x, 2x, 5x) + locked reference anchors
    models: list[dict[str, Any]] = [
        _entry_from_p7(top_blind["1x"], is_top_blind=True),
        _entry_from_p7(top_blind["2x"], is_top_blind=True),
        _entry_from_p7(top_blind["5x"], is_top_blind=True),
        {
            "variant_id": "P1_e6_base",
            "model": "E6",
            "mode": "1x",
            "role": "REFERENCE_ANCHOR",
            "sample_caveat": "OOS_BLIND",
            "is_top_blind": False,
            "preset_name": "p1_e6",
            "signal_family": "e6",
            "sigma_target": 0.12,
            "g_max": 1.0,
            "pretrain_10k_logg": P1_PRE_LOGG_ANCHOR,
            "pretrain_caveat": "OOS_BLIND",
            "p7_sel_10k_logg": None,
            "p7_sel_10k_p30_base": None,
            "p7_sel_10k_p30_tail": None,
            "p7_sel_100_p30_base": None,
            "p7_sel_100_p30_tail": None,
        },
        {
            "variant_id": "N4_btcspill_s12",
            "model": "N4",
            "mode": "1x",
            "role": "REFERENCE_ANCHOR",
            "sample_caveat": "OOS_BLIND",
            "is_top_blind": False,
            "preset_name": "n4_btcspill",
            "signal_family": "n4_btcspill",
            "sigma_target": 0.12,
            "g_max": 1.0,
            "pretrain_10k_logg": None,
            "pretrain_caveat": None,
            "p7_sel_10k_logg": None,
            "p7_sel_10k_p30_base": None,
            "p7_sel_10k_p30_tail": None,
            "p7_sel_100_p30_base": None,
            "p7_sel_100_p30_tail": None,
        },
        {
            "variant_id": "N4_btcspill_lev5x_s60",
            "model": "N4",
            "mode": "5x",
            "role": "REFERENCE_ANCHOR",
            "sample_caveat": "OOS_BLIND",
            "is_top_blind": False,
            "preset_name": "n4_btcspill_5x",
            "signal_family": "n4_btcspill",
            "sigma_target": 0.60,
            "g_max": 5.0,
            "pretrain_10k_logg": None,
            "pretrain_caveat": None,
            "p7_sel_10k_logg": None,
            "p7_sel_10k_p30_base": None,
            "p7_sel_10k_p30_tail": None,
            "p7_sel_100_p30_base": None,
            "p7_sel_100_p30_tail": None,
        },
        _entry_from_p7("S1_e6btc_s12", preset_fallback="s1_e6_btc", is_top_blind=False),
        _entry_from_p7("S1_e6btc_lev5x_s60", preset_fallback="s1_e6_btc_5x", is_top_blind=False),
    ]
    return models, top_blind


def build_model_and_cfg(spec: dict[str, Any], npz_data: dict[str, np.ndarray]) -> tuple[StrategyConfig, SignalModel]:
    """Instantiate exact StrategyConfig & SignalModel matching Phase 7 / src/trade."""
    vid = spec["variant_id"]
    mk = spec["model"]
    if spec["preset_name"] is not None:
        scfg = get_strategy_preset(spec["preset_name"])
        smod = build_signal_model(scfg)
        return scfg, smod

    scfg = StrategyConfig(
        name=vid,
        signal_family=spec["signal_family"],
        sigma_target=spec["sigma_target"],
        g_max=spec["g_max"],
        checkpoint_path=SIGNALS_NPZ if mk in ("M5", "M6a", "M6b", "M6c") else None,
    )
    key_map = {
        "M5": "sig_M5",
        "M6a": "sig_M6a",
        "M6b": "sig_M6b",
        "M6c": "sig_M6c",
    }
    if mk in key_map:
        smod: SignalModel = DailyMTFSignal(
            name=spec["signal_family"],
            precomputed_daily=npz_data[key_map[mk]],
            day_ts_ms=npz_data["day_ts_ms"],
        )
    else:
        smod = build_signal_model(scfg)
    return scfg, smod


def make_ex_symbol_panel(panel: MarketPanel, exclude_symbol: str) -> tuple[MarketPanel, dict[str, int]]:
    """Return shallow copy of MarketPanel with ``exclude_symbol`` excluded from trading universes."""
    sym_idx = panel.sym_to_idx[exclude_symbol]
    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    stats = {
        "sym_idx": int(sym_idx),
        "sel_top30_hours_removed": int(np.sum(panel.in_top30[s_idx : e_idx + 1, sym_idx])),
        "sel_alt5_hours_removed": int(np.sum(panel.in_alt5[s_idx : e_idx + 1, sym_idx])),
    }
    in_t30 = panel.in_top30.copy()
    in_a5 = panel.in_alt5.copy()
    ch_t30 = panel.can_hold_next_top30.copy()
    ch_a5 = panel.can_hold_next_alt5.copy()
    in_t30[:, sym_idx] = False
    in_a5[:, sym_idx] = False
    ch_t30[:, sym_idx] = False
    ch_a5[:, sym_idx] = False
    masked_panel = dataclasses.replace(
        panel,
        in_top30=in_t30,
        in_alt5=in_a5,
        can_hold_next_top30=ch_t30,
        can_hold_next_alt5=ch_a5,
    )
    return masked_panel, stats


def simulate_stress(
    panel: MarketPanel,
    cfg: BacktestConfig,
    sig_model: SignalModel,
    *,
    cost_mult: float | None = None,
    delay_h: int = 0,
    shock_spec: dict[str, Any] | None = None,
    record_w_pre: bool = False,
    track_peak_gross: bool = False,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Exact mirror of ``src/trade/engine/backtest.py:BacktestEngine.run`` with stress hooks.

    When ``cost_mult=None``, ``delay_h=0``, ``shock_spec=None``, matches ``BacktestEngine.run``
    bit-for-bit (asserted at runtime).
    """
    is_top30 = cfg.account.universe == "top30_pit"
    univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
    can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5

    if cfg.slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    elif cfg.slice_name == "selection":
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    else:
        raise ValueError(f"Unsupported slice_name: {cfg.slice_name!r}")

    t_steps = e_idx - s_idx + 1
    n_sym = len(panel.symbols)
    mmr_arr = np.array(
        [symbol_mmr(s, cfg.risk.mmr_btc_eth, cfg.risk.mmr_alt) for s in panel.symbols],
        dtype=np.float64,
    )
    breaker = DailyLossBreaker(
        limit_frac=cfg.risk.daily_loss_breaker_frac,
        manual_reset_required=cfg.risk.manual_reset_required,
    )
    if cov_cache is None:
        cov_cache = {}

    equity_start = float(cfg.account.account_size_usdt)
    equity = equity_start
    qty_exec = np.zeros(n_sym, dtype=np.float64)
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)

    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start
    hourly_net_r = np.zeros(t_steps, dtype=np.float64)
    hourly_gross_r = np.zeros(t_steps, dtype=np.float64)

    tot_price_pnl = 0.0
    tot_funding = 0.0
    tot_fee = 0.0
    tot_spr = 0.0
    tot_slp = 0.0
    tot_traded_not = 0.0
    tot_abs_dw = 0.0
    n_trades = 0
    n_rejected = 0
    liquidations = 0
    breaker_trips = 0
    ruin = False
    max_gross_trade = 0.0
    max_gross_hourly = 0.0
    sum_gross_hourly = 0.0
    min_eq_over_mm = float("inf")

    cost_m = float(cfg.cost.cost_mult if cost_mult is None else cost_mult)
    taker_fee = float(cfg.cost.taker_fee)
    k_vol = float(cfg.cost.k_vol_slip)
    sigma_tgt = float(cfg.strategy.sigma_target)
    g_max = float(cfg.strategy.g_max)
    lam_cov = float(cfg.strategy.lambda_cov)
    kappa_b = float(cfg.strategy.kappa_b)

    w_pre_list: list[tuple[np.ndarray, np.ndarray]] | None = (
        [(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)) for _ in range(t_steps)]
        if record_w_pre
        else None
    )
    peak_info: dict[str, Any] = {
        "step_i": -1,
        "bar_t": -1,
        "ts_ms": -1,
        "gross_ratio": -1.0,
        "net_ratio": 0.0,
        "n_held": 0,
    }
    pending_exec: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    # Shock state
    shock_bar_t = int(shock_spec["bar_t"]) if shock_spec is not None else -1
    shock_kind = str(shock_spec["kind"]) if shock_spec is not None else ""
    shock_frac = float(shock_spec["frac"]) if shock_spec is not None else 0.0
    shock_active = False
    px_mult = np.ones(n_sym, dtype=np.float64)
    shock_report: dict[str, Any] = {}

    def _scaled_px(arr_2d: np.ndarray, t_bar: int) -> np.ndarray:
        row = arr_2d[t_bar]
        return row * px_mult if shock_active else row

    def _compute_target_order(t_obs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute strictly causal target weights & buffers at observation bar ``t_obs``."""
        u_mask = (
            univ_mask_all[t_obs]
            & panel.present[t_obs]
            & np.isfinite(panel.p_fill[t_obs])
            & (panel.p_fill[t_obs] > 0.0)
        )
        u_idxs = np.flatnonzero(u_mask)
        sig_out = sig_model.signal_at(panel, t_obs, u_idxs, can_hold_all)
        e_idxs = sig_out.idxs
        tgt_w_full = np.zeros(n_sym, dtype=np.float64)
        delta_full = np.zeros(n_sym, dtype=np.float64)
        if len(e_idxs) > 0:
            key = (t_obs, tuple(int(x) for x in e_idxs))
            cov_ann = cov_cache.get(key)
            if cov_ann is None:
                w0 = max(0, t_obs - 719)
                cov_ann = estimate_shrunk_covariance_ann(
                    panel.r_1h[w0 : t_obs + 1, e_idxs],
                    lambda_cov=lam_cov,
                    sigma_ann_floor=cfg.strategy.sigma_ann_floor,
                )
                cov_cache[key] = cov_ann
            w_tgt = vol_norm_weights(sig_out.signals, sig_out.sigma_ann, cov_ann, sigma_tgt, g_max)
            c_1x = np.array(
                [
                    compute_exit_cost_components(
                        float(panel.tier_half_spread_bps[t_obs, int(g)]),
                        float(panel.tier_base_slip_bps[t_obs, int(g)]),
                        float(panel.sigma_720[t_obs, int(g)]),
                        cost_mult=1.0,
                        stressed_stop=False,
                        taker_fee=taker_fee,
                        k_vol_slip=k_vol,
                    )[0]
                    for g in e_idxs
                ],
                dtype=np.float64,
            )
            delta = compute_no_trade_buffer(w_tgt, 2.0 * c_1x, sigma_tgt, kappa_b=kappa_b)
            tgt_w_full[e_idxs] = w_tgt
            delta_full[e_idxs] = delta
        # Return copy of e_idxs so downstream can tell active universe
        return e_idxs, tgt_w_full, delta_full, np.array([t_obs], dtype=np.int64)

    def _liquidate_all(mark_px: np.ndarray, eq_adv: float, eq_before_liq: float) -> None:
        nonlocal equity, ruin, liquidations, tot_price_pnl, tot_slp, tot_traded_not, tot_abs_dw, n_trades
        held = np.flatnonzero(qty_exec != 0.0)
        gross_m = float(np.sum(np.abs(qty_exec[held]) * mark_px[held]))
        liq_fee = gross_m * float(cfg.risk.liq_clearance_fee)
        tot_price_pnl += eq_adv - eq_before_liq
        tot_slp += liq_fee
        tot_traded_not += gross_m
        if eq_before_liq > 0.0:
            tot_abs_dw += gross_m / eq_before_liq
        n_trades += len(held)
        equity = max(eq_adv - liq_fee, 0.0)
        qty_exec.fill(0.0)
        liquidations += 1
        ruin = True

    for step_i in range(t_steps):
        t = s_idx + step_i
        eq_before = equity
        if ruin or eq_before <= 0.0:
            eq_curve[step_i + 1] = eq_before
            continue

        # Record pre-bar portfolio state for rho=1.0 tail-shock MC & peak-gross locator
        held_pre = np.flatnonzero(qty_exec != 0.0)
        if step_i > 0 and len(held_pre) > 0 and eq_before > 0.0:
            if w_pre_list is not None:
                w_pre = (qty_exec[held_pre] * last_fill_px[held_pre]) / eq_before
                w_pre_list[step_i] = (held_pre.copy(), w_pre)
            if track_peak_gross:
                not_pre = qty_exec[held_pre] * last_fill_px[held_pre]
                g_pre = float(np.sum(np.abs(not_pre))) / eq_before
                if g_pre > peak_info["gross_ratio"]:
                    peak_info = {
                        "step_i": int(step_i),
                        "bar_t": int(t),
                        "ts_ms": int(panel.ts_ms[t]),
                        "gross_ratio": float(g_pre),
                        "net_ratio": float(np.sum(not_pre) / eq_before),
                        "n_held": int(len(held_pre)),
                    }

        # Activate deterministic -30% flash crash at shock_bar_t
        is_shock_bar = (shock_spec is not None) and (t == shock_bar_t)
        if is_shock_bar:
            shock_active = True
            px_mult.fill(1.0)
            p_raw = panel.p_fill[t]
            if shock_kind == "uniform":
                px_mult[:] = 1.0 - shock_frac
            elif shock_kind == "adverse":
                for g_np in held_pre:
                    g = int(g_np)
                    target_mult = (1.0 - shock_frac) if qty_exec[g] > 0.0 else (1.0 + shock_frac)
                    if math.isfinite(last_fill_px[g]) and last_fill_px[g] > 0.0 and math.isfinite(p_raw[g]) and p_raw[g] > 0.0:
                        px_mult[g] = (last_fill_px[g] * target_mult) / float(p_raw[g])
                    else:
                        px_mult[g] = target_mult
            else:
                raise ValueError(f"Unknown shock_kind: {shock_kind!r}")

            pre_not_arr = qty_exec[held_pre] * last_fill_px[held_pre] if len(held_pre) > 0 else np.empty(0)
            shock_report = {
                "shock_kind": shock_kind,
                "shock_frac": shock_frac,
                "shock_bar_t": int(t),
                "shock_step_i": int(step_i),
                "shock_ts_ms": int(panel.ts_ms[t]),
                "shock_ts_utc": ts_to_iso_utc(int(panel.ts_ms[t])),
                "n_held_pre_shock": int(len(held_pre)),
                "pre_shock_gross_ratio": float(np.sum(np.abs(pre_not_arr)) / eq_before) if len(held_pre) > 0 else 0.0,
                "pre_shock_net_ratio": float(np.sum(pre_not_arr) / eq_before) if len(held_pre) > 0 else 0.0,
                "eq_before_shock_usdt": float(eq_before),
                "min_eq_mm_at_shock": None,
                "liquidated_at_shock": False,
                "breaker_tripped_at_shock": False,
                "post_shock_equity_usdt": float(eq_before),
                "shock_loss_pct": 0.0,
            }

        p_t = _scaled_px(panel.p_fill, t)
        low_t = _scaled_px(panel.low, t)
        high_t = _scaled_px(panel.high, t)
        ohlc4_t = _scaled_px(panel.ohlc4, t)
        mc_t = _scaled_px(panel.mark_close, t)

        # 1. Intra-bar worst-case cross-margin liquidation check (longs at low_t, shorts at high_t)
        if step_i > 0:
            held_liq = np.flatnonzero(qty_exec != 0.0)
            if len(held_liq) > 0:
                cont = panel.next_bar_contiguous_same_epoch[t - 1, held_liq]
                h_adv = held_liq[cont]
                if len(h_adv) > 0:
                    adv_px = np.where(qty_exec[h_adv] > 0.0, low_t[h_adv], high_t[h_adv])
                    if is_shock_bar:
                        # Guarantee full instantaneous gap extreme relative to last_fill_px
                        gap_px = np.where(
                            qty_exec[h_adv] > 0.0,
                            last_fill_px[h_adv] * (1.0 - shock_frac),
                            last_fill_px[h_adv] * (
                                (1.0 + shock_frac) if shock_kind == "adverse" else (1.0 - shock_frac)
                            ),
                        )
                        adv_px = np.where(qty_exec[h_adv] > 0.0, np.minimum(adv_px, gap_px), np.maximum(adv_px, gap_px))
                    ok_adv = np.isfinite(adv_px) & (adv_px > 0.0)
                    if np.any(ok_adv):
                        h_chk = h_adv[ok_adv]
                        full_adv = last_fill_px.copy()
                        full_adv[h_chk] = adv_px[ok_adv]
                        q_tmp = np.zeros(n_sym, dtype=np.float64)
                        q_tmp[h_chk] = qty_exec[h_chk]
                        is_liq, eq_adv, mm_adv, _ = check_cross_margin_liquidation(
                            q_tmp, last_fill_px, full_adv, eq_before, mmr_arr
                        )
                        if mm_adv > 0.0:
                            ratio_adv = eq_adv / mm_adv
                            min_eq_over_mm = min(min_eq_over_mm, ratio_adv)
                            if is_shock_bar:
                                shock_report["min_eq_mm_at_shock"] = float(ratio_adv)
                        if is_liq:
                            _liquidate_all(full_adv, eq_adv, eq_before)
                            if is_shock_bar:
                                shock_report["liquidated_at_shock"] = True
                                shock_report["post_shock_equity_usdt"] = float(equity)
                                shock_report["shock_loss_pct"] = float((equity - eq_before) / eq_before * 100.0)
                            eq_curve[step_i + 1] = equity
                            hourly_net_r[step_i] = (equity - eq_before) / eq_before
                            hourly_gross_r[step_i] = (eq_adv - eq_before) / eq_before
                            continue

        # 2. Mark-to-market price PnL & funding over (t-1 -> t)
        bar_price_pnl = 0.0
        bar_funding_drag = 0.0
        held_idxs = np.flatnonzero(qty_exec != 0.0)
        if step_i > 0 and len(held_idxs) > 0:
            for g_np in held_idxs:
                g = int(g_np)
                px_now = float(p_t[g])
                if not (math.isfinite(px_now) and px_now > 0.0):
                    px_now = float(ohlc4_t[g])
                if not (math.isfinite(px_now) and px_now > 0.0):
                    px_now = float(last_fill_px[g])
                if math.isfinite(last_fill_px[g]) and last_fill_px[g] > 0.0:
                    bar_price_pnl += qty_exec[g] * (px_now - last_fill_px[g])
                if panel.funding_settles[t, g]:
                    fr = float(panel.funding_event_rate[t, g])
                    mc = float(mc_t[g])
                    ref = mc if (math.isfinite(mc) and mc > 0.0) else px_now
                    if math.isfinite(fr) and math.isfinite(ref) and ref > 0.0:
                        bar_funding_drag += qty_exec[g] * ref * fr

        equity = eq_before + bar_price_pnl - bar_funding_drag
        tot_price_pnl += bar_price_pnl
        tot_funding -= bar_funding_drag

        # 3. Close-mark liquidation check
        if step_i > 0 and len(held_idxs) > 0:
            full_mk = np.where(np.isfinite(p_t) & (p_t > 0.0), p_t, last_fill_px)
            is_liq_c, _, mm_c, _ = check_cross_margin_liquidation(
                qty_exec, full_mk, full_mk, equity, mmr_arr
            )
            if mm_c > 0.0:
                ratio_c = equity / mm_c
                min_eq_over_mm = min(min_eq_over_mm, ratio_c)
                if is_shock_bar:
                    prev_m = shock_report["min_eq_mm_at_shock"]
                    shock_report["min_eq_mm_at_shock"] = float(ratio_c if prev_m is None else min(prev_m, ratio_c))
            if is_liq_c:
                _liquidate_all(full_mk, equity, equity)
                if is_shock_bar:
                    shock_report["liquidated_at_shock"] = True
                    shock_report["post_shock_equity_usdt"] = float(equity)
                    shock_report["shock_loss_pct"] = float((equity - eq_before) / eq_before * 100.0)
                eq_curve[step_i + 1] = equity
                hourly_net_r[step_i] = (equity - eq_before) / eq_before
                hourly_gross_r[step_i] = bar_price_pnl / eq_before
                continue

        # 4. External 25% UTC daily-loss circuit breaker
        prev_halted = breaker.halted_today
        halted = breaker.update(int(panel.ts_ms[t]), equity)
        bar_fee = 0.0
        bar_spr = 0.0
        bar_slp = 0.0

        def _exec_close(g: int, stressed: bool) -> None:
            nonlocal bar_fee, bar_spr, bar_slp, tot_traded_not, tot_abs_dw, n_trades
            px = float(p_t[g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(ohlc4_t[g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(last_fill_px[g])
            notional = abs(qty_exec[g]) * px
            hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g])
            bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g])
            s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g])
            _, ff, sf, slf = compute_exit_cost_components(
                hs, bs, s7, cost_m, stressed_stop=stressed, taker_fee=taker_fee, k_vol_slip=k_vol
            )
            bar_fee += notional * ff
            bar_spr += notional * sf
            bar_slp += notional * slf
            tot_traded_not += notional
            if equity > 0.0:
                tot_abs_dw += notional / equity
            n_trades += 1
            qty_exec[g] = 0.0

        if halted:
            if len(held_idxs) > 0:
                for g_np in held_idxs:
                    _exec_close(int(g_np), stressed=True)
                breaker_trips += 1
                if is_shock_bar:
                    shock_report["breaker_tripped_at_shock"] = True
            elif is_shock_bar and (not prev_halted):
                shock_report["breaker_tripped_at_shock"] = True
            # Drop any rebalance scheduled to execute while halted
            pending_exec.pop(t, None)
        else:
            # 5. Forced structural exits (delisting / halt / epoch / universe exit)
            for g_np in held_idxs:
                g = int(g_np)
                if not can_hold_all[t, g]:
                    _exec_close(g, stressed=False)

            # 6. Execute scheduled rebalance (delay_h > 0) or immediate daily 00:00Z rebalance
            exec_order: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
            if delay_h > 0:
                exec_order = pending_exec.pop(t, None)
                if panel.is_day_00[t]:
                    pending_exec[t + delay_h] = _compute_target_order(t)
            else:
                if panel.is_day_00[t]:
                    exec_order = _compute_target_order(t)

            if exec_order is not None:
                e_idxs_obs, tgt_w_obs, delta_obs, _ = exec_order
                # Keep only coins still eligible/tradable at execution bar t
                if len(e_idxs_obs) > 0:
                    ok_exec = (
                        univ_mask_all[t, e_idxs_obs]
                        & panel.present[t, e_idxs_obs]
                        & panel.tradable[t, e_idxs_obs]
                        & (~panel.is_frozen[t, e_idxs_obs])
                        & can_hold_all[t, e_idxs_obs]
                        & np.isfinite(p_t[e_idxs_obs])
                        & (p_t[e_idxs_obs] > 0.0)
                    )
                    e_idxs = e_idxs_obs[ok_exec]
                else:
                    e_idxs = e_idxs_obs

                held_now = np.flatnonzero(qty_exec != 0.0)
                cur_w = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / max(equity, 1e-12), 0.0)

                tgt_w_full = np.zeros(n_sym, dtype=np.float64)
                do_trade: set[int] = set()
                if len(e_idxs) > 0:
                    w_tgt = tgt_w_obs[e_idxs]
                    delta = delta_obs[e_idxs]
                    w_prev = cur_w[e_idxs]
                    exec_mask = (
                        (np.abs(w_tgt - w_prev) > delta)
                        | (w_tgt == 0.0)
                        | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                    )
                    for loc_i, g_i in enumerate(e_idxs):
                        g = int(g_i)
                        tgt_w_full[g] = w_tgt[loc_i]
                        if exec_mask[loc_i]:
                            do_trade.add(g)

                e_set = set(int(x) for x in e_idxs)
                for g_np in held_now:
                    g = int(g_np)
                    if g not in e_set:
                        tgt_w_full[g] = 0.0
                        do_trade.add(g)

                if do_trade:
                    old_qty = qty_exec.copy()
                    new_qty = qty_exec.copy()
                    round_cands: list[int] = []
                    for g in sorted(do_trade):
                        if tgt_w_full[g] == 0.0:
                            new_qty[g] = 0.0
                        else:
                            round_cands.append(g)

                    if round_cands:
                        kept = [int(i) for i in np.flatnonzero(new_qty != 0.0) if int(i) not in do_trade]
                        kept_gross = sum(
                            abs(new_qty[g]) * float(p_t[g])
                            for g in kept
                            if math.isfinite(p_t[g]) and p_t[g] > 0.0
                        )
                        avail = max(g_max * equity - kept_gross, 0.0)
                        if avail <= 0.0:
                            for g in round_cands:
                                new_qty[g] = 0.0
                                n_rejected += 1
                            max_gross_trade = max(max_gross_trade, kept_gross / max(equity, 1e-12))
                        else:
                            tgt_nots = np.array([tgt_w_full[g] * equity for g in round_cands], dtype=np.float64)
                            q_res = round_portfolio_gmax(
                                tgt_nots,
                                avail,
                                1.0,
                                [float(p_t[g]) for g in round_cands],
                                [panel.specs[g] for g in round_cands],
                            )
                            max_gross_trade = max(
                                max_gross_trade,
                                (kept_gross + q_res["gross_notional_usdt"]) / max(equity, 1e-12),
                            )
                            for k, g in enumerate(round_cands):
                                new_qty[g] = float(q_res["qtys"][k])
                                if q_res["orders"][k]["rejected"]:
                                    n_rejected += 1

                    changed = np.flatnonzero(np.abs(new_qty - old_qty) > 1e-12)
                    for g_np in changed:
                        g = int(g_np)
                        dq = abs(new_qty[g] - old_qty[g])
                        px = float(p_t[g])
                        if not (math.isfinite(px) and px > 0.0):
                            px = float(ohlc4_t[g])
                        if not (math.isfinite(px) and px > 0.0):
                            px = float(last_fill_px[g])
                        if not (math.isfinite(px) and px > 0.0):
                            qty_exec[g] = new_qty[g]
                            continue
                        trd_not = dq * px
                        hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g])
                        bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g])
                        s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g])
                        _, ff, sf, slf = compute_exit_cost_components(
                            hs, bs, s7, cost_m,
                            stressed_stop=False,
                            taker_fee=taker_fee,
                            k_vol_slip=k_vol,
                        )
                        bar_fee += trd_not * ff
                        bar_spr += trd_not * sf
                        bar_slp += trd_not * slf
                        tot_traded_not += trd_not
                        if equity > 0.0:
                            tot_abs_dw += trd_not / equity
                        n_trades += 1
                        qty_exec[g] = new_qty[g]

        equity -= bar_fee + bar_spr + bar_slp
        tot_fee += bar_fee
        tot_spr += bar_spr
        tot_slp += bar_slp

        if is_shock_bar:
            shock_report["post_shock_equity_usdt"] = float(equity)
            shock_report["shock_loss_pct"] = float((equity - eq_before) / eq_before * 100.0) if eq_before > 0.0 else -100.0

        # Update last valid reference marks for held coins
        held_end = np.flatnonzero(qty_exec != 0.0)
        for g_np in held_end:
            g = int(g_np)
            if math.isfinite(p_t[g]) and p_t[g] > 0.0:
                last_fill_px[g] = float(p_t[g])
            if math.isfinite(panel.tier_half_spread_bps[t, g]):
                last_hs_bps[g] = float(panel.tier_half_spread_bps[t, g])
            if math.isfinite(panel.tier_base_slip_bps[t, g]):
                last_bs_bps[g] = float(panel.tier_base_slip_bps[t, g])
            if math.isfinite(panel.sigma_720[t, g]):
                last_sig720[g] = float(panel.sigma_720[t, g])

        if len(held_end) > 0 and equity > 0.0:
            g_h = float(np.sum(np.abs(qty_exec[held_end]) * last_fill_px[held_end])) / equity
            max_gross_hourly = max(max_gross_hourly, g_h)
            sum_gross_hourly += g_h

        eq_curve[step_i + 1] = equity
        if eq_before > 0.0:
            hourly_net_r[step_i] = (equity - eq_before) / eq_before
            hourly_gross_r[step_i] = bar_price_pnl / eq_before

    metrics = compute_performance_summary(
        eq_curve=eq_curve,
        hourly_net_r=hourly_net_r,
        hourly_gross_r=hourly_gross_r,
        equity_start=equity_start,
        fees_usdt=tot_fee,
        spread_usdt=tot_spr,
        slippage_usdt=tot_slp,
        funding_income_usdt=tot_funding,
        price_pnl_usdt=tot_price_pnl,
        tot_traded_notional=tot_traded_not,
        tot_abs_dw=tot_abs_dw,
        n_trades=n_trades,
        n_rejected_orders=n_rejected,
        liquidations=liquidations,
        breaker_trips=breaker_trips,
        ruin=ruin,
        max_gross_trade=max_gross_trade,
        max_gross_hourly=max_gross_hourly,
        avg_gross_hourly=sum_gross_hourly / max(t_steps, 1),
        min_eq_over_mm=min_eq_over_mm,
        skip_mc=True,
    )
    return {
        "metrics": metrics,
        "eq_curve": eq_curve,
        "hourly_net_r": hourly_net_r,
        "hourly_gross_r": hourly_gross_r,
        "w_pre_list": w_pre_list,
        "peak_info": peak_info,
        "shock_report": shock_report,
    }


def compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "equity_end_usdt": float(m["equity_end_usdt"]),
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "net_return_pct": float(m["net_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "net_sharpe": float(m["net_sharpe"]),
        "gross_sharpe": float(m["gross_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "liquidations": int(m["liquidations"]),
        "ruin": bool(m["ruin"]),
        "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
        "min_eq_mm_ratio": m["min_margin_ratio_eq_over_mm"],
        "max_gross_hourly": float(m["max_gross_hourly"]),
        "n_trades": int(m["n_trades"]),
        "conservation_err_usdt": float(m["conservation_err_usdt"]),
    }


def solve_breakeven_m_star(
    panel: MarketPanel,
    cfg: BacktestConfig,
    sig_model: SignalModel,
    known_points: dict[float, float],
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> dict[str, Any]:
    """Solve ann_log_growth(m*) == 0.0 on [0.5, 10.0] via bisection (tol = 0.02)."""
    cache: dict[float, float] = {float(k): float(v) for k, v in known_points.items()}

    def _eval(m: float) -> float:
        m_r = round(float(m), 6)
        if m_r in cache:
            return cache[m_r]
        res = simulate_stress(panel, cfg, sig_model, cost_mult=m_r, cov_cache=cov_cache)
        val = float(res["metrics"]["ann_log_growth"])
        cache[m_r] = val
        return val

    # Tight initial bracket using known {1.0, 2.0, 3.0} before checking boundaries
    lo, hi = M_STAR_LO, M_STAR_HI
    f_lo: float | None = None
    f_hi: float | None = None

    if 1.0 in cache and cache[1.0] <= 0.0:
        hi, f_hi = 1.0, cache[1.0]
        f_lo = _eval(M_STAR_LO)
        if f_lo <= 0.0:
            return {
                "m_star": None,
                "m_star_label": f"<={M_STAR_LO:.2f}",
                "status": "BELOW_LOWER_BOUND",
                "lo": M_STAR_LO,
                "hi": M_STAR_LO,
                "f_lo": f_lo,
                "f_hi": f_hi,
                "n_evals": len(cache),
            }
    else:
        # Check ordered known points to bracket tightly
        pts = sorted((m, v) for m, v in cache.items() if M_STAR_LO <= m <= M_STAR_HI)
        found_bracket = False
        for i in range(len(pts) - 1):
            m1, v1 = pts[i]
            m2, v2 = pts[i + 1]
            if v1 > 0.0 and v2 <= 0.0:
                lo, f_lo = m1, v1
                hi, f_hi = m2, v2
                found_bracket = True
                break
        if not found_bracket:
            # Start from highest positive known point
            max_pos_m = max((m for m, v in pts if v > 0.0), default=M_STAR_LO)
            lo = max_pos_m
            f_lo = _eval(lo)
            hi = M_STAR_HI
            f_hi = _eval(hi)
            if f_hi >= 0.0:
                return {
                    "m_star": None,
                    "m_star_label": f">={M_STAR_HI:.2f}",
                    "status": "ABOVE_UPPER_BOUND",
                    "lo": M_STAR_HI,
                    "hi": M_STAR_HI,
                    "f_lo": f_lo,
                    "f_hi": f_hi,
                    "n_evals": len(cache),
                }

    assert f_lo is not None and f_hi is not None
    while (hi - lo) > M_STAR_TOL:
        mid = 0.5 * (lo + hi)
        f_mid = _eval(mid)
        if f_mid > 0.0:
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid

    m_star = 0.5 * (lo + hi)
    return {
        "m_star": float(m_star),
        "m_star_label": f"{m_star:.2f}x",
        "status": "FOUND",
        "lo": float(lo),
        "hi": float(hi),
        "f_lo": float(f_lo),
        "f_hi": float(f_hi),
        "n_evals": len(cache),
    }


def compute_ex_month_ablation(
    hourly_net_r: np.ndarray,
    months_sl: np.ndarray,
    equity_start: float,
    exclude_month: str,
) -> dict[str, Any]:
    """Exclude UTC month hourly returns and recompute compounded return, ann_log_growth, net_sharpe."""
    keep = months_sl != exclude_month
    rm = ~keep
    r_ex = hourly_net_r[keep]
    r_rm = hourly_net_r[rm]
    n_kept = int(np.sum(keep))
    n_rm = int(np.sum(rm))

    log_ex = np.log1p(np.clip(r_ex, -0.999999999, None))
    sum_log_ex = float(np.sum(log_ex))
    eq_end_ex = equity_start * math.exp(sum_log_ex)
    net_ret_pct = (math.exp(sum_log_ex) - 1.0) * 100.0
    ann_log_g = sum_log_ex * (HOURS_PER_YEAR / max(n_kept, 1))
    mo_comp_pct = (math.exp(ann_log_g / 12.0) - 1.0) * 100.0
    sd_ex = float(np.std(r_ex, ddof=1)) if n_kept > 1 else 0.0
    net_sr = float((np.mean(r_ex) / sd_ex) * math.sqrt(HOURS_PER_YEAR)) if sd_ex > 0.0 else 0.0

    # Reconstructed equity curve max drawdown
    eq_ex = np.empty(n_kept + 1, dtype=np.float64)
    eq_ex[0] = equity_start
    eq_ex[1:] = equity_start * np.exp(np.cumsum(log_ex))
    peaks = np.maximum.accumulate(eq_ex)
    max_dd_pct = float(np.max((peaks - eq_ex) / np.maximum(peaks, 1e-12)) * 100.0) if n_kept > 0 else 0.0

    # Standalone removed month return
    log_rm = np.log1p(np.clip(r_rm, -0.999999999, None))
    rm_ret_pct = (math.exp(float(np.sum(log_rm))) - 1.0) * 100.0 if n_rm > 0 else 0.0

    return {
        "excluded_month": exclude_month,
        "n_hours_removed": n_rm,
        "n_hours_kept": n_kept,
        "month_standalone_return_pct": float(rm_ret_pct),
        "comp_net_pnl_usdt": float(eq_end_ex - equity_start),
        "comp_net_return_pct": float(net_ret_pct),
        "ann_log_growth": float(ann_log_g),
        "monthly_comp_return_pct": float(mo_comp_pct),
        "net_sharpe": float(net_sr),
        "max_drawdown_pct": float(max_dd_pct),
    }


def evaluate_p7_1x_gate(
    spec: dict[str, Any],
    rec_10k: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate immutable Gate P7-1X (phase7_preregistration.md Sec 5.3)."""
    base = rec_10k["base_taker_1x"]
    t2x = rec_10k["taker_2x"]
    mc_b = rec_10k["mc_base"]
    mc_t = rec_10k["mc_tail_rho1"]
    ex_sol = rec_10k["ex_SOLUSDT"]
    ex_03 = rec_10k["ex_2023_03"]
    pre_logg = spec["pretrain_10k_logg"]

    checks = {
        "sel_logg_gt_p1": float(base["ann_log_growth"]) > P1_SEL_LOGG_ANCHOR,
        "sel_nsr_gt_p1": float(base["net_sharpe"]) > P1_SEL_NSR_ANCHOR,
        "p30_base_lt_005": float(mc_b["p_dd30_12m"]) < P30_MAX_LIMIT,
        "p30_tail_rho1_lt_005": float(mc_t["p_dd30_12m"]) < P30_MAX_LIMIT,
        "no_ruin_zero_liq": (not bool(base["ruin"])) and (int(base["liquidations"]) == 0),
        "taker_2x_logg_gt_0": float(t2x["ann_log_growth"]) > 0.0,
        "ex_2023_03_logg_gt_0": float(ex_03["ann_log_growth"]) > 0.0,
        "ex_SOLUSDT_logg_gt_0": float(ex_sol["ann_log_growth"]) > 0.0,
        "pretrain_logg_ge_p1": (pre_logg is not None) and (float(pre_logg) >= P1_PRE_LOGG_ANCHOR),
    }
    all_num_pass = all(bool(v) for v in checks.values())
    if spec["model"] == "S1":
        status = "EXCLUDED_POST_HOC"
    elif spec["role"] == "REFERENCE_ANCHOR":
        status = "REFERENCE_ANCHOR"
    else:
        status = "PASS" if all_num_pass else "FAIL"

    return {
        "variant_id": spec["variant_id"],
        "role": spec["role"],
        "pretrain_caveat": spec["pretrain_caveat"],
        "pretrain_10k_logg": pre_logg,
        "checks": checks,
        "numeric_pass_all": all_num_pass,
        "status": status,
    }


def _fmt_ratio(v: float | None) -> str:
    if v is None or not math.isfinite(float(v)):
        return "inf"
    return f"{float(v):.2f}"


def write_markdown_report(payload: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    meta = payload["meta"]
    lines.append("# Phase 7 Step 4 — Stress & Concentration Suite Report")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase7_preregistration.sha256`)")
    lines.append(f"- **Hard Seal (`assert_unsealed`):** **`PASS`** — `max(ts_ms) = {meta['max_open_time_ms']}` (`{meta['max_open_time_utc']}`) `< {meta['sealed_cutoff_ms']}`; **0 OI fields** (`measured`).")
    lines.append(f"- **`trials.parquet` Untouched:** **`PASS`** — `{meta['trials_rows_before']}` → `{meta['trials_rows_after']}` rows (pure diagnostics, Sec 5.2).")
    lines.append(f"- **Top Blind-OOS Selected Programmatically (`acct_10k_top30 taker_1x ann_log_growth`, excl. `S1`):** `1x={meta['top_blind_models']['1x']}`, `2x={meta['top_blind_models']['2x']}`, `5x={meta['top_blind_models']['5x']}`.")
    lines.append(f"- **MC Seed & Parameters:** `SEED_P7_MC_DD = {SEED_P7_MC_DD}` (`10,000` paths, `168h` circular blocks, `-25%` daily breaker active; `rho=1.0` tail shock `|z_mkt| > 2.0`: `{meta['tail_shock_bars']}` / `{meta['sel_total_bars']}` bars = `{meta['tail_shock_pct']:.2f}%`, `measured`).")
    lines.append(f"- **`SOLUSDT` Presence in Selection:** `top30_pit = {meta['sol_stats']['sel_top30_hours_removed']}` / `{meta['sel_total_bars']}` hrs, `alt5_pit_nosurv = {meta['sol_stats']['sel_alt5_hours_removed']}` / `{meta['sel_total_bars']}` hrs (`measured`).")
    lines.append(f"- **Parity Check (`delay=0` vs `BacktestEngine.run`):** **`PASS`** — max `|ΔPnL| = ${meta['max_parity_abs_diff_usdt']:.2e}` (`measured`).")
    lines.append("")

    for trk in TRACKS:
        tid = trk["track_id"]
        acct_lbl = "$10,000 `top30_pit`" if tid == "acct_10k_top30" else "$100 `alt5_pit_nosurv` (Zero-Survivorship)"
        lines.append(f"## 1{'A' if tid == 'acct_10k_top30' else 'B'}. Cost, Delay & Downtime Stress — {acct_lbl} (Selection, `measured`)")
        lines.append("")
        lines.append("| Variant | Role | `1×` LogG / NSR | `2×` LogG | `3×` LogG | `m*` | `+1h` LogG / NSR | `+6h` LogG / NSR | `+24h` LogG / NSR |")
        lines.append("| --- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |")
        for rec in payload["results"][tid]:
            role_short = "POST_HOC" if rec["model"] == "S1" else ("TOP_BLIND" if rec["is_top_blind"] else "ANCHOR")
            b = rec["base_taker_1x"]
            t2 = rec["taker_2x"]
            t3 = rec["taker_3x"]
            ms = rec["breakeven_m_star"]["m_star_label"]
            d1 = rec["delay_1h"]
            d6 = rec["downtime_6h"]
            d24 = rec["downtime_24h"]
            lines.append(
                f"| `{rec['variant_id']}` | `{role_short}` | `{b['ann_log_growth']:+.4f}` / `{b['net_sharpe']:+.2f}` "
                f"| `{t2['ann_log_growth']:+.4f}` | `{t3['ann_log_growth']:+.4f}` | `{ms}` "
                f"| `{d1['ann_log_growth']:+.4f}` / `{d1['net_sharpe']:+.2f}` "
                f"| `{d6['ann_log_growth']:+.4f}` / `{d6['net_sharpe']:+.2f}` "
                f"| `{d24['ann_log_growth']:+.4f}` / `{d24['net_sharpe']:+.2f}` |"
            )
        lines.append("")

        lines.append(f"## 2{'A' if tid == 'acct_10k_top30' else 'B'}. `-30%` Flash Crash, `-25%` Daily Breaker & `rho=1.0` MC — {acct_lbl} (`measured`)")
        lines.append("")
        lines.append(
            "Primary Check 4 applies a deterministic **`-30%` instantaneous adverse price gap** across all active positions at the model's Selection peak-gross-exposure hour (longs `-30%`, shorts `+30%`). Uniform market `-30%` drop (all coins `×0.70`) is logged alongside for Phase 4 comparability."
        )
        lines.append("")
        lines.append("| Variant | Peak UTC (`G_pre` / `Net`) | Adverse `-30%`: Post-Shock ($) / Loss (%) | Liq/Ruin | Brk | Min `Eq/MM` | Uniform `-30%`: Loss (%) / Liq/Brk | `P30` Base / `ρ=1.0` |")
        lines.append("| --- | :---: | :---: | :---: | :---: | ---: | :---: | :---: |")
        for rec in payload["results"][tid]:
            sa = rec["flash_crash_adverse_30pct"]
            su = rec["flash_crash_uniform_30pct"]
            mb = rec["mc_base"]
            mt = rec["mc_tail_rho1"]
            pk_dt = sa["shock_ts_utc"][:13] + "Z"
            lines.append(
                f"| `{rec['variant_id']}` | `{pk_dt}` (`{sa['pre_shock_gross_ratio']:.2f}×` / `{sa['pre_shock_net_ratio']:+.2f}×`) "
                f"| `${sa['post_shock_equity_usdt']:,.2f}` (`{sa['shock_loss_pct']:+.2f}%`) "
                f"| `{sa['liquidations']}` / `{sa['ruin']}` | `{sa['breaker_trips']}` (`{sa['breaker_tripped_at_shock']}`) "
                f"| `{_fmt_ratio(sa['min_eq_mm_ratio'])}` "
                f"| `{su['shock_loss_pct']:+.2f}%` / `{su['liquidations']}`/`{su['breaker_trips']}` "
                f"| `{mb['p_dd30_12m']:.4f}` / `{mt['p_dd30_12m']:.4f}` |"
            )
        lines.append("")

        lines.append(f"## 3{'A' if tid == 'acct_10k_top30' else 'B'}. Concentration Ablations (`ex-SOLUSDT`, `ex-2023-01`, `ex-2023-03`) — {acct_lbl} (`measured`)")
        lines.append("")
        lines.append("| Variant | Base Ret (%) / LogG / NSR | `ex-SOLUSDT` Ret (%) / LogG / NSR (DD%) | `ex-2023-01` Ret (%) / LogG / NSR (`2023-01`%) | `ex-2023-03` Ret (%) / LogG / NSR (`2023-03`%) |")
        lines.append("| --- | :---: | :---: | :---: | :---: |")
        for rec in payload["results"][tid]:
            b = rec["base_taker_1x"]
            es = rec["ex_SOLUSDT"]
            e1 = rec["ex_2023_01"]
            e3 = rec["ex_2023_03"]
            lines.append(
                f"| `{rec['variant_id']}` "
                f"| `{b['net_return_pct']:+.2f}%` / `{b['ann_log_growth']:+.4f}` / `{b['net_sharpe']:+.2f}` "
                f"| `{es['net_return_pct']:+.2f}%` / `{es['ann_log_growth']:+.4f}` / `{es['net_sharpe']:+.2f}` (`{es['max_drawdown_pct']:.2f}%`) "
                f"| `{e1['comp_net_return_pct']:+.2f}%` / `{e1['ann_log_growth']:+.4f}` / `{e1['net_sharpe']:+.2f}` (`{e1['month_standalone_return_pct']:+.2f}%`) "
                f"| `{e3['comp_net_return_pct']:+.2f}%` / `{e3['ann_log_growth']:+.4f}` / `{e3['net_sharpe']:+.2f}` (`{e3['month_standalone_return_pct']:+.2f}%`) |"
            )
        lines.append("")

    lines.append("## 4. Final `P7-1X` Promotion Gate Audit (`acct_10k_top30`, Sec 5.3, `measured`)")
    lines.append("")
    lines.append("| Variant | Role | Final `P7-1X` | `LogG>0.1524` | `NSR>1.1590` | `P30_b<0.05` | `P30_t<0.05` | `0 Liq` | `2×>0` | `ex-23-03>0` | `ex-SOL>0` | `Pre>=0.1349` |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in payload["p7_1x_gates"]:
        c = g["checks"]
        yn = lambda x: "PASS" if x else "FAIL"
        pre_lbl = (
            "n/a"
            if g["pretrain_10k_logg"] is None
            else f"{yn(c['pretrain_logg_ge_p1'])} ({g['pretrain_10k_logg']:+.4f})"
        )
        if g["pretrain_caveat"] == "IN_SAMPLE_PRETRAIN":
            pre_lbl += "*"
        lines.append(
            f"| `{g['variant_id']}` | `{g['role']}` | **`{g['status']}`** "
            f"| {yn(c['sel_logg_gt_p1'])} | {yn(c['sel_nsr_gt_p1'])} | {yn(c['p30_base_lt_005'])} | {yn(c['p30_tail_rho1_lt_005'])} "
            f"| {yn(c['no_ruin_zero_liq'])} | {yn(c['taker_2x_logg_gt_0'])} | {yn(c['ex_2023_03_logg_gt_0'])} "
            f"| {yn(c['ex_SOLUSDT_logg_gt_0'])} | {pre_lbl} |"
        )
    lines.append("")
    lines.append("*\\*`IN_SAMPLE_PRETRAIN` caveat for fitted models (`M5_lin8_s12`). `S1_e6btc_s12` is permanently excluded from confirmatory `P7-1X` claims as `POST_HOC_ABLATION_BENCHMARK`.*")
    lines.append("")
    lines.append("## 5. Key Diagnostic Takeaways")
    lines.append("")
    for note in payload["key_takeaways"]:
        lines.append(f"- {note}")
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    prereg_sha = verify_prereg_lock()
    trials_before = count_trials_rows(TRIALS_PARQUET)
    print(f"[1/5] Prereg SHA-256 PASS ({prereg_sha[:12]}...); trials.parquet rows={trials_before} (read-only)", flush=True)

    p7_data = json.loads(PHASE7_RESULTS_JSON.read_text(encoding="utf-8"))
    models, top_blind = select_models_to_stress(p7_data)
    print(
        f"[2/5] Selected top blind-OOS models: 1x={top_blind['1x']}, 2x={top_blind['2x']}, 5x={top_blind['5x']} "
        f"(total models incl. anchors={len(models)})",
        flush=True,
    )

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase7_stress")
    assert_zero_oi_panel(panel)
    max_ts = int(np.max(panel.ts_ms))
    if max_ts >= SEALED_CUTOFF_MS:
        raise RuntimeError(f"Hard seal breach: max_ts={max_ts} >= {SEALED_CUTOFF_MS}")

    panel_ex_sol, sol_stats = make_ex_symbol_panel(panel, EXCLUDED_SYMBOL)
    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    months_sl = panel.months[s_idx : e_idx + 1]
    t_steps_sel = e_idx - s_idx + 1
    tail_ctx_sel = build_tail_shock_market(panel, "selection")
    tail_mask, r_mkt_sl, sig_mkt_sl = tail_ctx_sel

    npz_raw = np.load(SIGNALS_NPZ)
    npz_data = {k: npz_raw[k] for k in npz_raw.files}
    engine = BacktestEngine(panel=panel)

    print(
        f"[3/5] Unsealed panel loaded (max_utc={ts_to_iso_utc(max_ts)}, 0 OI); "
        f"SOLUSDT sel hours: top30={sol_stats['sel_top30_hours_removed']}, alt5={sol_stats['sel_alt5_hours_removed']}",
        flush=True,
    )

    all_results: dict[str, list[dict[str, Any]]] = {}
    max_parity_diff = 0.0
    p7_1x_gates: list[dict[str, Any]] = []

    print("[4/5] Running 7-check stress & concentration suite across both tracks...", flush=True)
    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(account_size_usdt=trk["equity"], universe=trk["universe"])
        cov_cache_base: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
        cov_cache_ex_sol: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
        trk_recs: list[dict[str, Any]] = []

        for spec in models:
            vid = spec["variant_id"]
            scfg, smod = build_model_and_cfg(spec, npz_data)
            bt_cfg = BacktestConfig(
                strategy=scfg,
                account=acct,
                slice_name="selection",
                risk=RiskConfig(daily_loss_breaker_frac=DAILY_BREAKER_FRAC),
                cost=CostConfig(cost_mult=1.0),
                skip_mc=True,
            )

            # Parity check vs src/trade BacktestEngine.run
            eng_res = engine.run(bt_cfg, signal_model=smod)
            sim_base = simulate_stress(
                panel, bt_cfg, smod,
                cost_mult=1.0, delay_h=0,
                record_w_pre=True, track_peak_gross=True,
                cov_cache=cov_cache_base,
            )
            diff_pnl = abs(float(sim_base["metrics"]["net_pnl_usdt"]) - float(eng_res.metrics["net_pnl_usdt"]))
            max_parity_diff = max(max_parity_diff, diff_pnl)
            assert diff_pnl < 1e-8, f"Parity FAIL {tid} {vid}: diff={diff_pnl}"

            m_base = compact_metrics(sim_base["metrics"])
            r_net = sim_base["hourly_net_r"]
            r_gross = sim_base["hourly_gross_r"]
            hourly_non_price = r_net - r_gross
            w_pre_list = sim_base["w_pre_list"]
            peak_info = sim_base["peak_info"]

            # Check 1: taker_2x and taker_3x
            sim_2x = simulate_stress(panel, bt_cfg, smod, cost_mult=2.0, cov_cache=cov_cache_base)
            sim_3x = simulate_stress(panel, bt_cfg, smod, cost_mult=3.0, cov_cache=cov_cache_base)
            m_2x = compact_metrics(sim_2x["metrics"])
            m_3x = compact_metrics(sim_3x["metrics"])

            # Check 2: Break-even m* on [0.5, 10.0], tol=0.02
            m_star = solve_breakeven_m_star(
                panel, bt_cfg, smod,
                known_points={1.0: m_base["ann_log_growth"], 2.0: m_2x["ann_log_growth"], 3.0: m_3x["ann_log_growth"]},
                cov_cache=cov_cache_base,
            )

            # Check 3: +1h execution delay
            sim_d1 = simulate_stress(panel, bt_cfg, smod, cost_mult=1.0, delay_h=1, cov_cache=cov_cache_base)
            m_d1 = compact_metrics(sim_d1["metrics"])

            # Check 4: -30% 1h flash crash + -25% daily breaker at peak-gross-exposure hour
            peak_t = int(peak_info["bar_t"])
            if peak_t >= s_idx:
                sim_adv = simulate_stress(
                    panel, bt_cfg, smod,
                    cost_mult=1.0,
                    shock_spec={"bar_t": peak_t, "kind": "adverse", "frac": FLASH_CRASH_FRAC},
                    cov_cache=cov_cache_base,
                )
                sim_uni = simulate_stress(
                    panel, bt_cfg, smod,
                    cost_mult=1.0,
                    shock_spec={"bar_t": peak_t, "kind": "uniform", "frac": FLASH_CRASH_FRAC},
                    cov_cache=cov_cache_base,
                )
                shock_adv = {
                    **sim_adv["shock_report"],
                    "liquidations": int(sim_adv["metrics"]["liquidations"]),
                    "ruin": bool(sim_adv["metrics"]["ruin"]),
                    "breaker_trips": int(sim_adv["metrics"]["breaker_trips"]),
                    "min_eq_mm_ratio": sim_adv["metrics"]["min_margin_ratio_eq_over_mm"],
                    "end_equity_usdt": float(sim_adv["metrics"]["equity_end_usdt"]),
                    "max_drawdown_pct": float(sim_adv["metrics"]["max_drawdown_pct"]),
                }
                shock_uni = {
                    **sim_uni["shock_report"],
                    "liquidations": int(sim_uni["metrics"]["liquidations"]),
                    "ruin": bool(sim_uni["metrics"]["ruin"]),
                    "breaker_trips": int(sim_uni["metrics"]["breaker_trips"]),
                    "min_eq_mm_ratio": sim_uni["metrics"]["min_margin_ratio_eq_over_mm"],
                    "end_equity_usdt": float(sim_uni["metrics"]["equity_end_usdt"]),
                    "max_drawdown_pct": float(sim_uni["metrics"]["max_drawdown_pct"]),
                }
            else:
                shock_adv = {"status": "NO_OPEN_POSITIONS"}
                shock_uni = {"status": "NO_OPEN_POSITIONS"}

            # Check 5: rho=1.0 tail-shock 10,000-path MC P(DD >= 30%, 12m)
            m_seed_b = SEED_P7_MC_DD + (hash_id_to_int(f"selection|{tid}|taker_1x|{vid}|mc") % 10000)
            m_seed_t = SEED_P7_MC_DD + (hash_id_to_int(f"selection|{tid}|taker_1x|{vid}|tail") % 10000)
            if m_base["ruin"]:
                mc_base = {
                    "p_dd30_12m": 1.0, "median_max_dd_pct": 100.0,
                    "p95_max_dd_pct": 100.0, "p99_max_dd_pct": 100.0, "breaker_trip_path_rate": 1.0,
                }
                mc_tail = dict(mc_base)
            else:
                mc_base = mc_dd_diagnostics(
                    r_net, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
                    breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_b,
                )
                rr_tail = r_net.copy()
                assert w_pre_list is not None
                for step_i in range(1, t_steps_sel):
                    if tail_mask[step_i] and sig_mkt_sl[step_i] > 1e-12:
                        h_idx, w_arr = w_pre_list[step_i]
                        if len(h_idx) > 0:
                            ti = s_idx + step_i
                            sig_i = panel.sigma_720[ti - 1, h_idx]
                            sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sig_mkt_sl[step_i])
                            r_sync = (sig_i / sig_mkt_sl[step_i]) * r_mkt_sl[step_i]
                            rr_tail[step_i] = float(np.sum(w_arr * r_sync) + hourly_non_price[step_i])
                mc_tail = mc_dd_diagnostics(
                    rr_tail, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
                    breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_t,
                )

            # Verify exact MC parity against phase7_results.json where present
            if tid == "acct_10k_top30" and spec["p7_sel_10k_p30_base"] is not None:
                assert abs(mc_base["p_dd30_12m"] - spec["p7_sel_10k_p30_base"]) < 1e-6, (
                    f"MC base parity fail {vid}: {mc_base['p_dd30_12m']} vs {spec['p7_sel_10k_p30_base']}"
                )
                assert abs(mc_tail["p_dd30_12m"] - spec["p7_sel_10k_p30_tail"]) < 1e-6, (
                    f"MC tail parity fail {vid}: {mc_tail['p_dd30_12m']} vs {spec['p7_sel_10k_p30_tail']}"
                )
            elif tid == "acct_100_alt5_nosurv" and spec["p7_sel_100_p30_base"] is not None:
                assert abs(mc_base["p_dd30_12m"] - spec["p7_sel_100_p30_base"]) < 1e-6, (
                    f"MC base parity fail 100 {vid}: {mc_base['p_dd30_12m']} vs {spec['p7_sel_100_p30_base']}"
                )
                assert abs(mc_tail["p_dd30_12m"] - spec["p7_sel_100_p30_tail"]) < 1e-6, (
                    f"MC tail parity fail 100 {vid}: {mc_tail['p_dd30_12m']} vs {spec['p7_sel_100_p30_tail']}"
                )

            # Check 6: 6h and 24h execution downtime
            sim_d6 = simulate_stress(panel, bt_cfg, smod, cost_mult=1.0, delay_h=6, cov_cache=cov_cache_base)
            sim_d24 = simulate_stress(panel, bt_cfg, smod, cost_mult=1.0, delay_h=24, cov_cache=cov_cache_base)
            m_d6 = compact_metrics(sim_d6["metrics"])
            m_d24 = compact_metrics(sim_d24["metrics"])

            # Check 7: Concentration ablations
            sim_ex_sol = simulate_stress(panel_ex_sol, bt_cfg, smod, cost_mult=1.0, cov_cache=cov_cache_ex_sol)
            m_ex_sol = compact_metrics(sim_ex_sol["metrics"])
            ex_01 = compute_ex_month_ablation(r_net, months_sl, float(acct.account_size_usdt), "2023-01")
            ex_03 = compute_ex_month_ablation(r_net, months_sl, float(acct.account_size_usdt), "2023-03")

            rec: dict[str, Any] = {
                "variant_id": vid,
                "model": spec["model"],
                "mode": spec["mode"],
                "role": spec["role"],
                "sample_caveat": spec["sample_caveat"],
                "is_top_blind": spec["is_top_blind"],
                "track_id": tid,
                "universe": trk["universe"],
                "account_size_usdt": float(trk["equity"]),
                "sigma_target": spec["sigma_target"],
                "g_max": spec["g_max"],
                "base_taker_1x": m_base,
                "taker_2x": m_2x,
                "taker_3x": m_3x,
                "breakeven_m_star": m_star,
                "delay_1h": m_d1,
                "peak_gross_info": peak_info,
                "flash_crash_adverse_30pct": shock_adv,
                "flash_crash_uniform_30pct": shock_uni,
                "mc_base": mc_base,
                "mc_tail_rho1": mc_tail,
                "downtime_6h": m_d6,
                "downtime_24h": m_d24,
                "ex_SOLUSDT": m_ex_sol,
                "ex_2023_01": ex_01,
                "ex_2023_03": ex_03,
            }
            trk_recs.append(rec)

            if tid == "acct_10k_top30" and spec["mode"] == "1x":
                p7_1x_gates.append(evaluate_p7_1x_gate(spec, rec))

            print(
                f"      {tid:20s} {vid:22s} | 1x={m_base['ann_log_growth']:+.4f} m*={m_star['m_star_label']:>6s} "
                f"+1h={m_d1['ann_log_growth']:+.4f} adv30={shock_adv['shock_loss_pct']:+6.2f}%(L={shock_adv['liquidations']},B={shock_adv['breaker_trips']}) "
                f"P30t={mc_tail['p_dd30_12m']:.4f} exSOL={m_ex_sol['ann_log_growth']:+.4f} ex2303={ex_03['ann_log_growth']:+.4f}",
                flush=True,
            )

        all_results[tid] = trk_recs

    trials_after = count_trials_rows(TRIALS_PARQUET)
    assert trials_before == trials_after, f"trials.parquet unexpectedly modified: {trials_before} -> {trials_after}"

    # Build concise key takeaways directly from measured results
    by_10k = {r["variant_id"]: r for r in all_results["acct_10k_top30"]}
    by_100 = {r["variant_id"]: r for r in all_results["acct_100_alt5_nosurv"]}
    m5_1x_gate = next(g for g in p7_1x_gates if g["variant_id"] == top_blind["1x"])
    takeaways: list[str] = [
        f"**Final `P7-1X` Verdict (`{top_blind['1x']}`, top blind-OOS `1x`):** **`{m5_1x_gate['status']}`** "
        f"(Selection `ann_log_growth={by_10k[top_blind['1x']]['base_taker_1x']['ann_log_growth']:+.4f}` vs `>+0.1524`, "
        f"`NSR={by_10k[top_blind['1x']]['base_taker_1x']['net_sharpe']:+.4f}` vs `>+1.1590`, "
        f"`Pre-train={m5_1x_gate['pretrain_10k_logg']:+.4f}` vs `>=+0.1349` [`IN_SAMPLE_PRETRAIN`]).",
        f"**Concentration resilience (`acct_10k_top30`):** `ex-SOLUSDT` LogG is "
        f"`{by_10k[top_blind['1x']]['ex_SOLUSDT']['ann_log_growth']:+.4f}` (`{top_blind['1x']}`), "
        f"`{by_10k['P1_e6_base']['ex_SOLUSDT']['ann_log_growth']:+.4f}` (`P1_e6_base`), "
        f"`{by_10k['N4_btcspill_s12']['ex_SOLUSDT']['ann_log_growth']:+.4f}` (`N4_btcspill_s12`), and "
        f"`{by_10k['S1_e6btc_s12']['ex_SOLUSDT']['ann_log_growth']:+.4f}` (`S1_e6btc_s12`, `POST_HOC`).",
        f"**`ex-2023-03` (`SVB`/USDC depeg) resilience (`acct_10k_top30`):** "
        f"`{top_blind['1x']}={by_10k[top_blind['1x']]['ex_2023_03']['ann_log_growth']:+.4f}`, "
        f"`P1_e6_base={by_10k['P1_e6_base']['ex_2023_03']['ann_log_growth']:+.4f}`, "
        f"`N4_btcspill_s12={by_10k['N4_btcspill_s12']['ex_2023_03']['ann_log_growth']:+.4f}`, "
        f"`S1_e6btc_s12={by_10k['S1_e6btc_s12']['ex_2023_03']['ann_log_growth']:+.4f}`.",
        f"**`-30%` adverse flash crash at peak gross (`acct_10k_top30`):** "
        f"`1x` `{top_blind['1x']}` shock loss `{by_10k[top_blind['1x']]['flash_crash_adverse_30pct']['shock_loss_pct']:+.2f}%` "
        f"(Liq=`{by_10k[top_blind['1x']]['flash_crash_adverse_30pct']['liquidations']}`, Brk=`{by_10k[top_blind['1x']]['flash_crash_adverse_30pct']['breaker_trips']}`); "
        f"`5x` `{top_blind['5x']}` shock loss `{by_10k[top_blind['5x']]['flash_crash_adverse_30pct']['shock_loss_pct']:+.2f}%` "
        f"(Liq=`{by_10k[top_blind['5x']]['flash_crash_adverse_30pct']['liquidations']}`, Brk=`{by_10k[top_blind['5x']]['flash_crash_adverse_30pct']['breaker_trips']}`).",
        f"**Small-account (`$100 alt5_pit_nosurv`) fragility:** `{top_blind['1x']}` `m*={by_100[top_blind['1x']]['breakeven_m_star']['m_star_label']}`, "
        f"`{top_blind['5x']}` `m*={by_100[top_blind['5x']]['breakeven_m_star']['m_star_label']}`, "
        f"`N4_btcspill_lev5x_s60` `m*={by_100['N4_btcspill_lev5x_s60']['breakeven_m_star']['m_star_label']}`, "
        f"`S1_e6btc_lev5x_s60` `m*={by_100['S1_e6btc_lev5x_s60']['breakeven_m_star']['m_star_label']}` (`POST_HOC`).",
        f"**`DailyLossBreaker` `00:00Z` rollover gap discovered (Check 4 finding):** On `acct_100_alt5_nosurv`, "
        f"`M5_lin8_lev2x_s24` (`2023-01-09T00Z`, `-36.49%`) and `S1_e6btc_lev5x_s60` (`2023-01-05T00Z`, `-72.14%`) "
        f"did **not** trip the `-25%` breaker (`Brk=0`) because `DailyLossBreaker.update()` resets `day_start_equity = post_shock_equity` "
        f"at the UTC `00:00Z` boundary before evaluating the `23:00Z -> 00:00Z` bar loss. Recommend fixing in `src/trade/risk/breaker.py` "
        f"(check prior-day anchor before resetting at `00:00Z`, or add a rolling-1h/24h loss limit).",
    ]

    elapsed = time.time() - t0
    payload: dict[str, Any] = {
        "phase": "phase7_stress",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed,
        "prereg_sha256": prereg_sha,
        "meta": {
            "max_open_time_ms": max_ts,
            "max_open_time_utc": ts_to_iso_utc(max_ts),
            "sealed_cutoff_ms": int(SEALED_CUTOFF_MS),
            "zero_oi_verified": True,
            "trials_rows_before": int(trials_before),
            "trials_rows_after": int(trials_after),
            "top_blind_models": top_blind,
            "seed_mc_dd": SEED_P7_MC_DD,
            "n_mc_paths": N_MC_PATHS,
            "block_len_h": BLOCK_LEN_H,
            "daily_breaker_frac": DAILY_BREAKER_FRAC,
            "m_star_bounds": [M_STAR_LO, M_STAR_HI],
            "m_star_tol": M_STAR_TOL,
            "flash_crash_frac": FLASH_CRASH_FRAC,
            "excluded_symbol": EXCLUDED_SYMBOL,
            "excluded_months": list(EXCLUDED_MONTHS),
            "sol_stats": sol_stats,
            "sel_total_bars": int(t_steps_sel),
            "tail_shock_bars": int(np.sum(tail_mask)),
            "tail_shock_pct": float(np.mean(tail_mask) * 100.0),
            "max_parity_abs_diff_usdt": float(max_parity_diff),
        },
        "models_evaluated": models,
        "results": all_results,
        "p7_1x_gates": p7_1x_gates,
        "key_takeaways": takeaways,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown_report(payload, OUT_MD)
    print(f"[5/5] Done in {elapsed:.1f}s -> {OUT_JSON} & {OUT_MD} (trials untouched: {trials_after})", flush=True)


if __name__ == "__main__":
    main()
