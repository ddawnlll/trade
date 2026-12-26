"""Phase 11 ("The House") — Leverage-Aware & Asymmetric Stop-Loss Training & Blind-OOS Evaluation.

Strictly implements locked ``research/phase11/phase11_preregistration.md``
(SHA-256 verified at runtime).

Hard rules:
- Zero reads of Purge Gap 2 / Final (>= 2023-12-18 00:00:00Z).
- Zero Open Interest (OI), zero live orders, zero exchange keys.
- Zero Selection peek during labeling, training, ev_thresh calibration, or early stopping.
- Exact +864 rows appended to research/trials.parquet (7,047 -> 7,911; K_nom=762, K_base=769, K_grid=772).
"""

from __future__ import annotations

import argparse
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
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    DEFAULT_PHASE9_SIGNALS,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import PRETRAIN_LAST_H24_MS, SEALED_CUTOFF_MS, assert_unsealed
from trade.device import get_device_info, resolve_device
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.engine.nautilus_bridge import run_nautilus_comparison
from trade.risk.costs import compute_exit_cost_components
from trade.risk.margin import symbol_mmr
from trade.risk.stops import StopConfig, compute_asymmetric_barrier_labels, compute_atr_same_epoch
from trade.signals.base import SignalModel
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.house_features import build_house_features_16
from trade.signals.house_rl_transformer import (
    LEV_TIERS,
    HouseCrossAssetTransformer,
    HouseNPZSignal,
    HouseRuleSignal,
    _build_env_tensors,
    _precompute_packed_days,
    count_parameters,
    encode_lev_cond,
    ev_pair_to_signal,
    predict_house_lgbm_all_tiers,
    rollout_rl_signals,
    train_house_lgbm_seed,
    train_house_ppo_seed,
    train_house_sft_seed,
)
from trade.signals.n4_btcspill import N4BTCSpilloverSignal

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_MC_PATHS,
    TRIALS_PARQUET,
    _circular_block_boot_sharpe,
    _compute_dsr,
    hash_id_to_int,
)
from research.phase4.run_phase4_portfolio import (
    DAILY_BREAKER_FRAC,
    _psr_k1,
    mc_dd_diagnostics,
    paired_block_boot_p4,
)
from research.phase4b.run_phase4b_leverage_rr import build_tail_shock_market
from research.phase7.run_phase7_models import observe_w_pre
from research.pipeline.artifacts import (
    TRIALS_COLUMNS,
    append_trials_rows,
    count_trials_rows,
    normalise_trials_frame,
)

# ---------------------------------------------------------------------------
# Phase 11 Locked Constants
# ---------------------------------------------------------------------------

PHASE11_DIR = Path(__file__).resolve().parent
CKPT_DIR = PHASE11_DIR / "checkpoints"
PREREG_PATH = PHASE11_DIR / "phase11_preregistration.md"
PREREG_SHA_PATH = PHASE11_DIR / "phase11_preregistration.sha256"
SIGNALS_NPZ_PATH = CKPT_DIR / "signals_phase11.npz"
RESULTS_JSON_PATH = PHASE11_DIR / "phase11_results.json"
REPORT_MD_PATH = PHASE11_DIR / "phase11_report.md"

PHASE_TAG = "phase11_house_lev_asym"
SEEDS_P11: tuple[int, ...] = (20261101, 20261102, 20261103)
SEED_P11_BOOT: int = 20261111
SEED_P11_MC_DD: int = 20261112
N_BOOT_P11: int = 10_000

EXPECTED_TRIALS_BEFORE: int = 7047
EXPECTED_ROWS_APPEND: int = 864
EXPECTED_TRIALS_AFTER: int = 7911
TRIAL_ID_START_NUM: int = 7048
K_NOMINAL_ENTERING: int = 666
K_NOMINAL_EXITING: int = 762
K_AUDIT_BASE: int = 769
K_AUDIT_EXITING: int = 772

TEN_PCT_MO_LOGG: float = 12.0 * math.log(1.10)

TRAIN_START_MS = int(pd.Timestamp("2021-01-01T00:00:00Z").value // 1_000_000)
TRAIN_END_MS = int(pd.Timestamp("2022-04-30T23:59:59Z").value // 1_000_000)
VAL_START_MS = int(pd.Timestamp("2022-05-08T00:00:00Z").value // 1_000_000)
VAL_END_MS = int(pd.Timestamp("2022-10-02T23:59:59Z").value // 1_000_000)

MODELS: tuple[str, ...] = ("H1", "H2", "H3", "H4")
MODEL_PREFIX: dict[str, str] = {
    "H1": "H1_house_rule",
    "H2": "H2_house_lgbm",
    "H3": "H3_house_sft",
    "H4": "H4_house_ppo",
}
MODEL_FAM: dict[str, str] = {
    "H1": "h1_house_rule",
    "H2": "h2_house_lgbm",
    "H3": "h3_house_sft",
    "H4": "h4_house_ppo",
}

VARIANTS: list[str] = []
VARIANT_META: dict[str, dict[str, Any]] = {}
for _m in MODELS:
    for _ti in LEV_TIERS:
        _vid = f"{MODEL_PREFIX[_m]}_{_ti['suffix']}"
        VARIANTS.append(_vid)
        VARIANT_META[_vid] = {
            "variant_id": _vid,
            "model": _m,
            "signal_family": MODEL_FAM[_m],
            "mode": _ti["tier"],
            "suffix": _ti["suffix"],
            "sigma_target": float(_ti["sigma_target"]),
            "g_max": float(_ti["g_max"]),
            "net_cap": float(_ti["net_cap"]),
        }

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
COST_REGIMES: tuple[dict[str, Any], ...] = (
    {"cost_regime": "taker_1x", "cost_mult": 1.0},
    {"cost_regime": "taker_2x", "cost_mult": 2.0},
)


def verify_prereg_lock() -> str:
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 11 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def assert_zero_oi_panel(panel: MarketPanel) -> None:
    bad = [
        f.name for f in dataclasses.fields(panel)
        if ("open_interest" in f.name.lower()) or (f.name.lower() == "oi")
        or f.name.lower().startswith("oi_") or f.name.lower().endswith("_oi")
    ]
    if bad:
        raise AssertionError(f"OI fields forbidden in Phase 11 panel: {bad}")


def _ex_ablation_logg(hourly_net_r: np.ndarray, ts_slice_ms: np.ndarray, month_str: str) -> float:
    months = pd.to_datetime(ts_slice_ms, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    keep = months != month_str
    r = np.clip(hourly_net_r[keep], -0.999, 10.0)
    return float(np.sum(np.log1p(r)) / max(len(r) / HOURS_PER_YEAR, 1e-12))


def _crash_tests_30pct(
    max_gross_hourly: float,
    max_abs_net_hourly: float,
    g_max: float,
    mmr_alt: float = 0.010,
    liq_fee: float = 0.005,
) -> dict[str, Any]:
    # 1. Correlated -30% 1h market crash (longs drop 30%, shorts gain 30% -> loss scales with |net|)
    net_loss = -0.30 * float(max_abs_net_hourly)
    raw_eq_corr = 1.0 + net_loss
    mm_corr = 0.70 * float(max_gross_hourly) * mmr_alt
    liq_corr = raw_eq_corr <= mm_corr
    # 2. Adversarial worst-case -30% book crash (all longs drop 30%, all shorts jump 30% -> loss scales with gross)
    adv_loss = -0.30 * float(max_gross_hourly)
    raw_eq_adv = 1.0 + adv_loss
    mm_adv = 0.70 * float(max_gross_hourly) * mmr_alt
    liq_adv = raw_eq_adv <= mm_adv
    return {
        "peak_gross_ratio": round(float(max_gross_hourly), 4),
        "peak_abs_net_ratio": round(float(max_abs_net_hourly), 4),
        "g_max": float(g_max),
        "correlated_shock_loss_pct": round(net_loss * 100.0, 2),
        "correlated_eq_after_frac": round(0.0 if liq_corr else max(raw_eq_corr, 0.0), 4),
        "correlated_ruin": bool(liq_corr),
        "correlated_breaker_bypassed": bool(raw_eq_corr < 0.75),
        "adversarial_shock_loss_pct": round(adv_loss * 100.0, 2),
        "adversarial_eq_after_frac": round(0.0 if liq_adv else max(raw_eq_adv, 0.0), 4),
        "adversarial_ruin": bool(liq_adv),
        "adversarial_breaker_bypassed": bool(raw_eq_adv < 0.75),
        "liq_clearance_fee_est_frac": round(0.70 * float(max_gross_hourly) * liq_fee, 4),
    }


def _episode_forensics_from_fills(res: BacktestResult, panel: MarketPanel, s_idx: int) -> dict[str, Any]:
    """Compute exact Win Rate, Profit Factor, Payoff Ratio (AvgWin/AvgLoss) from recorded fill_events."""
    fills = res.fill_events or []
    # Reconstruct coin episodes via signed position ledger
    pos_q: dict[int, float] = {}
    ep_cost: dict[int, float] = {}
    ep_entry_px: dict[int, float] = {}
    ep_pnl_gross: dict[int, float] = {}
    closed_nets: list[float] = []
    for ts_ns, g, fill_px, new_qty, extra_c in fills:
        old_q = pos_q.get(g, 0.0)
        dq = new_qty - old_q
        fee = abs(dq) * fill_px * 0.0005
        tc = fee + extra_c
        if old_q == 0.0 and new_qty != 0.0:
            pos_q[g] = new_qty
            ep_entry_px[g] = fill_px
            ep_cost[g] = tc
            ep_pnl_gross[g] = 0.0
        elif old_q != 0.0:
            if new_qty == 0.0 or (np.sign(new_qty) != np.sign(old_q)):
                ep_pnl_gross[g] = ep_pnl_gross.get(g, 0.0) + old_q * (fill_px - ep_entry_px[g])
                frac_close = min(1.0, abs(old_q) / max(abs(dq), 1e-12))
                net_ep = ep_pnl_gross[g] - (ep_cost.get(g, 0.0) + tc * frac_close)
                closed_nets.append(net_ep)
                if new_qty == 0.0:
                    pos_q.pop(g, None)
                    ep_entry_px.pop(g, None)
                    ep_cost.pop(g, None)
                    ep_pnl_gross.pop(g, None)
                else:
                    pos_q[g] = new_qty
                    ep_entry_px[g] = fill_px
                    ep_cost[g] = tc * (1.0 - frac_close)
                    ep_pnl_gross[g] = 0.0
            else:
                # Same-side scale-in/out: mark existing PnL and update reference price
                ep_pnl_gross[g] = ep_pnl_gross.get(g, 0.0) + old_q * (fill_px - ep_entry_px[g])
                ep_entry_px[g] = fill_px
                ep_cost[g] = ep_cost.get(g, 0.0) + tc
                pos_q[g] = new_qty

    nets = np.asarray(closed_nets, dtype=np.float64)
    if len(nets) == 0:
        return {"n_episodes": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "payoff_ratio": 0.0}
    wins = nets[nets > 0.0]
    losses = nets[nets <= 0.0]
    avg_w = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_l = float(np.mean(losses)) if len(losses) > 0 else 0.0
    pf = float(np.sum(wins) / max(-float(np.sum(losses)), 1e-9))
    pr = float(avg_w / max(-avg_l, 1e-9)) if len(losses) > 0 else 0.0
    return {
        "n_episodes": int(len(nets)),
        "win_rate_pct": round(float(np.mean(nets > 0.0) * 100.0), 2),
        "profit_factor": round(pf, 3),
        "avg_win": round(avg_w, 3),
        "avg_loss": round(avg_l, 3),
        "payoff_ratio": round(pr, 3),
    }


def _make_stop_cfg(meta: dict[str, Any]) -> StopConfig:
    return StopConfig(
        net_cap=float(meta["net_cap"]),
        abstention_thresh=0.25 if meta["model"] == "H1" else 0.0,
    )


def _run_ex_sol(panel: MarketPanel, scfg: StrategyConfig, smod: SignalModel, acct: AccountConfig, atr_arr: np.ndarray) -> float:
    if "SOLUSDT" not in panel.sym_to_idx:
        return float("nan")
    si = panel.sym_to_idx["SOLUSDT"]
    ot, oa = panel.in_top30[:, si].copy(), panel.in_alt5[:, si].copy()
    try:
        panel.in_top30[:, si] = False
        panel.in_alt5[:, si] = False
        r = BacktestEngine(panel=panel).run(BacktestConfig(scfg, acct, "selection", skip_mc=True), signal_model=smod, atr_arr=atr_arr)
        return float(r.metrics["ann_log_growth"])
    finally:
        panel.in_top30[:, si] = ot
        panel.in_alt5[:, si] = oa


def _run_diag_bt(
    engine: BacktestEngine,
    panel: MarketPanel,
    bt_cfg: BacktestConfig,
    smod: SignalModel,
    *,
    variant_id: str,
    track_id: str,
    cost_regime: str,
    tail_ctx: tuple[np.ndarray, np.ndarray, np.ndarray],
    atr_arr: np.ndarray,
    record_fills: bool = False,
) -> tuple[dict[str, Any], BacktestResult]:
    s_idx = panel.pretrain_start_idx if bt_cfg.slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if bt_cfg.slice_name == "pretrain" else panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
        res = engine.run(bt_cfg, signal_model=smod, record_fills=record_fills, atr_arr=atr_arr)
    m = res.metrics
    rr = res.hourly_net_r
    non_price = rr - res.hourly_gross_r
    boot_res = _circular_block_boot_sharpe(
        rr, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11,
        seed=SEED_P11_BOOT + (hash_id_to_int(f"{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
    )
    ruin = bool(m["ruin"])
    if ruin:
        p30_base, p30_rho1 = 1.0, 1.0
    else:
        mc_b = mc_dd_diagnostics(
            rr, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P11_MC_DD + (hash_id_to_int(f"base|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_base = float(mc_b["p_dd30_12m"])
        tail_mask, r_mkt_sl, sig_mkt_sl = tail_ctx
        rr_tail = rr.copy()
        for step_i in range(1, t_steps):
            if tail_mask[step_i] and sig_mkt_sl[step_i] > 1e-12:
                h_idx, w_arr = w_pre_list[step_i]
                if len(h_idx) > 0:
                    ti = s_idx + step_i
                    sig_i = panel.sigma_720[ti - 1, h_idx]
                    sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sig_mkt_sl[step_i])
                    rr_tail[step_i] = float(np.sum(w_arr * (sig_i / sig_mkt_sl[step_i]) * r_mkt_sl[step_i]) + non_price[step_i])
        mc_t = mc_dd_diagnostics(
            rr_tail, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P11_MC_DD + (hash_id_to_int(f"rho1|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_rho1 = float(mc_t["p_dd30_12m"])
    ts_sl = panel.ts_ms[s_idx : e_idx + 1]
    ex_23_03 = _ex_ablation_logg(rr, ts_sl, "2023-03") if bt_cfg.slice_name == "selection" else float("nan")
    meta = VARIANT_META[variant_id]
    max_net = float(m.get("max_abs_net_hourly", m["max_gross_hourly"]))
    return {
        "variant_id": variant_id, "model": meta["model"], "mode": meta["mode"],
        "g_max": meta["g_max"], "net_cap": meta["net_cap"],
        "track_id": track_id, "universe": bt_cfg.account.universe,
        "equity_start_usdt": float(m["equity_start_usdt"]), "equity_end_usdt": float(m["equity_end_usdt"]),
        "cost_regime": cost_regime, "slice": bt_cfg.slice_name,
        "net_pnl_usdt": float(m["net_pnl_usdt"]), "net_return_pct": float(m["net_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]), "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "net_sharpe": float(m["net_sharpe"]), "net_sharpe_ci_low": float(boot_res["boot_ci_low"]),
        "net_sharpe_ci_high": float(boot_res["boot_ci_high"]), "gross_sharpe": float(m["gross_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]), "p_dd30_12m": p30_base, "p_dd30_12m_tail_rho1": p30_rho1,
        "liquidations": int(m["liquidations"]), "ruin": ruin, "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]), "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
        "max_gross_hourly": float(m["max_gross_hourly"]), "avg_gross_exposure": float(m["avg_gross_exposure"]),
        "max_abs_net_hourly": max_net, "avg_cppi_mult": float(m.get("avg_cppi_mult", 1.0)),
        "stop_exits": int(m.get("stop_exits", 0)), "n_abstained_coin_days": int(m.get("n_abstained_coin_days", 0)),
        "min_eq_mm_ratio": m["min_margin_ratio_eq_over_mm"],
        "fees_usdt": float(m["fees_usdt"]), "spread_usdt": float(m["spread_usdt"]),
        "slippage_usdt": float(m["slippage_usdt"]), "funding_income_usdt": float(m["funding_income_usdt"]),
        "price_pnl_usdt": float(m["price_pnl_usdt"]), "conservation_err_usdt": float(m["conservation_err_usdt"]),
        "n_trades": int(m["n_trades"]), "n_rejected_orders": int(m["n_rejected_orders"]),
        "ex_2023_03_logg": ex_23_03, "fixed_cost_scenarios": m["fixed_cost_scenarios"],
        "crash_tests": _crash_tests_30pct(m["max_gross_hourly"], max_net, meta["g_max"]),
        "episode_forensics": _episode_forensics_from_fills(res, panel, s_idx) if record_fills else {},
    }, res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 11 House training & blind-OOS evaluation.")
    ap.add_argument("--skip-trials-append", action="store_true")
    ap.add_argument("--reuse-signals", action="store_true")
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 11: 'The House' — Leverage-Aware & Asymmetric Stop-Loss Training ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/8] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE}, got {rows_before}"

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase11_house_lev_asym")
    assert_zero_oi_panel(panel)

    dev = resolve_device("auto")
    dev_info = get_device_info(dev)
    print(f"[2/8] Compute device: {dev_info['device_name']} ({dev_info['device']}, torch={dev_info['torch_version']})", flush=True)

    atr_24 = compute_atr_same_epoch(panel, window=24, min_valid=18)
    feat_bundle = build_house_features_16(panel, atr_arr=atr_24)
    day_idxs = feat_bundle["day_idxs"]
    day_ts_ms = feat_bundle["day_ts_ms"]
    x_std_16 = feat_bundle["x_std_daily"]
    n_days = len(day_idxs)
    n_sym = len(panel.symbols)

    train_days = np.flatnonzero((day_ts_ms >= TRAIN_START_MS) & (day_ts_ms <= TRAIN_END_MS))
    val_days = np.flatnonzero((day_ts_ms >= VAL_START_MS) & (day_ts_ms <= VAL_END_MS))
    sel_days = np.flatnonzero((day_ts_ms >= panel.ts_ms[panel.sel_start_idx]) & (day_ts_ms <= panel.ts_ms[panel.sel_end_idx]))
    pre_days = np.flatnonzero((day_ts_ms >= panel.ts_ms[panel.pretrain_start_idx]) & (day_ts_ms <= panel.ts_ms[panel.pretrain_end_idx]))

    # Active mask & sigma_ann strictly causal at each daily 00:00Z bar
    active_mat = np.zeros((n_days, n_sym), dtype=bool)
    sigma_ann_mat = np.full((n_days, n_sym), 0.50, dtype=np.float64)
    cost_1w_mat = np.full((n_days, n_sym), 0.00125, dtype=np.float64)
    for di, t in enumerate(day_idxs):
        ti = int(t)
        active_mat[di] = np.asarray(panel.in_top30[ti], dtype=bool) & np.asarray(panel.present[ti], dtype=bool) & np.isfinite(panel.p_fill[ti]) & (panel.p_fill[ti] > 0.0)
        s7 = np.asarray(panel.sigma_720[ti], dtype=np.float64)
        sigma_ann_mat[di] = np.where(np.isfinite(s7) & (s7 > 0.0), np.maximum(s7 * math.sqrt(HOURS_PER_YEAR), 0.10), 0.50)
        for g in np.flatnonzero(active_mat[di]):
            c1, _, _, _ = compute_exit_cost_components(float(panel.tier_half_spread_bps[ti, g]), float(panel.tier_base_slip_bps[ti, g]), float(s7[g]) if math.isfinite(s7[g]) else 0.01, 1.0)
            cost_1w_mat[di, g] = c1

    train_meta: dict[str, Any] = {}
    if args.reuse_signals and SIGNALS_NPZ_PATH.exists():
        print(f"[3/8] Reusing locked signals from {SIGNALS_NPZ_PATH}", flush=True)
    else:
        print(f"[3/8] Computing exact asymmetric barrier labels (Train={len(train_days)}d, Purge=7d, Val={len(val_days)}d)...", flush=True)
        stop_lbl_cfg = StopConfig(net_cap=1.0)
        lbl_pre = compute_asymmetric_barrier_labels(
            panel, stop_lbl_cfg, day_indices=day_idxs, max_hold_h=168,
            max_bar_idx=panel.pretrain_end_idx, atr_arr=atr_24,
        )
        max_lbl_end_pre = int(np.max(lbl_pre["label_end_ts_ms"][val_days]))
        assert max_lbl_end_pre <= PRETRAIN_LAST_H24_MS, f"Pre-train purge leak! max_end={max_lbl_end_pre} > {PRETRAIN_LAST_H24_MS}"
        print(f"      Purge verified: max Val label_end_ts_ms = {max_lbl_end_pre} <= {PRETRAIN_LAST_H24_MS} (PRETRAIN_LAST_H24_MS)", flush=True)

        # Separate Selection labels ONLY for causal 24h equity/cooldown tracking during H4 rollout (ZERO training access!)
        lbl_all_unsealed = compute_asymmetric_barrier_labels(
            panel, stop_lbl_cfg, day_indices=day_idxs, max_hold_h=24,
            max_bar_idx=panel.sel_end_idx, atr_arr=atr_24,
        )
        assert int(np.max(lbl_all_unsealed["label_end_ts_ms"])) < SEALED_CUTOFF_MS

        print("[4/8] Training H2_house_lgbm (3 seeds), H3_house_sft (~1.00M GPU, 3 seeds), H4_house_ppo (~1.01M GPU, 3 seeds)...", flush=True)
        t_tr = time.time()
        lgbm_models = [
            train_house_lgbm_seed(x_std_16, active_mat, lbl_pre, sigma_ann_mat, train_days, val_days, seed=sd)
            for sd in SEEDS_P11
        ]
        lgbm_preds = predict_house_lgbm_all_tiers(lgbm_models, x_std_16, active_mat)
        print(f"      H2_house_lgbm done: ev_thresh={[m['ev_thresh'] for m in lgbm_models]} val_scores={[round(m['val_score'], 3) for m in lgbm_models]}", flush=True)

        xs_all, ms_all, sids_all = _precompute_packed_days(x_std_16, day_idxs, active_mat, max_coins=30)
        mmr_global = np.array([symbol_mmr(s, 0.005, 0.010) for s in panel.symbols], dtype=np.float64)
        env_t_pre = _build_env_tensors(sids_all, ms_all, lbl_pre, sigma_ann_mat, cost_1w_mat, mmr_global, dev)
        env_t_eval = _build_env_tensors(sids_all, ms_all, lbl_all_unsealed, sigma_ann_mat, cost_1w_mat, mmr_global, dev)

        sft_res_list, ppo_res_list = [], []
        h3_sigs: dict[str, list[np.ndarray]] = {t["tier"]: [] for t in LEV_TIERS}
        h4_sigs: dict[str, list[np.ndarray]] = {t["tier"]: [] for t in LEV_TIERS}
        h4_rms: dict[str, list[np.ndarray]] = {t["tier"]: [] for t in LEV_TIERS}

        sft_params, ppo_params = 0, 0
        for sd in SEEDS_P11:
            t_s = time.time()
            sr = train_house_sft_seed(
                xs_all, ms_all, sids_all, lbl_pre, sigma_ann_mat, train_days, val_days,
                device=dev, seed=sd, epochs=12, batch_days=16, lr=3e-4, lambda_asym=1.5,
            )
            sft_params = count_parameters(sr["model"])
            sft_res_list.append({k: v for k, v in sr.items() if k != "model"})
            print(f"      H3 seed={sd}: ep={sr['best_epoch']} vloss={sr['best_val_loss']:.4f} th={sr['ev_thresh']} vsc={sr['val_score']:+.3f} VRAM={sr['peak_vram_mb']:.0f}MB ({time.time()-t_s:.1f}s)", flush=True)

            # Predict H3 across all 4 leverage tiers
            sr["model"].eval()
            with torch.no_grad():
                for ti in LEV_TIERS:
                    lc = torch.tensor([encode_lev_cond(ti["g_max"], ti["sigma_target"], ti["net_cap"])], dtype=torch.float32, device=dev)
                    ev_l = np.full((n_days, n_sym), np.nan, dtype=np.float64)
                    ev_s = np.full((n_days, n_sym), np.nan, dtype=np.float64)
                    for st in range(0, n_days, 32):
                        xb = torch.from_numpy(xs_all[st : st + 32]).to(dev)
                        mb = torch.from_numpy(ms_all[st : st + 32]).to(dev)
                        ev_hat, _ = sr["model"].forward_sft(xb, mb, lc.expand(xb.shape[0], -1))
                        ev_np = ev_hat.cpu().numpy()
                        for li in range(xb.shape[0]):
                            di = st + li
                            ids = sids_all[di]
                            ok = ids >= 0
                            ev_l[di, ids[ok]] = ev_np[li, ok, 0]
                            ev_s[di, ids[ok]] = ev_np[li, ok, 1]
                    h3_sigs[ti["tier"]].append(ev_pair_to_signal(ev_l, ev_s, ev_thresh=sr["ev_thresh"]))

            # Post-train H4_house_ppo from H3_house_sft strictly on Pre-train Train/Val!
            t_p = time.time()
            pr = train_house_ppo_seed(
                sr["model"], sr["ev_thresh"], xs_all, env_t_pre, lbl_pre, sigma_ann_mat, train_days, val_days,
                device=dev, seed=sd, n_iters=10, ppo_epochs=2, lr=5e-5, beta_kl=0.005, chunk_days=64,
            )
            ppo_params = count_parameters(pr["model"])
            ppo_res_list.append({k: v for k, v in pr.items() if k != "model"})
            print(f"      H4 seed={sd}: best_iter={pr['best_iter']} vsc={pr['best_val_score']:+.3f} ({time.time()-t_p:.1f}s)", flush=True)

            # Causal evaluation rollouts separately on Pre-train and Selection (reset equity between slices!)
            for ti in LEV_TIERS:
                s_pre, rm_pre = rollout_rl_signals(pr["model"], xs_all, env_t_eval, pre_days, ti, sr["ev_thresh"], dev)
                s_sel, rm_sel = rollout_rl_signals(pr["model"], xs_all, env_t_eval, sel_days, ti, sr["ev_thresh"], dev)
                s_comb = np.zeros((n_days, n_sym), dtype=np.float64)
                rm_comb = np.ones(n_days, dtype=np.float64)
                s_comb[pre_days] = s_pre[pre_days]
                rm_comb[pre_days] = rm_pre[pre_days]
                s_comb[sel_days] = s_sel[sel_days]
                rm_comb[sel_days] = rm_sel[sel_days]
                h4_sigs[ti["tier"]].append(s_comb)
                h4_rms[ti["tier"]].append(rm_comb)

            if sd == SEEDS_P11[0]:
                torch.save(sr["model"].state_dict(), CKPT_DIR / f"h3_sft_seed{sd}.pt")
                torch.save(pr["model"].state_dict(), CKPT_DIR / f"h4_ppo_seed{sd}.pt")

        # Average 3 seeds & compute RL-vs-SFT movement diagnostics
        npz_dict: dict[str, Any] = {
            "day_ts_ms": day_ts_ms.astype(np.int64),
            "symbols": np.array(panel.symbols, dtype=str),
        }
        rl_diag: dict[str, Any] = {}
        for ti in LEV_TIERS:
            tk = ti["tier"]
            npz_dict[f"sig_H2_{tk}"] = lgbm_preds[f"sig_H2_{tk}"].astype(np.float32)
            s3 = np.mean(h3_sigs[tk], axis=0)
            s4 = np.mean(h4_sigs[tk], axis=0)
            rm4 = np.mean(h4_rms[tk], axis=0)
            npz_dict[f"sig_H3_{tk}"] = s3.astype(np.float32)
            npz_dict[f"sig_H4_{tk}"] = s4.astype(np.float32)
            npz_dict[f"rm_H4_{tk}"] = rm4.astype(np.float32)
            v3 = s3[sel_days].ravel()
            v4 = s4[sel_days].ravel()
            corr34 = float(np.corrcoef(v3, v4)[0, 1]) if (np.std(v3) > 1e-9 and np.std(v4) > 1e-9) else float("nan")
            rl_diag[tk] = {
                "corr_H4_H3_sel": round(corr34, 5),
                "h3_nonzero_frac_sel": round(float(np.mean(np.abs(v3) > 1e-6)), 4),
                "h4_nonzero_frac_sel": round(float(np.mean(np.abs(v4) > 1e-6)), 4),
                "rm_H4_min_sel": round(float(np.min(rm4[sel_days])), 4),
                "rm_H4_max_sel": round(float(np.max(rm4[sel_days])), 4),
                "rm_H4_std_sel": round(float(np.std(rm4[sel_days])), 4),
            }
        assert int(np.max(npz_dict["day_ts_ms"])) < SEALED_CUTOFF_MS
        np.savez_compressed(SIGNALS_NPZ_PATH, **npz_dict)
        train_meta = {
            "train_elapsed_s": round(time.time() - t_tr, 2),
            "device": dev_info,
            "max_val_label_end_ts_ms": max_lbl_end_pre,
            "h3_params": sft_params,
            "h4_params": ppo_params,
            "h2_lgbm_seeds": [{"seed": SEEDS_P11[i], "ev_thresh": lgbm_models[i]["ev_thresh"], "val_score": lgbm_models[i]["val_score"]} for i in range(len(SEEDS_P11))],
            "h3_sft_seeds": sft_res_list,
            "h4_ppo_seeds": ppo_res_list,
            "rl_movement_diag": rl_diag,
        }
        (CKPT_DIR / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
        print(f"      Training finished in {train_meta['train_elapsed_s']:.1f}s -> {SIGNALS_NPZ_PATH}", flush=True)
        print(f"      RL-vs-SFT movement: {json.dumps(rl_diag)}", flush=True)

    # Load saved meta if reusing
    if not train_meta and (CKPT_DIR / "train_meta.json").exists():
        train_meta = json.loads((CKPT_DIR / "train_meta.json").read_text(encoding="utf-8"))

    # [5/8] Evaluate all 16 House variants x 3 tracks x 2 costs
    print("[5/8] Evaluating 16 House variants x 3 tracks x 2 costs...", flush=True)
    engine = BacktestEngine(panel=panel)
    tail_sel = build_tail_shock_market(panel, "selection")
    tail_pre = build_tail_shock_market(panel, "pretrain")
    results_sel, results_pre = [], []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    sig_cache: dict[str, SignalModel] = {}

    for vid in VARIANTS:
        meta = VARIANT_META[vid]
        if meta["model"] == "H1":
            sig_cache[vid] = HouseRuleSignal(abstention_thresh=0.25, name=vid)
        else:
            pref = meta["model"]
            tk = meta["mode"]
            rm_k = f"rm_H4_{tk}" if pref == "H4" else None
            sig_cache[vid] = HouseNPZSignal(vid, str(SIGNALS_NPZ_PATH), f"sig_{pref}_{tk}", rm_key=rm_k)

    max_cons_err = 0.0
    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(trk["equity"], trk["universe"])
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            cost = CostConfig(cost_mult=c_cfg["cost_mult"])
            for vid in VARIANTS:
                meta = VARIANT_META[vid]
                stop_cfg = _make_stop_cfg(meta)
                scfg = StrategyConfig(vid, meta["signal_family"], meta["sigma_target"], meta["g_max"], stop_config=stop_cfg)
                smod = sig_cache[vid]
                rp, _ = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "pretrain", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_pre, atr_arr=atr_24)
                results_pre.append(rp)
                rec_f = (cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"))
                rs, res_s = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "selection", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_sel, atr_arr=atr_24, record_fills=rec_f)
                rs["ex_sol_logg"] = _run_ex_sol(panel, scfg, smod, acct, atr_24) if cname == "taker_1x" else float("nan")
                max_cons_err = max(max_cons_err, abs(float(rs["conservation_err_usdt"])))
                results_sel.append(rs)
                sel_returns[(tid, cname, vid)] = res_s.hourly_net_r.copy()
                if cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    ef = rs["episode_forensics"]
                    ct = rs["crash_tests"]
                    print(
                        f"      Sel {tid:20s} {vid:24s}: PnL=${rs['net_pnl_usdt']:+9.2f} Mo={rs['monthly_comp_return_pct']:+5.2f}% "
                        f"NSR={rs['net_sharpe']:+.3f} DD={rs['max_drawdown_pct']:5.2f}% P30={rs['p_dd30_12m']:.3f}/{rs['p_dd30_12m_tail_rho1']:.3f} "
                        f"SL={rs['stop_exits']:3d} WR={ef.get('win_rate_pct',0):4.1f}% PR={ef.get('payoff_ratio',0):.2f} "
                        f"CorrRuin={ct['correlated_ruin']} AdvRuin={ct['adversarial_ruin']} CPPI={rs['avg_cppi_mult']:.2f}",
                        flush=True,
                    )
    assert max_cons_err < 1e-6, f"Conservation error exceeded 1e-6: {max_cons_err}"

    # [6/8] Matched-leverage Gambler anchors, DSR(762/769/772), paired bootstraps & Gates
    print("[6/8] Computing DSR(762/769/772), paired bootstraps & Gambler comparisons...", flush=True)
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    gambler_anchors: dict[str, Any] = {}
    anchor_res_map: dict[tuple[str, str], np.ndarray] = {}
    for ti in LEV_TIERS:
        tk = ti["tier"]
        for g_name, g_fam, g_cp in (
            ("N4", "n4_btcspill", None),
            ("M10b", "m10b_1m_ppo", DEFAULT_PHASE9_SIGNALS),
            ("C3", "c3_ortho_n4_carry", None),
        ):
            r_g = engine.run(BacktestConfig(StrategyConfig(f"{g_name}_{tk}", g_fam, ti["sigma_target"], ti["g_max"], checkpoint_path=g_cp), acct_10k, "selection", skip_mc=True))
            anchor_res_map[(g_name, tk)] = r_g.hourly_net_r.copy()
            gambler_anchors[f"{g_name}_{tk}"] = {
                "net_pnl_usdt": round(float(r_g.metrics["net_pnl_usdt"]), 2),
                "monthly_comp_return_pct": round(float(r_g.metrics["monthly_comp_return_pct"]), 2),
                "net_sharpe": round(float(r_g.metrics["net_sharpe"]), 3),
                "max_drawdown_pct": round(float(r_g.metrics["max_drawdown_pct"]), 2),
                "max_gross_hourly": round(float(r_g.metrics["max_gross_hourly"]), 3),
                "liquidations": int(r_g.metrics["liquidations"]),
            }
    p1_r = engine.run(BacktestConfig(get_strategy_preset("p1_e6"), acct_10k, "selection", skip_mc=True))

    prior_df = pd.read_parquet(TRIALS_PARQUET)
    san_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
        "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
        "phase7_daily_mtf", "phase8_xasset_gpu", "phase9_rl_posttrain", "phase10_ortho_carry",
    }
    prior_sr = prior_df.loc[prior_df["phase"].isin(san_phases) & (prior_df["slice"] == "selection") & (prior_df["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    assert len(prior_sr) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING}, got {len(prior_sr)}"
    p11_sr_h = [float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0 for rr in sel_returns.values()]
    var_sr_h = float(np.var((prior_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p11_sr_h, ddof=1))

    for r in results_sel:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        r["dsr_k762"] = float(_compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k769"] = float(_compute_dsr(rr, k_trials=K_AUDIT_BASE, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k772"] = float(_compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["psr_k1"] = float(_psr_k1(rr))

    paired_10k: dict[str, Any] = {}
    for ti in LEV_TIERS:
        tk, sf = ti["tier"], ti["suffix"]
        v1 = f"H1_house_rule_{sf}"
        r1 = sel_returns[("acct_10k_top30", "taker_1x", v1)]
        for mk in ("H2", "H3", "H4"):
            vm = f"{MODEL_PREFIX[mk]}_{sf}"
            rm = sel_returns[("acct_10k_top30", "taker_1x", vm)]
            paired_10k[f"{vm}-{v1}"] = paired_block_boot_p4(rm, r1, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11, seed=SEED_P11_BOOT + hash_id_to_int(f"{vm}-H1") % 1000)
        vh3, vh4 = f"H3_house_sft_{sf}", f"H4_house_ppo_{sf}"
        paired_10k[f"{vh4}-{vh3}"] = paired_block_boot_p4(sel_returns[("acct_10k_top30", "taker_1x", vh4)], sel_returns[("acct_10k_top30", "taker_1x", vh3)], block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11, seed=SEED_P11_BOOT + hash_id_to_int(f"{vh4}-H3") % 1000)
    for mk in MODELS:
        v1 = f"{MODEL_PREFIX[mk]}_s12"
        rr1 = sel_returns[("acct_10k_top30", "taker_1x", v1)]
        paired_10k[f"{v1}-P1"] = paired_block_boot_p4(rr1, p1_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11, seed=SEED_P11_BOOT + hash_id_to_int(f"{v1}-P1") % 1000)
        paired_10k[f"{v1}-N4"] = paired_block_boot_p4(rr1, anchor_res_map[("N4", "1x")], block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11, seed=SEED_P11_BOOT + hash_id_to_int(f"{v1}-N4") % 1000)
        paired_10k[f"{v1}-C3"] = paired_block_boot_p4(rr1, anchor_res_map[("C3", "1x")], block_len=BLOCK_LEN_H, n_boot=N_BOOT_P11, seed=SEED_P11_BOOT + hash_id_to_int(f"{v1}-C3") % 1000)

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_sel}
    gates: dict[str, Any] = {}
    for vid in VARIANTS:
        mt = VARIANT_META[vid]
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        gm: dict[str, Any] = {
            "P11-10PCT-10K": "PASS" if (r10["monthly_comp_return_pct"] >= 10.0 and r10["ann_log_growth"] >= TEN_PCT_MO_LOGG and r10["p_dd30_12m"] < 0.05 and (not r10["crash_tests"]["correlated_ruin"]) and r10_2["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0 and (not r10["ruin"])) else "FAIL",
            "P11-10PCT-100": "PASS" if (r100["monthly_comp_return_pct"] >= 10.0 and r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"] > 0.0 and r100["p_dd30_12m"] < 0.05 and r100["ex_sol_logg"] > 0.0 and (not r100["ruin"])) else "FAIL",
        }
        if mt["mode"] in ("2x", "3x", "5x"):
            gn4 = gambler_anchors[f"N4_{mt['mode']}"]
            gm10 = gambler_anchors[f"M10b_{mt['mode']}"]
            safe_ok = (
                r10["p_dd30_12m"] < 0.05 and r10["p_dd30_12m_tail_rho1"] < 0.15
                and (not r10["crash_tests"]["correlated_ruin"])
                and r10["liquidations"] == 0 and (not r10["ruin"])
                and r10_2["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0
                and r10["net_sharpe"] > gn4["net_sharpe"] and r10["net_sharpe"] > gm10["net_sharpe"]
                and r10["max_drawdown_pct"] < gn4["max_drawdown_pct"] and r10["max_drawdown_pct"] < gm10["max_drawdown_pct"]
            )
            gm["P11-HOUSE-SAFETY"] = "PASS" if safe_ok else "FAIL"
        if mt["mode"] == "1x":
            p_p1 = 1.0 - float(paired_10k[f"{vid}-P1"]["p_delta_logg_gt0"])
            p_n4 = 1.0 - float(paired_10k[f"{vid}-N4"]["p_delta_logg_gt0"])
            p_c3 = 1.0 - float(paired_10k[f"{vid}-C3"]["p_delta_logg_gt0"])
            ok1 = (
                p_p1 < 0.05 and p_n4 < 0.05 and p_c3 < 0.05
                and r10["dsr_k762"] >= 0.95 and r10["dsr_k772"] >= 0.95
                and r10["p_dd30_12m"] < 0.05 and r10_2["ann_log_growth"] > 0.0
                and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0 and (not r10["ruin"])
            )
            gm["P11-1X-PROMO"] = "PASS" if ok1 else "FAIL"
        if mt["model"] in ("H2", "H3", "H4"):
            p_h1 = 1.0 - float(paired_10k[f"{vid}-H1_house_rule_{mt['suffix']}"]["p_delta_logg_gt0"])
            ok_e = p_h1 < 0.05
            if mt["model"] == "H4":
                p_h3 = 1.0 - float(paired_10k[f"{vid}-H3_house_sft_{mt['suffix']}"]["p_delta_logg_gt0"])
                ok_e = ok_e or (p_h3 < 0.05)
                gm["p_vs_H3"] = round(p_h3, 4)
            gm["p_vs_H1"] = round(p_h1, 4)
            gm["P11-HOUSE-EDGE"] = "PASS" if ok_e else "FAIL"
        gates[vid] = gm

    # [7/8] Independent NautilusTrader 1.231.0 cross-check on top 1x & top non-ruined 3x/5x House variants
    top_1x = max([f"{MODEL_PREFIX[m]}_s12" for m in MODELS], key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"])
    hi_cands = [v for v in VARIANTS if VARIANT_META[v]["mode"] in ("3x", "5x") and not by_sel[("acct_10k_top30", "taker_1x", v)]["ruin"]]
    top_hi = max(hi_cands, key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"]) if hi_cands else None
    nt_checks: dict[str, Any] = {}
    for vchk in ([top_1x] + ([top_hi] if top_hi else [])):
        mt = VARIANT_META[vchk]
        print(f"[7/8] NautilusTrader cross-check on {vchk} (incl. intrabar stop fills)...", flush=True)
        scfg_chk = StrategyConfig(vchk, mt["signal_family"], mt["sigma_target"], mt["g_max"], stop_config=_make_stop_cfg(mt))
        ntr = run_nautilus_comparison(BacktestConfig(scfg_chk, acct_10k, "selection", skip_mc=True), panel=panel, signal_model=sig_cache[vchk], fill_mode="p_fill")
        nt_checks[vchk] = ntr
        print(f"      NT {vchk}: Custom=${ntr['custom_net_pnl_usdt']:+.2f} | NT=${ntr['nautilus_reconciled_net_pnl_usdt']:+.2f} | Δ={ntr['net_pnl_diff_usdt']:+.2f} ({ntr['net_pnl_diff_pct_of_pnl']:.3f}%) | {'PASS' if ntr['parity_ok_5pct'] else 'FAIL'}", flush=True)

    # [8/8] Atomic append +864 rows to research/trials.parquet
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_trials_append:
        print(f"[8/8] Appending +{EXPECTED_ROWS_APPEND} rows to research/trials.parquet...", flush=True)
        new_rows = []
        tnum = TRIAL_ID_START_NUM - 1
        for r in results_sel:
            notes = (
                f"phase={PHASE_TAG};model={r['model']};mode={r['mode']};cost_regime={r['cost_regime']};"
                f"g_max={r['g_max']:.1f};net_cap={r['net_cap']:.1f};K_nominal_sel={K_NOMINAL_EXITING};"
                f"K_audit_base={K_AUDIT_BASE};K_audit_grid={K_AUDIT_EXITING};dsr_k769={r['dsr_k769']:.4f};"
                f"dsr_k772={r['dsr_k772']:.4f};psr_k1={r['psr_k1']:.4f};monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
                f"stop_exits={r['stop_exits']};avg_cppi={r['avg_cppi_mult']:.3f};liquidations={r['liquidations']};"
                f"ruin={r['ruin']};p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f}"
            )
            m_vals = {
                "net_log_growth_ann": (r["ann_log_growth"], float("nan"), float("nan")),
                "net_sharpe": (r["net_sharpe"], r["net_sharpe_ci_low"], r["net_sharpe_ci_high"]),
                "gross_sharpe": (r["gross_sharpe"], float("nan"), float("nan")),
                "net_pnl_usdt": (r["net_pnl_usdt"], float("nan"), float("nan")),
                "max_drawdown_pct": (r["max_drawdown_pct"], float("nan"), float("nan")),
                "p_dd30_12m": (r["p_dd30_12m"], float("nan"), float("nan")),
                "turnover_rt_per_yr": (r["turnover_rt_per_yr"], float("nan"), float("nan")),
                "avg_cost_bps_rt": (r["avg_cost_bps_rt"], float("nan"), float("nan")),
                "dsr_running": (r["dsr_k762"], float("nan"), float("nan")),
            }
            for mn, (mv, cl, ch) in m_vals.items():
                tnum += 1
                new_rows.append({
                    "trial_id": f"P11-{tnum:04d}", "phase": PHASE_TAG, "date_utc": date_str,
                    "author": "ml_engineer", "variant_name": f"{r['variant_id']}_{r['cost_regime']}",
                    "universe": r["universe"], "account_size_usdt": r["equity_start_usdt"], "slice": "selection",
                    "metric_name": mn, "metric_value": float(mv), "ci_low": float(cl), "ci_high": float(ch),
                    "status": "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k762"] < 0.50 else "PASS_DSR"),
                    "notes": notes, "code_ref": "research/phase11/run_phase11_house.py",
                })
        assert len(new_rows) == EXPECTED_ROWS_APPEND
        append_trials_rows(normalise_trials_frame(pd.DataFrame(new_rows, columns=TRIALS_COLUMNS)), path=TRIALS_PARQUET)
        rows_after = count_trials_rows(TRIALS_PARQUET)
        assert rows_after == EXPECTED_TRIALS_AFTER, f"Expected {EXPECTED_TRIALS_AFTER}, got {rows_after}"
    else:
        rows_after = rows_before

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "prereg_sha256": prereg_sha,
        "training_meta": train_meta,
        "gambler_anchors_10k_sel": gambler_anchors,
        "paired_diffs_10k_sel": paired_10k,
        "gates": gates,
        "nautilus_checks": nt_checks,
        "max_conservation_err_usdt": max_cons_err,
        "multiple_testing": {"rows_before": rows_before, "rows_after": rows_after, "rows_appended": rows_after - rows_before, "k_nominal": K_NOMINAL_EXITING, "k_audit_base": K_AUDIT_BASE, "k_audit_grid": K_AUDIT_EXITING, "var_sr_hourly": var_sr_h},
        "results_selection": results_sel,
        "results_pretrain": results_pre,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Comprehensive markdown report covering ALL mandatory tables
    lines = [
        "# Phase 11 Report — 'The House': Leverage-Aware & Asymmetric Stop-Loss Training",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}` (`elapsed {payload['elapsed_s']:.1f}s`)",
        f"- **Prereg SHA-256:** `{prereg_sha}` (`PASS`)",
        f"- **Multiple-Testing Ledger:** `{rows_before} -> {rows_after}` (`K_nominal={K_NOMINAL_EXITING}`, `K_audit_base={K_AUDIT_BASE}`, `K_audit_grid={K_AUDIT_EXITING}`)",
        f"- **Max Conservation Error:** `{max_cons_err:.3e} USDT` (`< 1e-6` `PASS`)",
        "",
        "## Selection OOS — `$10,000 top30_pit` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Net SR | Max DD | `P30` Base/`ρ=1` | SL Exits | WR | PR | Fund `$` | `ex-SOL` | `ex-23-03` | `2×` LogG | `DSR(762/769/772)` | `PSR1` | Corr/Adv `-30%` | Safety |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |",
    ]
    for vid in VARIANTS:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        ef = r1["episode_forensics"]
        ct = r1["crash_tests"]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['net_sharpe']:+.3f}` | `{r1['max_drawdown_pct']:.2f}%` | "
            f"`{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `{r1['stop_exits']}` | `{ef.get('win_rate_pct',0):.1f}%` | `{ef.get('payoff_ratio',0):.2f}` | "
            f"`${r1['funding_income_usdt']:+,.0f}` | `{r1['ex_sol_logg']:+.3f}` | `{r1['ex_2023_03_logg']:+.3f}` | `{r2['ann_log_growth']:+.4f}` | "
            f"`{r1['dsr_k762']*100:.2f}/{r1['dsr_k769']*100:.2f}/{r1['dsr_k772']*100:.2f}%` | `{r1['psr_k1']*100:.1f}%` | "
            f"`{'RUIN' if ct['correlated_ruin'] else 'OK'}/{'RUIN' if ct['adversarial_ruin'] else 'OK'}` | `{gates[vid].get('P11-HOUSE-SAFETY','—')}` |"
        )
    lines.extend([
        "",
        "## Selection OOS — `$100 alt5_pit_nosurv` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Max DD | `P30` Base/`ρ=1` | `$2/mo` Net | SL Exits | WR | PR | `ex-SOL` | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for vid in VARIANTS:
        r1 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        ef = r1["episode_forensics"]
        f2 = r1["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['max_drawdown_pct']:.1f}%` | "
            f"`{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `${f2:+.2f}` | `{r1['stop_exits']}` | `{ef.get('win_rate_pct',0):.1f}%` | `{ef.get('payoff_ratio',0):.2f}` | "
            f"`{r1['ex_sol_logg']:+.3f}` | `{gates[vid]['P11-10PCT-100']}` |"
        )
    lines.extend(["", "## Selection OOS — `$1,000 top30_pit` (`taker_1x`)", "", "| Variant | Net PnL | Mo Comp | Net SR | Max DD | `P30` Base |", "| :--- | ---: | ---: | ---: | ---: | ---: |"])
    for vid in VARIANTS:
        r1 = by_sel[("acct_1k_top30", "taker_1x", vid)]
        lines.append(f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['net_sharpe']:+.3f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']:.3f}` |")
    lines.extend(["", "## NautilusTrader `1.231.0` Parity (`p_fill`, incl. Intrabar Stops)", "", "| Variant | Custom PnL | NT Reconciled | `Δ` (`%`) | Fills | Parity `<= 5%` |", "| :--- | ---: | ---: | ---: | ---: | :---: |"])
    for vk, nv in nt_checks.items():
        lines.append(f"| `{vk}` | `${nv['custom_net_pnl_usdt']:+,.2f}` | `${nv['nautilus_reconciled_net_pnl_usdt']:+,.2f}` | `${nv['net_pnl_diff_usdt']:+.2f}` (`{nv['net_pnl_diff_pct_of_pnl']:.3f}%`) | `{nv['n_fills_nautilus']}` | `{'PASS' if nv['parity_ok_5pct'] else 'FAIL'}` |")
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
