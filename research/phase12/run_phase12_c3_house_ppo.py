"""Phase 12 — ``C3 + H4_house_ppo`` Hybrid & Causal Walk-Forward Post-Trained Execution Intervals.

Strictly implements locked ``research/phase12/phase12_preregistration.md``
(SHA-256 verified at runtime).

Hard rules:
- Zero reads of Purge Gap 2 / Final (>= 2023-12-18 00:00:00Z).
- Zero Open Interest (OI), zero live orders, zero exchange keys.
- Zero human Selection peek during initial labeling, training, or early stopping.
- ``K2/K3/K4`` then use ONLY pre-registered causal 30-day walk-forward updates on matured
  labels (``label_end_ts + 24h embargo <= update_ts``); K4 shares K3's trained policy/signal
  arrays and differs only by disabling external CPPI at execution.
- Exact max_hold_h=24 for evaluation rollouts (no RT-P11-02 peek).
- Exact +864 rows appended to research/trials.parquet (7,911 -> 8,775; K_nom=858, K_base=865, K_grid=868).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from trade.signals.c3_house_ppo import (
    P12_LEV_TIERS,
    SL_GRID,
    WALK_BM_STD,
    WALK_CHUNK_DAYS,
    WALK_EMBARGO_MS,
    WALK_HOLDOUT_DAYS,
    WALK_LR,
    WALK_PPO_EPOCHS,
    WALK_RM_STD,
    WALK_SL_STD,
    WALK_UPDATE_EVERY_DAYS,
    WALK_UPDATE_ITERS,
    WALK_WINDOW_DAYS,
    C3HouseNPZSignal,
    C3HousePPOTransformer,
    build_walkforward_schedule,
    count_parameters,
    rollout_c3_house_signals,
    rollout_walkforward_c3_house_signals,
    train_c3_house_ppo_seed,
)
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.house_features import build_house_features_16
from trade.signals.house_rl_transformer import _precompute_packed_days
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
from research.phase11.run_phase11_house import (
    _crash_tests_30pct,
    _episode_forensics_from_fills,
    _ex_ablation_logg,
    assert_zero_oi_panel,
)
from research.pipeline.artifacts import (
    TRIALS_COLUMNS,
    append_trials_rows,
    count_trials_rows,
    normalise_trials_frame,
)

# ---------------------------------------------------------------------------
# Phase 12 Locked Constants
# ---------------------------------------------------------------------------

PHASE12_DIR = Path(__file__).resolve().parent
CKPT_DIR = PHASE12_DIR / "checkpoints"
PREREG_PATH = PHASE12_DIR / "phase12_preregistration.md"
PREREG_SHA_PATH = PHASE12_DIR / "phase12_preregistration.sha256"
SIGNALS_NPZ_PATH = CKPT_DIR / "signals_phase12.npz"
EVAL_CACHE_DIR = PHASE12_DIR / "eval_cache"
RESULTS_JSON_PATH = PHASE12_DIR / "phase12_results.json"
REPORT_MD_PATH = PHASE12_DIR / "phase12_report.md"

PHASE_TAG = "phase12_c3_house_ppo"
SEEDS_P12: tuple[int, ...] = (20261201, 20261202, 20261203)
SEED_P12_BOOT: int = 20261211
SEED_P12_MC_DD: int = 20261212
N_BOOT_P12: int = 10_000

EXPECTED_TRIALS_BEFORE: int = 7911
EXPECTED_ROWS_APPEND: int = 864
EXPECTED_TRIALS_AFTER: int = 8775
TRIAL_ID_START_NUM: int = 7912
K_NOMINAL_ENTERING: int = 762
K_NOMINAL_EXITING: int = 858
K_AUDIT_BASE: int = 865
K_AUDIT_EXITING: int = 868
TEN_PCT_MO_LOGG: float = 12.0 * math.log(1.10)
NINE_PCT_MO_LOGG: float = 12.0 * math.log(1.09)

TRAIN_START_MS = int(pd.Timestamp("2021-01-01T00:00:00Z").value // 1_000_000)
TRAIN_END_MS = int(pd.Timestamp("2022-04-30T23:59:59Z").value // 1_000_000)
VAL_START_MS = int(pd.Timestamp("2022-05-04T00:00:00Z").value // 1_000_000)
VAL_END_MS = int(pd.Timestamp("2022-10-08T23:59:59Z").value // 1_000_000)

MODELS: tuple[str, ...] = ("K1", "K2", "K3", "K4")
MODEL_PREFIX: dict[str, str] = {
    "K1": "K1_c3_house_static",
    "K2": "K2_c3_intervals_ppo",
    "K3": "K3_c3_full_ppo",
    "K4": "K4_c3_full_ppo_nocppi",
}
MODEL_FAM: dict[str, str] = {
    "K1": "k1_c3_house_static",
    "K2": "k2_c3_intervals_ppo",
    "K3": "k3_c3_full_ppo",
    "K4": "k4_c3_full_ppo_nocppi",
}

VARIANTS: list[str] = []
VARIANT_META: dict[str, dict[str, Any]] = {}
for _m in MODELS:
    for _ti in P12_LEV_TIERS:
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
            "use_cppi": _m != "K4",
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
        raise RuntimeError(f"Phase 12 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def _make_stop_cfg(meta: dict[str, Any]) -> StopConfig:
    if meta["use_cppi"]:
        return StopConfig(
            sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
            cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=float(meta["net_cap"]),
        )
    return StopConfig(
        sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
        cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=float(meta["net_cap"]),
    )


def _pack_3grid_env(
    sids_all: np.ndarray,
    ms_all: np.ndarray,
    lbl_grid: dict[float, dict[str, np.ndarray]],
    sigma_ann_mat: np.ndarray,
    cost_1w_mat: np.ndarray,
    mmr_global: np.ndarray,
    dev: torch.device,
) -> dict[str, Any]:
    n_days, max_k = sids_all.shape
    sa_p = np.full((n_days, max_k), 0.50, dtype=np.float32)
    c_p = np.full((n_days, max_k), 0.00125, dtype=np.float32)
    lm_p = np.ones((n_days, max_k), dtype=bool)
    rl_g, rs_g, sl_g, ss_g = {}, {}, {}, {}
    for sl_m in SL_GRID:
        lbl = lbl_grid[sl_m]
        rl_p = np.zeros((n_days, max_k), dtype=np.float32)
        rs_p = np.zeros((n_days, max_k), dtype=np.float32)
        stl_p = np.zeros((n_days, max_k), dtype=bool)
        sts_p = np.zeros((n_days, max_k), dtype=bool)
        for di in range(n_days):
            ids = sids_all[di]
            ok = ids >= 0
            g = ids[ok]
            if sl_m == SL_GRID[0]:
                sa_p[di, ok] = np.maximum(np.nan_to_num(sigma_ann_mat[di, g], nan=0.50), 0.10)
                c_p[di, ok] = np.nan_to_num(cost_1w_mat[di, g], nan=0.00125)
            rl_p[di, ok] = np.clip(np.nan_to_num(lbl["ret_24h_long_stopped"][di, g], nan=0.0), -0.80, 2.0)
            rs_p[di, ok] = np.clip(np.nan_to_num(lbl["ret_24h_short_stopped"][di, g], nan=0.0), -0.80, 2.0)
            stl_p[di, ok] = lbl["stopped_long_24h"][di, g]
            sts_p[di, ok] = lbl["stopped_short_24h"][di, g]
            lm_p[di, ok] &= ms_all[di, ok] & lbl["valid_long"][di, g] & lbl["valid_short"][di, g]
        rl_g[sl_m] = torch.from_numpy(rl_p).to(dev)
        rs_g[sl_m] = torch.from_numpy(rs_p).to(dev)
        sl_g[sl_m] = torch.from_numpy(stl_p).to(dev)
        ss_g[sl_m] = torch.from_numpy(sts_p).to(dev)
    return {
        "sigma_ann": torch.from_numpy(sa_p).to(dev),
        "cost_1w": torch.from_numpy(c_p).to(dev),
        "obs_mask": torch.from_numpy(ms_all).to(dev),
        "label_mask": torch.from_numpy(lm_p).to(dev),
        "sym_ids": torch.from_numpy(sids_all).to(dev),
        "mmr_vec": torch.from_numpy(mmr_global.astype(np.float32)).to(dev),
        "ret_long_grid": rl_g,
        "ret_short_grid": rs_g,
        "stp_long_grid": sl_g,
        "stp_short_grid": ss_g,
    }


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
        rr, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P12,
        seed=SEED_P12_BOOT + (hash_id_to_int(f"{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
    )
    ruin = bool(m["ruin"])
    if ruin:
        p30_base, p30_rho1 = 1.0, 1.0
    else:
        mc_b = mc_dd_diagnostics(
            rr, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P12_MC_DD + (hash_id_to_int(f"base|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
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
            seed=SEED_P12_MC_DD + (hash_id_to_int(f"rho1|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_rho1 = float(mc_t["p_dd30_12m"])
    ts_sl = panel.ts_ms[s_idx : e_idx + 1]
    ex_23_03 = _ex_ablation_logg(rr, ts_sl, "2023-03") if bt_cfg.slice_name == "selection" else float("nan")
    meta = VARIANT_META[variant_id]
    max_net = float(m.get("max_abs_net_hourly", m["max_gross_hourly"]))
    return {
        "variant_id": variant_id, "model": meta["model"], "mode": meta["mode"],
        "g_max": meta["g_max"], "net_cap": meta["net_cap"], "use_cppi": meta["use_cppi"],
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
        "avg_risk_mult": float(m.get("avg_risk_mult", 1.0)), "avg_band_mult": float(m.get("avg_band_mult", 1.0)),
        "avg_sl_atr_mult": float(m.get("avg_sl_atr_mult", 10.0)), "stop_exits": int(m.get("stop_exits", 0)),
        "min_eq_mm_ratio": m["min_margin_ratio_eq_over_mm"],
        "fees_usdt": float(m["fees_usdt"]), "spread_usdt": float(m["spread_usdt"]),
        "slippage_usdt": float(m["slippage_usdt"]), "funding_income_usdt": float(m["funding_income_usdt"]),
        "price_pnl_usdt": float(m["price_pnl_usdt"]), "conservation_err_usdt": float(m["conservation_err_usdt"]),
        "n_trades": int(m["n_trades"]), "n_rejected_orders": int(m["n_rejected_orders"]),
        "ex_2023_03_logg": ex_23_03, "fixed_cost_scenarios": m["fixed_cost_scenarios"],
        "crash_tests": _crash_tests_30pct(m["max_gross_hourly"], max_net, meta["g_max"]),
        "episode_forensics": _episode_forensics_from_fills(res, panel, s_idx) if record_fills else {},
    }, res


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


_EVAL_W: dict[str, Any] = {}


def _eval_worker_init() -> None:
    p = load_unsealed_panel()
    assert_unsealed(p.ts_ms, "phase12_eval_worker")
    assert_zero_oi_panel(p)
    atr = compute_atr_same_epoch(p, window=24, min_valid=18)
    _EVAL_W.clear()
    _EVAL_W.update({
        "panel": p,
        "atr": atr,
        "engine": BacktestEngine(panel=p),
        "tail": build_tail_shock_market(p, "selection"),
    })


def _worker_signal_model(vid: str) -> SignalModel:
    meta = VARIANT_META[vid]
    if meta["model"] == "K1":
        return OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name=vid)
    return C3HouseNPZSignal(vid, str(SIGNALS_NPZ_PATH), meta["mode"], meta["model"])


def _eval_phase12_task(task: tuple[Any, ...]) -> tuple[dict[str, Any], np.ndarray]:
    tid, equity, universe, cname, cmult, vid, record_fills, do_ex_sol, resume_eval = task
    cache = EVAL_CACHE_DIR / f"cfg__{tid}__{cname}__{vid}.npz"
    if resume_eval and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return json.loads(str(z["rs_json"].item())), np.asarray(z["hourly"], dtype=np.float64)
    panel = _EVAL_W["panel"]
    meta = VARIANT_META[vid]
    acct = AccountConfig(float(equity), str(universe))
    cost = CostConfig(cost_mult=float(cmult))
    scfg = StrategyConfig(vid, meta["signal_family"], meta["sigma_target"], meta["g_max"], stop_config=_make_stop_cfg(meta))
    smod = _worker_signal_model(vid)
    rs, res = _run_diag_bt(
        _EVAL_W["engine"], panel,
        BacktestConfig(scfg, acct, "selection", cost=cost, skip_mc=True), smod,
        variant_id=vid, track_id=tid, cost_regime=cname,
        tail_ctx=_EVAL_W["tail"], atr_arr=_EVAL_W["atr"], record_fills=bool(record_fills),
    )
    rs["ex_sol_logg"] = _run_ex_sol(panel, scfg, smod, acct, _EVAL_W["atr"]) if do_ex_sol else float("nan")
    hourly = np.asarray(res.hourly_net_r, dtype=np.float64)
    _atomic_savez(cache, rs_json=np.array(json.dumps(rs, default=_json_default)), hourly=hourly)
    return rs, hourly


def _eval_anchor_task(task: tuple[Any, ...]) -> tuple[dict[str, Any], np.ndarray]:
    key, gn, gf, gc, sigma, g_max, tk, resume_eval = task
    cache = EVAL_CACHE_DIR / f"anchor__{key}.npz"
    if resume_eval and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return json.loads(str(z["meta_json"].item())), np.asarray(z["hourly"], dtype=np.float64)
    acct = AccountConfig(10_000.0, "top30_pit")
    scfg = StrategyConfig(f"{gn}_{tk}", gf, float(sigma), float(g_max), checkpoint_path=gc)
    rg = _EVAL_W["engine"].run(BacktestConfig(scfg, acct, "selection", skip_mc=True))
    m = rg.metrics
    meta = {
        "net_pnl_usdt": round(float(m["net_pnl_usdt"]), 2),
        "monthly_comp_return_pct": round(float(m["monthly_comp_return_pct"]), 2),
        "net_sharpe": round(float(m["net_sharpe"]), 3),
        "max_drawdown_pct": round(float(m["max_drawdown_pct"]), 2),
        "max_gross_hourly": round(float(m["max_gross_hourly"]), 3),
    }
    hourly = np.asarray(rg.hourly_net_r, dtype=np.float64)
    _atomic_savez(cache, meta_json=np.array(json.dumps(meta)), hourly=hourly)
    return meta, hourly


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 12 C3+H4_house_ppo hybrid evaluation.")
    ap.add_argument("--skip-trials-append", action="store_true")
    ap.add_argument("--reuse-signals", action="store_true")
    ap.add_argument("--resume-ckpt", action="store_true", help="Resume from identical-prereg initial checkpoints / per-seed walk-forward caches if present.")
    ap.add_argument("--eval-workers", type=int, default=3, help="Parallel worker processes for blind Selection evaluation (default 3).")
    ap.add_argument("--resume-eval", action="store_true", help="Reuse per-config evaluation caches in research/phase12/eval_cache.")
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 12: C3 + H4_house_ppo Hybrid & RL Post-Trained Execution Intervals ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/8] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE}, got {rows_before}"

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase12_c3_house_ppo")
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

    c3_sig_obj = OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name="c3_base_p12")
    active_mat = np.zeros((n_days, n_sym), dtype=bool)
    sigma_ann_mat = np.full((n_days, n_sym), 0.50, dtype=np.float64)
    cost_1w_mat = np.full((n_days, n_sym), 0.00125, dtype=np.float64)
    c3_mat = np.zeros((n_days, n_sym), dtype=np.float64)
    for di, t in enumerate(day_idxs):
        ti = int(t)
        active_mat[di] = np.asarray(panel.in_top30[ti], dtype=bool) & np.asarray(panel.present[ti], dtype=bool) & np.isfinite(panel.p_fill[ti]) & (panel.p_fill[ti] > 0.0)
        u_idxs = np.flatnonzero(active_mat[di])
        if len(u_idxs) > 0:
            so = c3_sig_obj.signal_at(panel, ti, u_idxs, panel.can_hold_next_top30)
            if len(so.idxs) > 0:
                c3_mat[di, so.idxs] = np.clip(so.signals, -1.0, 1.0)
        s7 = np.asarray(panel.sigma_720[ti], dtype=np.float64)
        sigma_ann_mat[di] = np.where(np.isfinite(s7) & (s7 > 0.0), np.maximum(s7 * math.sqrt(HOURS_PER_YEAR), 0.10), 0.50)
        for g in u_idxs:
            c1, _, _, _ = compute_exit_cost_components(float(panel.tier_half_spread_bps[ti, g]), float(panel.tier_base_slip_bps[ti, g]), float(s7[g]) if math.isfinite(s7[g]) else 0.01, 1.0)
            cost_1w_mat[di, g] = c1

    train_meta: dict[str, Any] = {}
    if args.reuse_signals and SIGNALS_NPZ_PATH.exists():
        print(f"[3/8] Reusing locked signals from {SIGNALS_NPZ_PATH}", flush=True)
    else:
        print(f"[3/8] Computing 3-grid max_hold_h=24 catastrophe-stop labels (SL in {SL_GRID}, Train={len(train_days)}d, Purge=3d, Val={len(val_days)}d)...", flush=True)
        lbl_pre_g, lbl_eval_g = {}, {}
        max_lbl_end_pre = 0
        for sl_m in SL_GRID:
            sc_l = StopConfig(sl_atr_mult=sl_m, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, net_cap=1.0)
            lbl_p = compute_asymmetric_barrier_labels(panel, sc_l, day_indices=day_idxs, max_hold_h=24, max_bar_idx=panel.pretrain_end_idx, atr_arr=atr_24)
            me = int(np.max(lbl_p["label_end_ts_ms"][val_days]))
            assert me <= PRETRAIN_LAST_H24_MS, f"Purge leak on SL={sl_m}: {me} > {PRETRAIN_LAST_H24_MS}"
            max_lbl_end_pre = max(max_lbl_end_pre, me)
            lbl_pre_g[sl_m] = lbl_p
            # RT-P11-02 fixed: strictly max_hold_h=24 for causal equity/cooldown evaluation rollouts
            lbl_e = compute_asymmetric_barrier_labels(panel, sc_l, day_indices=day_idxs, max_hold_h=24, max_bar_idx=panel.sel_end_idx, atr_arr=atr_24)
            assert int(np.max(lbl_e["label_end_ts_ms"])) < SEALED_CUTOFF_MS
            lbl_eval_g[sl_m] = lbl_e
        print(f"      Purge verified: max Val label_end_ts_ms = {max_lbl_end_pre} <= {PRETRAIN_LAST_H24_MS}", flush=True)

        xs_all, ms_all, sids_all = _precompute_packed_days(x_std_16, day_idxs, active_mat, max_coins=30)
        c3_packed = np.zeros((n_days, sids_all.shape[1]), dtype=np.float32)
        for di in range(n_days):
            ids = sids_all[di]
            ok = ids >= 0
            c3_packed[di, ok] = c3_mat[di, ids[ok]]
        mmr_global = np.array([symbol_mmr(s, 0.005, 0.010) for s in panel.symbols], dtype=np.float64)
        env_t_pre = _pack_3grid_env(sids_all, ms_all, lbl_pre_g, sigma_ann_mat, cost_1w_mat, mmr_global, dev)
        env_t_eval = _pack_3grid_env(sids_all, ms_all, lbl_eval_g, sigma_ann_mat, cost_1w_mat, mmr_global, dev)
        # Walk-forward pools use strictly matured, unsealed labels only.
        label_end_ms_all = np.asarray(lbl_eval_g[SL_GRID[1]]["label_end_ts_ms"], dtype=np.int64)
        valid_day_mask_wf = env_t_eval["label_mask"].detach().cpu().numpy().any(axis=1)
        history_days_wf = np.union1d(pre_days, sel_days).astype(np.int64)

        print("[4/8] Training K2 (intervals-only PPO, 3 seeds) & K3 (full C3+House PPO, 3 seeds) on RX 7800 XT GPU + 30d causal walk-forward updates...", flush=True)
        t_tr = time.time()
        npz_dict: dict[str, Any] = {"day_ts_ms": day_ts_ms.astype(np.int64), "symbols": np.array(panel.symbols, dtype=str)}
        seed_logs: dict[str, Any] = {"K2": [], "K3": []}
        walkforward_meta: dict[str, Any] = {}
        int_diags: dict[str, Any] = {}
        n_params_k2 = n_params_k3 = 0

        for mode_key, int_only, prefixes in (("K2", True, ("K2",)), ("K3", False, ("K3",))):
            acc: dict[str, dict[str, list[np.ndarray]]] = {p: {t["tier"]: [] for t in P12_LEV_TIERS} for p in prefixes}
            acc_rm = {p: {t["tier"]: [] for t in P12_LEV_TIERS} for p in prefixes}
            acc_bm = {p: {t["tier"]: [] for t in P12_LEV_TIERS} for p in prefixes}
            acc_sl = {p: {t["tier"]: [] for t in P12_LEV_TIERS} for p in prefixes}
            for sd in SEEDS_P12:
                ts0 = time.time()
                cache_npz = CKPT_DIR / f"wf_{mode_key.lower()}_seed{sd}.npz"
                cache_json = CKPT_DIR / f"wf_{mode_key.lower()}_seed{sd}.json"
                if args.resume_ckpt and cache_npz.exists() and cache_json.exists():
                    cmeta = json.loads(cache_json.read_text(encoding="utf-8"))
                    wf_summary = cmeta["walkforward"]
                    seed_logs[mode_key].append(cmeta["seed_log"])
                    walkforward_meta[f"{mode_key}_seed{sd}"] = wf_summary
                    with np.load(cache_npz, allow_pickle=False) as cz:
                        for pref in prefixes:
                            for ti in P12_LEV_TIERS:
                                tk = ti["tier"]
                                acc[pref][tk].append(np.asarray(cz[f"sig_{tk}"], dtype=np.float64))
                                acc_rm[pref][tk].append(np.asarray(cz[f"rm_{tk}"], dtype=np.float64))
                                acc_bm[pref][tk].append(np.asarray(cz[f"bm_{tk}"], dtype=np.float64))
                                acc_sl[pref][tk].append(np.asarray(cz[f"sl_{tk}"], dtype=np.float64))
                    print(f"      {mode_key} seed={sd}: RESUMED cached walk-forward artifacts ({time.time()-ts0:.1f}s)", flush=True)
                    continue
                warm = CKPT_DIR / f"{mode_key.lower()}_ppo_seed{sd}.pt"
                if args.resume_ckpt and warm.exists():
                    model = C3HousePPOTransformer(intervals_only=int_only).to(dev)
                    model.load_state_dict(torch.load(warm, map_location=dev))
                    tr = {"model": model, "n_params": count_parameters(model), "best_iter": -1, "best_val_score": float("nan"), "history": [{"iter": -1, "resumed_initial": True}], "resumed_initial": True}
                else:
                    tr = train_c3_house_ppo_seed(
                        xs_all, c3_packed, env_t_pre, train_days, val_days,
                        device=dev, seed=sd, intervals_only=int_only,
                        n_iters=14, ppo_epochs=2, lr=8e-5, beta_kl=0.008, chunk_days=64,
                    )
                if mode_key == "K2":
                    n_params_k2 = tr["n_params"]
                else:
                    n_params_k3 = tr["n_params"]
                # Causal walk-forward post-train updates inside Selection on matured labels only (Sec 3.5).
                schedule = build_walkforward_schedule(
                    tr["model"], xs_all, c3_packed, env_t_eval, day_ts_ms, label_end_ms_all,
                    history_days_wf, sel_days, device=dev, seed=sd, intervals_only=int_only,
                    valid_day_mask=valid_day_mask_wf,
                )
                wf_summary = {
                    "n_updates": int(schedule["n_updates"]),
                    "n_accepted": int(schedule["n_accepted"]),
                    "final_state_sha256": schedule["final_state_sha256"],
                    "logs": schedule["logs"],
                }
                walkforward_meta[f"{mode_key}_seed{sd}"] = wf_summary
                bv = float(tr["best_val_score"])
                seed_log_entry = {
                    "seed": sd, "best_iter": tr["best_iter"],
                    "best_val_score": round(bv, 4) if math.isfinite(bv) else None,
                    "last_hist": tr["history"][-1], "walkforward": wf_summary,
                    "resumed_initial": bool(tr.get("resumed_initial", False)),
                }
                seed_logs[mode_key].append(seed_log_entry)
                print(
                    f"      {mode_key} seed={sd}: best_iter={tr['best_iter']} vsc={bv:+.4f} "
                    f"wf_updates={wf_summary['n_updates']} wf_accepted={wf_summary['n_accepted']} ({time.time()-ts0:.1f}s)",
                    flush=True,
                )
                seed_cache: dict[str, np.ndarray] = {}
                for pref in prefixes:
                    for ti in P12_LEV_TIERS:
                        tk = ti["tier"]
                        rp = rollout_c3_house_signals(tr["model"], xs_all, c3_packed, env_t_eval, pre_days, ti, dev, use_cppi=True)
                        rs = rollout_walkforward_c3_house_signals(
                            tr["model"], schedule["checkpoints"], xs_all, c3_packed, env_t_eval,
                            sel_days, ti, dev, use_cppi=True,
                        )
                        sc, rmc, bmc, slc = np.zeros((n_days, n_sym)), np.ones(n_days), np.ones(n_days), np.full(n_days, 10.0)
                        for idxs, bd in ((pre_days, rp), (sel_days, rs)):
                            sc[idxs] = bd["sig"][idxs]
                            rmc[idxs] = bd["rm"][idxs]
                            bmc[idxs] = bd["bm"][idxs]
                            slc[idxs] = bd["sl"][idxs]
                        acc[pref][tk].append(sc)
                        acc_rm[pref][tk].append(rmc)
                        acc_bm[pref][tk].append(bmc)
                        acc_sl[pref][tk].append(slc)
                        seed_cache[f"sig_{tk}"] = sc.astype(np.float32)
                        seed_cache[f"rm_{tk}"] = rmc.astype(np.float32)
                        seed_cache[f"bm_{tk}"] = bmc.astype(np.float32)
                        seed_cache[f"sl_{tk}"] = slc.astype(np.float32)
                np.savez_compressed(cache_npz, **seed_cache)
                cache_json.write_text(json.dumps({"seed_log": seed_log_entry, "walkforward": wf_summary}, indent=2), encoding="utf-8")
                torch.save(tr["model"].state_dict(), CKPT_DIR / f"{mode_key.lower()}_ppo_seed{sd}.pt")
                torch.save(schedule["final_state"], CKPT_DIR / f"{mode_key.lower()}_ppo_seed{sd}_walkfinal.pt")

            write_prefixes = tuple(prefixes) + (("K4",) if mode_key == "K3" else ())
            for p_src in prefixes:
                for p_dst in ((p_src, "K4") if (mode_key == "K3" and p_src == "K3") else (p_src,)):
                    if p_dst != p_src:
                        acc[p_dst] = {t["tier"]: list(acc[p_src][t["tier"]]) for t in P12_LEV_TIERS}
                        acc_rm[p_dst] = {t["tier"]: list(acc_rm[p_src][t["tier"]]) for t in P12_LEV_TIERS}
                        acc_bm[p_dst] = {t["tier"]: list(acc_bm[p_src][t["tier"]]) for t in P12_LEV_TIERS}
                        acc_sl[p_dst] = {t["tier"]: list(acc_sl[p_src][t["tier"]]) for t in P12_LEV_TIERS}
            for pref in write_prefixes:
                for ti in P12_LEV_TIERS:
                    tk = ti["tier"]
                    msig = np.mean(acc[pref][tk], axis=0)
                    mrm = np.mean(acc_rm[pref][tk], axis=0)
                    mbm = np.mean(acc_bm[pref][tk], axis=0)
                    msl = np.mean(acc_sl[pref][tk], axis=0)
                    npz_dict[f"sig_{pref}_{tk}"] = msig.astype(np.float32)
                    npz_dict[f"rm_{pref}_{tk}"] = mrm.astype(np.float32)
                    npz_dict[f"bm_{pref}_{tk}"] = mbm.astype(np.float32)
                    npz_dict[f"sl_{pref}_{tk}"] = msl.astype(np.float32)
                    v_c3 = c3_mat[sel_days].ravel()
                    v_m = msig[sel_days].ravel()
                    corr = float(np.corrcoef(v_c3, v_m)[0, 1]) if (np.std(v_c3) > 1e-9 and np.std(v_m) > 1e-9) else float("nan")
                    int_diags[f"{pref}_{tk}"] = {
                        "corr_vs_C3": round(corr, 5),
                        "rm_min_mean_max_std": [round(float(np.min(mrm[sel_days])), 3), round(float(np.mean(mrm[sel_days])), 3), round(float(np.max(mrm[sel_days])), 3), round(float(np.std(mrm[sel_days])), 4)],
                        "bm_min_mean_max_std": [round(float(np.min(mbm[sel_days])), 3), round(float(np.mean(mbm[sel_days])), 3), round(float(np.max(mbm[sel_days])), 3), round(float(np.std(mbm[sel_days])), 4)],
                        "sl_min_mean_max_std": [round(float(np.min(msl[sel_days])), 2), round(float(np.mean(msl[sel_days])), 2), round(float(np.max(msl[sel_days])), 2), round(float(np.std(msl[sel_days])), 3)],
                    }

        assert int(np.max(npz_dict["day_ts_ms"])) < SEALED_CUTOFF_MS
        np.savez_compressed(SIGNALS_NPZ_PATH, **npz_dict)
        train_meta = {
            "train_elapsed_s": round(time.time() - t_tr, 2),
            "device": dev_info,
            "max_val_label_end_ts_ms": max_lbl_end_pre,
            "n_params_k2": n_params_k2,
            "n_params_k3": n_params_k3,
            "resume_ckpt_used": bool(args.resume_ckpt),
            "seed_logs": seed_logs,
            "interval_movement_sel": int_diags,
            "walkforward": {
                "update_every_days": WALK_UPDATE_EVERY_DAYS,
                "window_days": WALK_WINDOW_DAYS,
                "holdout_days": WALK_HOLDOUT_DAYS,
                "embargo_ms": WALK_EMBARGO_MS,
                "update_iters": WALK_UPDATE_ITERS,
                "ppo_epochs": WALK_PPO_EPOCHS,
                "chunk_days": WALK_CHUNK_DAYS,
                "lr": WALK_LR,
                "rm_std": WALK_RM_STD,
                "bm_std": WALK_BM_STD,
                "sl_std": WALK_SL_STD,
                "per_seed": walkforward_meta,
            },
        }
        (CKPT_DIR / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
        print(f"      Training finished in {train_meta['train_elapsed_s']:.1f}s -> {SIGNALS_NPZ_PATH}", flush=True)
        for dk, dv in int_diags.items():
            if dk.endswith(("1x", "5x", "7x")):
                print(f"      {dk:8s}: corrC3={dv['corr_vs_C3']:+.4f} rm={dv['rm_min_mean_max_std']} bm={dv['bm_min_mean_max_std']} sl={dv['sl_min_mean_max_std']}", flush=True)

    if not train_meta and (CKPT_DIR / "train_meta.json").exists():
        train_meta = json.loads((CKPT_DIR / "train_meta.json").read_text(encoding="utf-8"))
    if "walkforward_meta" not in locals():
        walkforward_meta = (train_meta.get("walkforward", {}) or {}).get("per_seed", {})

    # [5/8] Evaluate all 16 variants x 3 tracks x 2 costs (parallel workers; Selection only)
    print(f"[5/8] Evaluating 16 Phase 12 variants x 3 tracks x 2 costs with {args.eval_workers} worker(s)...", flush=True)
    # Free the parent's full panel before worker processes load their own copies.
    gc.collect()
    try:
        del panel
    except NameError:
        pass
    EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Any, ...]] = []
    cfg_order: list[tuple[str, str, str]] = []
    for trk in TRACKS:
        tid = trk["track_id"]
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            for vid in VARIANTS:
                rec_f = (cname == "taker_1x" and tid == "acct_10k_top30")
                tasks.append((tid, float(trk["equity"]), str(trk["universe"]), cname, float(c_cfg["cost_mult"]), vid, rec_f, True, bool(args.resume_eval)))
                cfg_order.append((tid, cname, vid))
    anchor_tasks: list[tuple[Any, ...]] = []
    anchor_order: list[tuple[str, str]] = []
    for ti in P12_LEV_TIERS:
        tk = ti["tier"]
        for gn, gf, ckpt_c in (("C3_raw", "c3_ortho_n4_carry", None), ("N4", "n4_btcspill", None), ("M10b", "m10b_1m_ppo", DEFAULT_PHASE9_SIGNALS)):
            anchor_tasks.append((f"{gn}_{tk}", gn, gf, ckpt_c, float(ti["sigma_target"]), float(ti["g_max"]), tk, bool(args.resume_eval)))
            anchor_order.append((gn, tk))
    res_map: dict[tuple[str, str, str], tuple[dict[str, Any], np.ndarray]] = {}
    anchor_r: dict[tuple[str, str], np.ndarray] = {}
    anchors: dict[str, Any] = {}
    t_eval0 = time.time()
    if args.eval_workers > 1:
        with ProcessPoolExecutor(max_workers=min(int(args.eval_workers), len(tasks)), initializer=_eval_worker_init) as ex:
            futs: dict[Any, tuple[str, Any]] = {}
            for t in tasks:
                futs[ex.submit(_eval_phase12_task, t)] = ("cfg", (t[0], t[3], t[5]))
            for t in anchor_tasks:
                futs[ex.submit(_eval_anchor_task, t)] = ("anchor", (t[1], t[6]))
            done = 0
            for fut in as_completed(futs):
                kind, key = futs[fut]
                out = fut.result()
                if kind == "cfg":
                    res_map[key] = out
                else:
                    meta, hourly = out
                    anchor_r[key] = hourly
                    anchors[f"{key[0]}_{key[1]}"] = meta
                done += 1
                if done % 8 == 0 or done == len(futs):
                    print(f"      eval progress {done}/{len(futs)} ({time.time()-t_eval0:.1f}s)", flush=True)
    else:
        _eval_worker_init()
        for ti, t in enumerate(tasks, start=1):
            res_map[(t[0], t[3], t[5])] = _eval_phase12_task(t)
            if ti % 8 == 0 or ti == len(tasks):
                print(f"      eval progress {ti}/{len(tasks)} ({time.time()-t_eval0:.1f}s)", flush=True)
        for t in anchor_tasks:
            meta, hourly = _eval_anchor_task(t)
            anchor_r[(t[1], t[6])] = hourly
            anchors[f"{t[1]}_{t[6]}"] = meta
    results_sel: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    max_cons_err = 0.0
    for key in cfg_order:
        rs, hourly = res_map[key]
        results_sel.append(rs)
        sel_returns[key] = hourly
        max_cons_err = max(max_cons_err, abs(float(rs["conservation_err_usdt"])))
        if key[1] == "taker_1x" and key[0] in ("acct_10k_top30", "acct_100_alt5_nosurv"):
            ct = rs["crash_tests"]
            print(
                f"      Sel {key[0]:20s} {key[2]:28s}: PnL=${rs['net_pnl_usdt']:+9.2f} Mo={rs['monthly_comp_return_pct']:+5.2f}% "
                f"NSR={rs['net_sharpe']:+.3f} DD={rs['max_drawdown_pct']:5.2f}% P30={rs['p_dd30_12m']:.3f}/{rs['p_dd30_12m_tail_rho1']:.3f} "
                f"SL={rs['stop_exits']:3d} rm={rs['avg_risk_mult']:.2f} bm={rs['avg_band_mult']:.2f} slM={rs['avg_sl_atr_mult']:.1f} "
                f"CorrR={ct['correlated_ruin']} AdvR={ct['adversarial_ruin']}",
                flush=True,
            )
    results_pre: list[dict[str, Any]] = []
    assert max_cons_err < 1e-6, f"Conservation error exceeded 1e-6: {max_cons_err}"

    # [6/8] DSR(858/865/868), paired bootstraps & Gates
    print("[6/8] Computing DSR(858/865/868), paired bootstraps & raw C3/N4/M10b comparisons...", flush=True)
    acct_10k = AccountConfig(10_000.0, "top30_pit")

    prior_df = pd.read_parquet(TRIALS_PARQUET)
    san_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
        "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
        "phase7_daily_mtf", "phase8_xasset_gpu", "phase9_rl_posttrain", "phase10_ortho_carry", "phase11_house_lev_asym",
    }
    prior_sr = prior_df.loc[prior_df["phase"].isin(san_phases) & (prior_df["slice"] == "selection") & (prior_df["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    assert len(prior_sr) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING}, got {len(prior_sr)}"
    p12_sr_h = [float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0 for rr in sel_returns.values()]
    var_sr_h = float(np.var((prior_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p12_sr_h, ddof=1))

    for r in results_sel:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        r["dsr_k858"] = float(_compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k865"] = float(_compute_dsr(rr, k_trials=K_AUDIT_BASE, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k868"] = float(_compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["psr_k1"] = float(_psr_k1(rr))

    paired_10k: dict[str, Any] = {}
    for ti in P12_LEV_TIERS:
        tk, sf = ti["tier"], ti["suffix"]
        vk1 = f"K1_c3_house_static_{sf}"
        rk1 = sel_returns[("acct_10k_top30", "taker_1x", vk1)]
        rc3 = anchor_r[("C3_raw", tk)]
        for mk in ("K2", "K3", "K4"):
            vm = f"{MODEL_PREFIX[mk]}_{sf}"
            rm = sel_returns[("acct_10k_top30", "taker_1x", vm)]
            paired_10k[f"{vm}-{vk1}"] = paired_block_boot_p4(rm, rk1, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P12, seed=SEED_P12_BOOT + hash_id_to_int(f"{vm}-K1") % 1000)
            paired_10k[f"{vm}-C3_{tk}"] = paired_block_boot_p4(rm, rc3, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P12, seed=SEED_P12_BOOT + hash_id_to_int(f"{vm}-C3") % 1000)

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_sel}
    gates: dict[str, Any] = {}
    for vid in VARIANTS:
        mt = VARIANT_META[vid]
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        hard_safe = bool(
            r10["p_dd30_12m"] < 0.05
            and (not r10["crash_tests"]["correlated_ruin"])
            and r10["liquidations"] == 0
            and (not r10["ruin"])
            and r10_2["ann_log_growth"] > 0.0
            and r10["ex_sol_logg"] > 0.0
            and r10["ex_2023_03_logg"] > 0.0
        )
        gm: dict[str, Any] = {
            "P12-GOAL-9": "PASS" if (hard_safe and r10["monthly_comp_return_pct"] >= 9.0 and r10["ann_log_growth"] >= NINE_PCT_MO_LOGG) else "FAIL",
            "P12-10PCT-10K": "PASS" if (r10["monthly_comp_return_pct"] >= 10.0 and r10["ann_log_growth"] >= TEN_PCT_MO_LOGG and (not r10["crash_tests"]["correlated_ruin"]) and r10["liquidations"] == 0 and (not r10["ruin"]) and r10_2["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0) else "FAIL",
            "P12-10PCT-100": "PASS" if (r100["monthly_comp_return_pct"] >= 10.0 and r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"] > 0.0 and r100["ex_sol_logg"] > 0.0 and (not r100["ruin"])) else "FAIL",
            "hard_safe": hard_safe,
        }
        if mt["mode"] in ("2x", "5x", "7x"):
            gn4 = anchors[f"N4_{mt['mode']}"]
            gm["P12-HOUSE-SAFE"] = "PASS" if (hard_safe and r10["net_sharpe"] > gn4["net_sharpe"]) else "FAIL"
        if mt["model"] in ("K2", "K3", "K4"):
            p_k1 = 1.0 - float(paired_10k[f"{vid}-K1_c3_house_static_{mt['suffix']}"]["p_delta_logg_gt0"])
            p_c3 = 1.0 - float(paired_10k[f"{vid}-C3_{mt['mode']}"]["p_delta_logg_gt0"])
            gm["p_vs_K1"] = round(p_k1, 4)
            gm["p_vs_C3"] = round(p_c3, 4)
            gm["P12-PPO-GAIN"] = "PASS" if (p_k1 < 0.05 or p_c3 < 0.05) else "FAIL"
        gates[vid] = gm

    # Owner primary target: >= 9.0%/mo compounded net with hard risk criteria; fallback = closest safe candidate.
    by_monthly = sorted((by_sel[("acct_10k_top30", "taker_1x", v)] for v in VARIANTS), key=lambda r: float(r["monthly_comp_return_pct"]), reverse=True)
    safe_cands = [r for r in by_monthly if bool(gates[r["variant_id"]]["hard_safe"])]
    goal_hits = [r["variant_id"] for r in by_monthly if gates[r["variant_id"]]["P12-GOAL-9"] == "PASS"]
    def _goal_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "variant_id": r["variant_id"], "monthly_comp_return_pct": round(float(r["monthly_comp_return_pct"]), 4),
            "ann_log_growth": round(float(r["ann_log_growth"]), 6), "net_pnl_usdt": round(float(r["net_pnl_usdt"]), 2),
            "net_sharpe": round(float(r["net_sharpe"]), 4), "max_drawdown_pct": round(float(r["max_drawdown_pct"]), 3),
            "p_dd30_12m": round(float(r["p_dd30_12m"]), 5), "correlated_ruin": bool(r["crash_tests"]["correlated_ruin"]),
            "liquidations": int(r["liquidations"]), "ruin": bool(r["ruin"]),
            "ex_sol_logg": round(float(r["ex_sol_logg"]), 5), "ex_2023_03_logg": round(float(r["ex_2023_03_logg"]), 5),
            "taker_2x_ann_log_growth": round(float(by_sel[("acct_10k_top30", "taker_2x", r["variant_id"])]["ann_log_growth"]), 6),
            "dsr_k858": round(float(r["dsr_k858"]), 5), "gates": gates[r["variant_id"]],
        }
    goal_summary = {
        "target": "monthly_comp_return_pct >= 9.0 on $10k top30_pit taker_1x + hard_safe (P30_base<5%, no correlated_ruin, liquidations=0, ruin=False, taker_2x>0, ex-SOL>0, ex-2023-03>0)",
        "verdict": "HIT" if len(goal_hits) > 0 else "MISS",
        "hit_variants": goal_hits,
        "best_by_monthly": _goal_row(by_monthly[0]) if by_monthly else None,
        "closest_safe": _goal_row(safe_cands[0]) if safe_cands else None,
        "closest_safe_count": len(safe_cands),
    }

    # [7/8] NautilusTrader 1.231.0 parity on top 1x & top non-ruined 5x/7x Phase 12 variants
    top_1x = max([f"{MODEL_PREFIX[m]}_s12" for m in MODELS], key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"])
    hi_cands = [v for v in VARIANTS if VARIANT_META[v]["mode"] in ("5x", "7x") and not by_sel[("acct_10k_top30", "taker_1x", v)]["ruin"]]
    top_hi = max(hi_cands, key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"]) if hi_cands else None
    nt_checks: dict[str, Any] = {}
    nt_pending: list[str] = []
    for vchk in ([top_1x] + ([top_hi] if top_hi else [])):
        cache = EVAL_CACHE_DIR / f"nautilus__{vchk}.json"
        if args.resume_eval and cache.exists():
            nt_checks[vchk] = json.loads(cache.read_text(encoding="utf-8"))
        else:
            nt_pending.append(vchk)
    if nt_pending:
        nt_panel = load_unsealed_panel()
        assert_unsealed(nt_panel.ts_ms, "phase12_nautilus_parity")
        assert_zero_oi_panel(nt_panel)
        for vchk in nt_pending:
            mt = VARIANT_META[vchk]
            print(f"[7/8] NautilusTrader cross-check on {vchk}...", flush=True)
            scfg_chk = StrategyConfig(vchk, mt["signal_family"], mt["sigma_target"], mt["g_max"], stop_config=_make_stop_cfg(mt))
            ntr = run_nautilus_comparison(BacktestConfig(scfg_chk, acct_10k, "selection", skip_mc=True), panel=nt_panel, signal_model=_worker_signal_model(vchk), fill_mode="p_fill")
            nt_checks[vchk] = ntr
            _atomic_write_json(EVAL_CACHE_DIR / f"nautilus__{vchk}.json", ntr)
        del nt_panel
        gc.collect()
    for vchk, ntr in nt_checks.items():
        print(f"      NT {vchk}: Custom=${ntr['custom_net_pnl_usdt']:+.2f} | NT=${ntr['nautilus_reconciled_net_pnl_usdt']:+.2f} | Δ={ntr['net_pnl_diff_usdt']:+.2f} ({ntr['net_pnl_diff_pct_of_pnl']:.3f}%) | {'PASS' if ntr['parity_ok_5pct'] else 'FAIL'}", flush=True)

    # [8/8] Append +864 rows to research/trials.parquet
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_trials_append:
        print(f"[8/8] Appending +{EXPECTED_ROWS_APPEND} rows to research/trials.parquet...", flush=True)
        new_rows = []
        tnum = TRIAL_ID_START_NUM - 1
        for r in results_sel:
            notes = (
                f"phase={PHASE_TAG};model={r['model']};mode={r['mode']};cost_regime={r['cost_regime']};"
                f"g_max={r['g_max']:.1f};net_cap={r['net_cap']:.1f};use_cppi={r['use_cppi']};"
                f"K_nominal_sel={K_NOMINAL_EXITING};K_audit_base={K_AUDIT_BASE};K_audit_grid={K_AUDIT_EXITING};"
                f"dsr_k865={r['dsr_k865']:.4f};dsr_k868={r['dsr_k868']:.4f};psr_k1={r['psr_k1']:.4f};"
                f"monthly_comp_pct={r['monthly_comp_return_pct']:.4f};stop_exits={r['stop_exits']};"
                f"avg_rm={r['avg_risk_mult']:.3f};avg_bm={r['avg_band_mult']:.3f};avg_sl={r['avg_sl_atr_mult']:.2f};"
                f"liquidations={r['liquidations']};ruin={r['ruin']};p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f}"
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
                "dsr_running": (r["dsr_k858"], float("nan"), float("nan")),
            }
            for mn, (mv, cl, ch) in m_vals.items():
                tnum += 1
                new_rows.append({
                    "trial_id": f"P12-{tnum:04d}", "phase": PHASE_TAG, "date_utc": date_str,
                    "author": "ml_engineer", "variant_name": f"{r['variant_id']}_{r['cost_regime']}",
                    "universe": r["universe"], "account_size_usdt": r["equity_start_usdt"], "slice": "selection",
                    "metric_name": mn, "metric_value": float(mv), "ci_low": float(cl), "ci_high": float(ch),
                    "status": "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k858"] < 0.50 else "PASS_DSR"),
                    "notes": notes, "code_ref": "research/phase12/run_phase12_c3_house_ppo.py",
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
        "goal_summary": goal_summary,
        "walkforward_summary": walkforward_meta,
        "anchors_10k_sel": anchors,
        "paired_diffs_10k_sel": paired_10k,
        "gates": gates,
        "nautilus_checks": nt_checks,
        "max_conservation_err_usdt": max_cons_err,
        "multiple_testing": {"rows_before": rows_before, "rows_after": rows_after, "rows_appended": rows_after - rows_before, "k_nominal": K_NOMINAL_EXITING, "k_audit_base": K_AUDIT_BASE, "k_audit_grid": K_AUDIT_EXITING, "var_sr_hourly": var_sr_h},
        "results_selection": results_sel,
        "results_pretrain": results_pre,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 12 Report — `C3 + H4_house_ppo` Hybrid + Causal Walk-Forward Post-Train",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}` (`elapsed {payload['elapsed_s']:.1f}s`)",
        f"- **Prereg SHA-256:** `{prereg_sha}` (`PASS`)",
        f"- **Multiple-Testing Ledger:** `{rows_before} -> {rows_after}` (`K_nominal={K_NOMINAL_EXITING}`, `K_audit_base={K_AUDIT_BASE}`, `K_audit_grid={K_AUDIT_EXITING}`)",
        f"- **Max Conservation Error:** `{max_cons_err:.3e} USDT` (`< 1e-6` `PASS`)",
        f"- **Owner target `P12-GOAL-9` (>=9.0%/mo + hard risk criteria):** **`{goal_summary['verdict']}`** (`hit_variants={goal_summary['hit_variants']}`)",
        "",
        "## Causal Walk-Forward Post-Train Summary (`K2/K3/K4`, 30-day cadence, matured labels only)",
        "",
        "| Mode / Seed | Updates | Accepted | Final State SHA-256 |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for wk, wv in walkforward_meta.items():
        lines.append(f"| `{wk}` | `{wv['n_updates']}` | `{wv['n_accepted']}` | `{wv['final_state_sha256'][:16]}` |")
    cs = goal_summary.get("closest_safe")
    if cs is not None:
        lines.extend([
            "",
            f"**Closest hard-safe candidate:** `{cs['variant_id']}` at `{cs['monthly_comp_return_pct']:+.2f}%/mo`, `P30={cs['p_dd30_12m']:.4f}`, `DD={cs['max_drawdown_pct']:.2f}%`, `DSR(858)={cs['dsr_k858']*100:.2f}%`, `ex-SOL={cs['ex_sol_logg']:+.3f}`, `ex-23-03={cs['ex_2023_03_logg']:+.3f}`.",
        ])
    lines.extend([
        "",
        "## Selection OOS — `$10,000 top30_pit` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Net SR | Max DD | `P30` Base/`ρ=1` | SL | `rm/bm/slM` | `ex-SOL` | `ex-23-03` | `2×` LogG | `DSR(858/865/868)` | Corr/Adv `-30%` | `GOAL-9` | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ])
    for vid in VARIANTS:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        ct = r1["crash_tests"]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['net_sharpe']:+.3f}` | `{r1['max_drawdown_pct']:.2f}%` | "
            f"`{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `{r1['stop_exits']}` | `{r1['avg_risk_mult']:.2f}/{r1['avg_band_mult']:.2f}/{r1['avg_sl_atr_mult']:.1f}` | "
            f"`{r1['ex_sol_logg']:+.3f}` | `{r1['ex_2023_03_logg']:+.3f}` | `{r2['ann_log_growth']:+.4f}` | "
            f"`{r1['dsr_k858']*100:.2f}/{r1['dsr_k865']*100:.2f}/{r1['dsr_k868']*100:.2f}%` | "
            f"`{'RUIN' if ct['correlated_ruin'] else 'OK'}/{'RUIN' if ct['adversarial_ruin'] else 'OK'}` | `{gates[vid]['P12-GOAL-9']}` | `{gates[vid]['P12-10PCT-10K']}` |"
        )
    lines.extend(["", "## Selection OOS — `$100 alt5_pit_nosurv` (`taker_1x`, `14.17 mo`)", "", "| Variant | Net PnL | Mo Comp | Max DD | `P30` Base/`ρ=1` | `$2/mo` Net | `ex-SOL` | `10%/mo` |", "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |"])
    for vid in VARIANTS:
        r1 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        f2 = r1["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        lines.append(f"| `{vid}` | `${r1['net_pnl_usdt']:+.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['max_drawdown_pct']:.1f}%` | `{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `${f2:+.2f}` | `{r1['ex_sol_logg']:+.3f}` | `{gates[vid]['P12-10PCT-100']}` |")
    lines.extend(["", "## NautilusTrader `1.231.0` Parity (`p_fill`)", "", "| Variant | Custom PnL | NT Reconciled | `Δ` (`%`) | Fills | Parity `<= 5%` |", "| :--- | ---: | ---: | ---: | ---: | :---: |"])
    for vk, nv in nt_checks.items():
        lines.append(f"| `{vk}` | `${nv['custom_net_pnl_usdt']:+,.2f}` | `${nv['nautilus_reconciled_net_pnl_usdt']:+,.2f}` | `${nv['net_pnl_diff_usdt']:+.2f}` (`{nv['net_pnl_diff_pct_of_pnl']:.3f}%`) | `{nv['n_fills_nautilus']}` | `{'PASS' if nv['parity_ok_5pct'] else 'FAIL'}` |")
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
