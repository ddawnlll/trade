"""Phase 8 — Calibrated Linear (M8_lin8_cal), Enlarged ~251k-param GPU Cross-Asset
Transformer (M9a_xasset, M9b_xasset) & Independent NautilusTrader Cross-Check.

Strictly implements locked ``research/phase8/phase8_preregistration.md``
(SHA-256 verified at runtime).

Hard rules:
- Zero reads of Purge Gap 2 / Final (>= 2023-12-18 00:00:00Z).
- Zero Open Interest (OI), zero live orders, zero exchange keys.
- Early stopping & M8 shrinkage selection use internal Pre-train Val ONLY (zero Selection peek).
- Exact +486 rows appended to research/trials.parquet (5,049 -> 5,535; K_nominal=498, K_audit_grid=508).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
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
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import (
    DAY_MS,
    GAP1_START_MS,
    PRETRAIN_END_MS,
    SEALED_CUTOFF_MS,
    assert_unsealed,
)
from trade.device import benchmark_transformer_step, get_device_info, resolve_device
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.engine.nautilus_bridge import run_nautilus_comparison
from trade.signals.base import SignalModel
from trade.signals.cross_asset_mtf import (
    EXPECTED_M9A_PARAMS,
    EXPECTED_M9B_PARAMS,
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    CrossAssetTradingTransformer,
    compute_multihorizon_targets_4h,
    count_parameters,
    train_m9a_xasset,
    train_m9b_xasset_hybrid,
)
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.factors import (
    CORE_FACTOR_NAMES,
    DAILY_FEATURE_NAMES,
    FEATURE_CLIP,
    NUM_DAILY_FEATURES,
    STD_FLOOR,
    build_daily_features_12,
)
from trade.signals.meta_linear import (
    DAILY_VOL_TARGET_1X,
    M5LinearSignal,
    compute_daily_labels_and_costs,
    train_m5_linear,
    volnorm_llog_loss,
)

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
    read_trials,
)

# ---------------------------------------------------------------------------
# Phase 8 Locked Constants (phase8_preregistration.md)
# ---------------------------------------------------------------------------

PHASE8_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE8_DIR / "phase8_preregistration.md"
PREREG_SHA_PATH = PHASE8_DIR / "phase8_preregistration.sha256"
CKPT_DIR = PHASE8_DIR / "checkpoints"
RESULTS_JSON_PATH = PHASE8_DIR / "phase8_results.json"
REPORT_MD_PATH = PHASE8_DIR / "phase8_report.md"

PHASE_TAG = "phase8_xasset_gpu"
SEEDS_P8_TORCH: tuple[int, ...] = (20260801, 20260802, 20260803)
SEED_P8_BOOT: int = 20260811
SEED_P8_MC_DD: int = 20260812
N_BOOT_P8: int = 10_000  # Locked in phase8_preregistration.md Sec 1.3 & 4.1

# Internal Pre-train Early-Stopping Split (ZERO Selection peek!)
INTERNAL_TRAIN_END_MS: int = int(pd.Timestamp("2022-04-30T00:00:00Z").value // 1_000_000)
INTERNAL_PURGE_END_MS: int = 1651532400000  # 2022-05-02T23:00:00Z
INTERNAL_VAL_START_MS: int = int(pd.Timestamp("2022-05-03T00:00:00Z").value // 1_000_000)
PG1_PURGE_END_MS: int = 1665442800000  # 2022-10-10T23:00:00Z

M8_SHRINKAGE_GRID: tuple[float, ...] = (0.0005, 0.002, 0.005, 0.02)

EXPECTED_TRIALS_BEFORE: int = 5049
EXPECTED_ROWS_APPEND: int = 486
EXPECTED_TRIALS_AFTER: int = 5535
TRIAL_ID_START_NUM: int = 5050
K_NOMINAL_ENTERING: int = 444
K_NOMINAL_NEW: int = 54
K_NOMINAL_EXITING: int = 498
K_AUDIT_BASE: int = 505
K_AUDIT_EXITING: int = 508  # 505 + 3 unselected M8 shrinkage candidates

# Locked anchors
ANCHOR_P1_SEL_10K_PNL: float = 1971.55
ANCHOR_P1_SEL_10K_LOGG: float = 0.1524
ANCHOR_P1_SEL_10K_NSR: float = 1.1590
ANCHOR_N4_SEL_10K_PNL: float = 2691.26
ANCHOR_N4_SEL_10K_LOGG: float = 0.2019
ANCHOR_N4_SEL_10K_NSR: float = 1.5458
ANCHOR_L1_SEL_10K_PNL: float = 4326.03
ANCHOR_S1_2X_SEL_10K_PNL: float = 5681.90
ANCHOR_N4_5X_SEL_10K_PNL: float = 18800.10
ANCHOR_S1_5X_SEL_10K_PNL: float = 19409.00

MODELS: tuple[str, ...] = ("M8", "M9a", "M9b")
MODES: tuple[dict[str, Any], ...] = (
    {"mode": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0},
    {"mode": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0},
    {"mode": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0},
)
MODEL_PREFIX: dict[str, str] = {
    "M8": "M8_lin8_cal",
    "M9a": "M9a_xasset",
    "M9b": "M9b_xasset",
}
MODEL_FAM: dict[str, str] = {
    "M8": "m8_lin8_cal",
    "M9a": "m9a_xasset",
    "M9b": "m9b_xasset",
}

VARIANTS: list[str] = []
VARIANT_META: dict[str, dict[str, Any]] = {}
for _m in MODELS:
    for _md in MODES:
        _vid = f"{MODEL_PREFIX[_m]}_{_md['suffix']}"
        VARIANTS.append(_vid)
        VARIANT_META[_vid] = {
            "variant_id": _vid,
            "model": _m,
            "signal_family": MODEL_FAM[_m],
            "mode": _md["mode"],
            "sigma_target": _md["sigma_target"],
            "g_max": _md["g_max"],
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
        raise RuntimeError(f"Phase 8 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_zero_oi_panel(panel: MarketPanel) -> None:
    bad = [
        f.name for f in dataclasses.fields(panel)
        if ("open_interest" in f.name.lower()) or (f.name.lower() == "oi")
        or f.name.lower().startswith("oi_") or f.name.lower().endswith("_oi")
    ]
    if bad:
        raise AssertionError(f"OI fields forbidden in Phase 8 panel: {bad}")


def run_architecture_tests(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(20260801)
    m9a = CrossAssetTradingTransformer(head_type="multi_horizon").to(device)
    m9b = CrossAssetTradingTransformer(head_type="scalar").to(device)
    p9a, p9b = count_parameters(m9a), count_parameters(m9b)
    assert p9a == EXPECTED_M9A_PARAMS, f"M9a params {p9a} != {EXPECTED_M9A_PARAMS}"
    assert p9b == EXPECTED_M9B_PARAMS, f"M9b params {p9b} != {EXPECTED_M9B_PARAMS}"
    m9a.eval()

    x = torch.randn(2, 10, XASSET_SEQ_LEN, XASSET_IN_DIM, device=device)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False, False],
            [False] * 10,
        ],
        dtype=torch.bool,
        device=device,
    )
    # 1a. Cross-day temporal causality
    x_fut = x.clone()
    x_fut[1] = 123.0
    with torch.no_grad():
        y1 = m9a(x, mask)
        y2 = m9a(x_fut, mask)
    causal_err = float((y1[0] - y2[0]).abs().max().item())
    assert causal_err == 0.0, f"Cross-day causality violated: {causal_err}"

    # 1b. Internal temporal_encoder causal masking (perturb t > k, check output <= k unchanged)
    k_cut = XASSET_SEQ_LEN // 2
    xt1 = x[0, :4].clone()  # (4, L, F)
    xt2 = xt1.clone()
    xt2[:, k_cut + 1 :, :] = 999.0
    cm = m9a.causal_mask[:XASSET_SEQ_LEN, :XASSET_SEQ_LEN].to(dtype=xt1.dtype, device=device)
    with torch.no_grad():
        h1 = m9a.temporal_norm(m9a.temporal_encoder(m9a.input_proj(xt1) + m9a.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
        h2 = m9a.temporal_norm(m9a.temporal_encoder(m9a.input_proj(xt2) + m9a.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
    temp_causal_err = float((h1[:, : k_cut + 1, :] - h2[:, : k_cut + 1, :]).abs().max().item())
    assert temp_causal_err == 0.0, f"Internal temporal causal mask violated: {temp_causal_err}"

    # 2. Coin permutation equivariance
    mask_p = torch.ones(2, 10, dtype=torch.bool, device=device)
    mask_p[0, 6:] = False
    mask_p[1, 8:] = False
    perm = torch.tensor([3, 8, 0, 5, 9, 2, 1, 7, 4, 6], dtype=torch.long, device=device)
    with torch.no_grad():
        yo = m9a(x, mask_p)
        yp = m9a(x[:, perm], mask_p[:, perm])
    perm_err = float((yo[:, perm] - yp).abs().max().item())
    assert perm_err < 1e-5, f"Permutation equivariance violated: {perm_err}"

    # 3. active_mask padding invariance + all-masked safety
    x_pad = x.clone()
    x_pad[0, 6:] = 1e4
    x_pad[1, :] = -1e4
    with torch.no_grad():
        y_clean = m9a(x, mask)
        y_dirty = m9a(x_pad, mask)
    assert torch.isfinite(y_dirty).all(), "All-masked row emitted non-finite output!"
    pad_err = float((y_clean[0, :6] - y_dirty[0, :6]).abs().max().item())
    assert pad_err < 1e-5, f"Padding invariance violated: {pad_err}"

    return {
        "m9a_params": p9a,
        "m9b_params": p9b,
        "temporal_causality_max_err": causal_err,
        "temporal_encoder_intra_seq_max_err": temp_causal_err,
        "permutation_equivariance_max_err": perm_err,
        "padding_invariance_max_err": pad_err,
        "all_masked_finite_zero": bool(float(y_dirty[1].abs().max().item()) == 0.0),
    }


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=0)
    tot = np.sum(np.where(fin, arr, 0.0), axis=0)
    out = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    np.divide(tot, cnt, out=out, where=cnt > 0)
    return out


def _eval_m8_val_loss(
    sig_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    val_days: np.ndarray,
) -> float:
    s_v = sig_daily[val_days]
    sa_v = sigma_ann_daily[val_days]
    r_v = labels["ret_24h"][val_days]
    f_v = labels["fund_24h"][val_days]
    c_v = labels["cost_1w"][val_days]
    ok = (
        top30_daily[val_days]
        & np.isfinite(s_v)
        & np.isfinite(sa_v) & (sa_v > 0.0)
        & np.isfinite(r_v) & np.isfinite(f_v)
    )
    with torch.no_grad():
        loss, _ = volnorm_llog_loss(
            torch.from_numpy(np.where(ok, s_v, 0.0).astype(np.float32)),
            torch.from_numpy(np.where(ok, sa_v, 1.0).astype(np.float32)),
            torch.from_numpy(np.where(ok, r_v, 0.0).astype(np.float32)),
            torch.from_numpy(np.where(ok, f_v, 0.0).astype(np.float32)),
            torch.from_numpy(np.where(np.isfinite(c_v), c_v, 0.00125).astype(np.float32)),
            torch.from_numpy(ok),
            daily_sigma_target=DAILY_VOL_TARGET_1X,
            g_max=1.0,
            m_cost=2.0,
            eps_c=1e-4,
            lambda_var=0.5,
        )
    return float(loss.item())


def _ex_ablation_logg(hourly_net_r: np.ndarray, ts_slice_ms: np.ndarray, month_str: str) -> float:
    months = pd.to_datetime(ts_slice_ms, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    keep = months != month_str
    r = np.clip(hourly_net_r[keep], -0.999, 10.0)
    years = max(len(r) / HOURS_PER_YEAR, 1e-12)
    return float(np.sum(np.log1p(r)) / years)


def _flash_crash_30pct_check(
    max_gross_hourly: float,
    g_max: float,
    universe: str,
    mmr_alt: float = 0.010,
    liq_fee: float = 0.005,
) -> dict[str, Any]:
    """Analytical instantaneous -30% 1h adverse gap at peak observed gross (no stop-fill rescue)."""
    peak_g = float(max_gross_hourly)
    shock_pnl_frac = -0.30 * peak_g
    liq_cost_frac = 0.70 * peak_g * liq_fee
    raw_eq_after = 1.0 + shock_pnl_frac
    mm_after = 0.70 * peak_g * mmr_alt
    liq = raw_eq_after <= mm_after
    eq_after = 0.0 if liq else max(raw_eq_after, 0.0)
    return {
        "peak_gross_ratio": round(peak_g, 4),
        "g_max": float(g_max),
        "universe": universe,
        "shock_loss_pct": round(shock_pnl_frac * 100.0, 2),
        "eq_after_frac": round(eq_after, 4),
        "liquidated_ruin": bool(liq),
        "breaker_25pct_bypassed": bool(raw_eq_after < 0.75),
        "liq_clearance_fee_est_frac": round(liq_cost_frac, 4),
    }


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
) -> tuple[dict[str, Any], BacktestResult]:
    s_idx = panel.pretrain_start_idx if bt_cfg.slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if bt_cfg.slice_name == "pretrain" else panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
        res = engine.run(bt_cfg, signal_model=smod)
    m = res.metrics
    rr = res.hourly_net_r
    hourly_non_price = rr - res.hourly_gross_r
    boot_res = _circular_block_boot_sharpe(
        rr, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8,
        seed=SEED_P8_BOOT + (hash_id_to_int(f"{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
    )
    ci_lo = float(boot_res["boot_ci_low"])
    ci_hi = float(boot_res["boot_ci_high"])
    ruin = bool(m["ruin"])
    if ruin:
        p30_base, p30_rho1 = 1.0, 1.0
    else:
        mc_b = mc_dd_diagnostics(
            rr, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P8_MC_DD + (hash_id_to_int(f"base|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_base = float(mc_b["p_dd30_12m"])
        # Exact Phase 7 rho=1.0 tail-shock MC using panel's |z_mkt| > 2.0 bars & observed pre-bar weights
        tail_mask, r_mkt_sl, sig_mkt_sl = tail_ctx
        rr_tail = rr.copy()
        for step_i in range(1, t_steps):
            if tail_mask[step_i] and sig_mkt_sl[step_i] > 1e-12:
                h_idx, w_arr = w_pre_list[step_i]
                if len(h_idx) > 0:
                    ti = s_idx + step_i
                    sig_i = panel.sigma_720[ti - 1, h_idx]
                    sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sig_mkt_sl[step_i])
                    r_sync = (sig_i / sig_mkt_sl[step_i]) * r_mkt_sl[step_i]
                    rr_tail[step_i] = float(np.sum(w_arr * r_sync) + hourly_non_price[step_i])
        mc_t = mc_dd_diagnostics(
            rr_tail, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P8_MC_DD + (hash_id_to_int(f"rho1|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_rho1 = float(mc_t["p_dd30_12m"])

    ts_sl = panel.ts_ms[panel.sel_start_idx : panel.sel_end_idx + 1] if bt_cfg.slice_name == "selection" else panel.ts_ms[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]
    ex_23_03 = _ex_ablation_logg(rr, ts_sl, "2023-03") if bt_cfg.slice_name == "selection" else float("nan")
    meta = VARIANT_META[variant_id]
    rec = {
        "variant_id": variant_id,
        "model": meta["model"],
        "mode": meta["mode"],
        "g_max": meta["g_max"],
        "track_id": track_id,
        "universe": bt_cfg.account.universe,
        "equity_start_usdt": float(m["equity_start_usdt"]),
        "equity_end_usdt": float(m["equity_end_usdt"]),
        "cost_regime": cost_regime,
        "slice": bt_cfg.slice_name,
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "net_return_pct": float(m["net_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_comp_return_pct": float(m["ann_comp_return_pct"]),
        "net_sharpe": float(m["net_sharpe"]),
        "net_sharpe_ci_low": float(ci_lo),
        "net_sharpe_ci_high": float(ci_hi),
        "gross_sharpe": float(m["gross_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": p30_base,
        "p_dd30_12m_tail_rho1": p30_rho1,
        "liquidations": int(m["liquidations"]),
        "ruin": ruin,
        "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
        "max_gross_trade_time": float(m["max_gross_trade_time"]),
        "max_gross_hourly": float(m["max_gross_hourly"]),
        "avg_gross_exposure": float(m["avg_gross_exposure"]),
        "min_eq_mm_ratio": m["min_margin_ratio_eq_over_mm"],
        "fees_usdt": float(m["fees_usdt"]),
        "spread_usdt": float(m["spread_usdt"]),
        "slippage_usdt": float(m["slippage_usdt"]),
        "funding_income_usdt": float(m["funding_income_usdt"]),
        "price_pnl_usdt": float(m["price_pnl_usdt"]),
        "conservation_err_usdt": float(m["conservation_err_usdt"]),
        "n_trades": int(m["n_trades"]),
        "n_rejected_orders": int(m["n_rejected_orders"]),
        "ex_2023_03_logg": ex_23_03,
        "fixed_cost_scenarios": m["fixed_cost_scenarios"],
        "flash_crash_30pct": _flash_crash_30pct_check(m["max_gross_hourly"], meta["g_max"], bt_cfg.account.universe),
    }
    return rec, res


def _run_ex_sol_ablation(panel: MarketPanel, scfg: StrategyConfig, smod: SignalModel, acct: AccountConfig) -> float:
    """Zero out SOLUSDT in universe mask to measure ex-SOL annual log growth on Selection."""
    if "SOLUSDT" not in panel.sym_to_idx:
        return float("nan")
    sol_i = panel.sym_to_idx["SOLUSDT"]
    orig_t30 = panel.in_top30[:, sol_i].copy()
    orig_a5 = panel.in_alt5[:, sol_i].copy()
    try:
        panel.in_top30[:, sol_i] = False
        panel.in_alt5[:, sol_i] = False
        res = BacktestEngine(panel=panel).run(
            BacktestConfig(strategy=scfg, account=acct, slice_name="selection", skip_mc=True),
            signal_model=smod,
        )
        return float(res.metrics["ann_log_growth"])
    finally:
        panel.in_top30[:, sol_i] = orig_t30
        panel.in_alt5[:, sol_i] = orig_a5


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 8 GPU training & evaluation.")
    ap.add_argument("--skip-trials-append", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-epochs-m9a", type=int, default=35)
    ap.add_argument("--max-epochs-m9b", type=int, default=20)
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 8: Enlarged GPU Cross-Asset Transformer (~251k params) & NautilusTrader ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/9] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    dev = resolve_device(args.device)
    dev_info = get_device_info(dev)
    print(f"[2/9] Compute device: {dev_info}", flush=True)

    # Real GPU vs CPU benchmark (exact CrossAsset temporal layer scale)
    bench_cpu = benchmark_transformer_step(torch.device("cpu"), batch_size=16, n_coins=30, seq_len=64, n_warmup=1, n_iters=2)
    bench_gpu = benchmark_transformer_step(dev, batch_size=16, n_coins=30, seq_len=64, n_warmup=2, n_iters=6) if dev.type != "cpu" else bench_cpu
    speedup = (bench_cpu["ms_per_step"] / max(bench_gpu["ms_per_step"], 1e-6)) if dev.type != "cpu" else 1.0
    print(f"      Benchmark: CPU={bench_cpu['ms_per_step']:.1f}ms/step | Active({dev})={bench_gpu['ms_per_step']:.1f}ms/step | Speedup={speedup:.2f}x | PeakVRAM={bench_gpu['peak_vram_mb']:.1f}MB", flush=True)

    # Mandatory architectural & causality unit tests on active device
    arch_tests = run_architecture_tests(dev)
    print(f"      Architecture tests PASS on {dev}: {arch_tests}", flush=True)

    # Check entering trials.parquet
    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE} rows, got {rows_before}"

    # Load unsealed panel & hard-seal / zero-OI guards
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase8_gpu")
    assert_zero_oi_panel(panel)

    # Build 12 daily features first (raw), then refit z-score scaler STRICTLY on Internal Train (2021-01-01..2022-04-30)!
    feats_raw = build_daily_features_12(panel, assert_ofi_centered=True)
    day_idxs = feats_raw["day_idxs"]
    day_ts_ms = feats_raw["day_ts_ms"]
    x_raw_daily = feats_raw["x_raw_daily"]
    x_core_daily = feats_raw["x_core_daily"]
    missing_count_daily = feats_raw["missing_count_daily"]

    active_nf = (
        panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
        & np.isfinite(panel.close) & (panel.close > 0.0)
    )
    top30_daily = panel.in_top30[day_idxs] & active_nf[day_idxs]
    sigma_ann_daily = panel.sigma_ann[day_idxs]

    train_days = np.flatnonzero((day_idxs >= panel.pretrain_start_idx) & (day_ts_ms <= INTERNAL_TRAIN_END_MS))
    val_days = np.flatnonzero((day_ts_ms >= INTERNAL_VAL_START_MS) & (day_idxs <= panel.pretrain_end_idx))
    sel_days = np.flatnonzero((day_idxs >= panel.sel_start_idx) & (day_idxs <= panel.sel_end_idx))
    assert np.all(np.diff(train_days) == 1) and np.all(np.diff(val_days) == 1)
    assert int(day_ts_ms[train_days[-1]]) < INTERNAL_PURGE_END_MS < int(day_ts_ms[val_days[0]])
    print(
        f"[3/9] Internal Pre-train Split: Train={len(train_days)}d (..{pd.to_datetime(day_ts_ms[train_days[-1]], unit='ms', utc=True).date()}) "
        f"| Val={len(val_days)}d ({pd.to_datetime(day_ts_ms[val_days[0]], unit='ms', utc=True).date()}..{pd.to_datetime(day_ts_ms[val_days[-1]], unit='ms', utc=True).date()}) "
        f"| Sel={len(sel_days)}d",
        flush=True,
    )

    # Fit z-score scaler STRICTLY on Internal Train top30_pit valid rows
    fit_mask = np.zeros_like(top30_daily, dtype=bool)
    fit_mask[train_days] = top30_daily[train_days]
    means = np.zeros(NUM_DAILY_FEATURES, dtype=np.float64)
    stds = np.ones(NUM_DAILY_FEATURES, dtype=np.float64)
    for j in range(NUM_DAILY_FEATURES):
        vals = x_raw_daily[:, :, j][fit_mask]
        vals = vals[np.isfinite(vals)]
        if vals.size >= 2:
            means[j] = float(np.mean(vals))
            stds[j] = max(float(np.std(vals, ddof=1)), STD_FLOOR)
    scaler_p8 = {
        "feature_names": list(DAILY_FEATURE_NAMES),
        "mean": [float(v) for v in means],
        "std": [float(v) for v in stds],
        "fit_slice": "internal_train_top30_pit_2021_01_01_to_2022_04_30",
        "fit_end_ms": int(day_ts_ms[train_days[-1]]),
    }
    (CKPT_DIR / "scaler_daily12_p8.json").write_text(json.dumps(scaler_p8, indent=2), encoding="utf-8")
    with np.errstate(divide="ignore", invalid="ignore"):
        x_std_daily = np.clip((x_raw_daily - means[None, None, :]) / stds[None, None, :], -FEATURE_CLIP, FEATURE_CLIP)
    x_std_daily = np.where(np.isfinite(x_std_daily), x_std_daily, 0.0).astype(np.float32)

    # Labels & per-horizon purge checks
    labels = compute_daily_labels_and_costs(panel, day_idxs)
    assert int(np.max(labels["label_end_ms"][train_days])) <= INTERNAL_PURGE_END_MS
    assert int(np.max(labels["label_end_ms"][val_days])) <= PG1_PURGE_END_MS

    # [4/9] M8_lin8_cal shrinkage selection strictly on internal Pre-train Val loss
    print(f"[4/9] Tuning M8_lin8_cal shrinkage on Internal Val ONLY: {M8_SHRINKAGE_GRID}", flush=True)
    m8_candidates = []
    best_m8 = None
    best_m8_val = float("inf")
    for sh in M8_SHRINKAGE_GRID:
        cand = train_m5_linear(
            x_core_daily, sigma_ann_daily, top30_daily, labels, train_days,
            epochs=30, lr=2e-2, shrinkage=sh, seed=SEEDS_P8_TORCH[0],
        )
        v_loss = _eval_m8_val_loss(cand["daily_signals"], sigma_ann_daily, top30_daily, labels, val_days)
        m8_candidates.append({"shrinkage": sh, "val_loss": v_loss, "weights": cand["weights"]})
        print(f"      shrinkage={sh:6.4f} -> Val L_log={v_loss:+.6f} | s_E6={cand['weights']['s_E6']:+.4f}", flush=True)
        if v_loss < best_m8_val:
            best_m8_val = v_loss
            best_m8 = (sh, cand)
    assert best_m8 is not None
    sel_sh, m8_out = best_m8
    sig_m8 = m8_out["daily_signals"]
    m8_ckpt = {
        "weights": m8_out["weights"],
        "weights_vec": m8_out["weights_vec"],
        "selected_shrinkage": float(sel_sh),
        "val_loss": float(best_m8_val),
        "candidates": m8_candidates,
        "seed": SEEDS_P8_TORCH[0],
    }
    (CKPT_DIR / "m8_lin8_cal.json").write_text(json.dumps(m8_ckpt, indent=2), encoding="utf-8")
    print(f"      Selected M8_lin8_cal shrinkage={sel_sh} (Val loss={best_m8_val:+.6f})", flush=True)

    # [5/9] Build strictly purged 4-horizon targets for M9a (Train purged at INTERNAL_PURGE_END_MS, Val at PG1_PURGE_END_MS)
    t_tr, m_tr = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=INTERNAL_PURGE_END_MS)
    t_va, m_va = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=PG1_PURGE_END_MS)
    mh_targets = np.full_like(t_tr, np.nan)
    mh_masks = np.zeros_like(m_tr, dtype=bool)
    mh_targets[train_days] = t_tr[train_days]
    mh_masks[train_days] = m_tr[train_days]
    mh_targets[val_days] = t_va[val_days]
    mh_masks[val_days] = m_va[val_days]

    # Train 3-seed M9a & M9b on GPU
    print(f"[5/9] Training 3-seed ~251k-param M9a & M9b on {dev}...", flush=True)
    d_len, n_sym = x_core_daily.shape[0], x_core_daily.shape[1]
    sig_m9a_seeds = np.full((len(SEEDS_P8_TORCH), d_len, n_sym), np.nan, dtype=np.float64)
    sig_m9b_seeds = np.full((len(SEEDS_P8_TORCH), d_len, n_sym), np.nan, dtype=np.float64)
    m9a_infos: dict[str, Any] = {}
    m9b_infos: dict[str, Any] = {}

    for si, seed in enumerate(SEEDS_P8_TORCH):
        ts_s = time.time()
        set_all_seeds(seed)
        m9a_mod, info_a, s_a = train_m9a_xasset(
            x_std_daily, missing_count_daily, top30_daily, mh_targets, mh_masks,
            train_days, val_days, dev,
            seed=seed, max_epochs=args.max_epochs_m9a, patience=6, batch_size=16, lr=5e-4, weight_decay=3e-2,
        )
        torch.save(m9a_mod.state_dict(), CKPT_DIR / f"m9a_seed{seed}.pt")
        sig_m9a_seeds[si] = s_a
        m9a_infos[str(seed)] = info_a

        set_all_seeds(seed)
        m9b_mod, info_b, s_b = train_m9b_xasset_hybrid(
            m9a_mod, x_std_daily, sig_m8, sigma_ann_daily, top30_daily, missing_count_daily, labels,
            train_days, val_days, dev,
            seed=seed, max_epochs=args.max_epochs_m9b, patience=5, chunk_len=32, lr=2e-4, weight_decay=3e-2, beta_res=0.05,
        )
        torch.save(m9b_mod.state_dict(), CKPT_DIR / f"m9b_seed{seed}.pt")
        sig_m9b_seeds[si] = s_b
        m9b_infos[str(seed)] = info_b
        print(
            f"      Seed {seed} ({time.time()-ts_s:.1f}s) | "
            f"M9a best_ep={info_a['best_epoch']}/{info_a['epochs_ran']} val={info_a['best_val_loss']:.4f} vram={info_a['peak_vram_mb']:.0f}MB | "
            f"M9b best_ep={info_b['best_epoch']}/{info_b['epochs_ran']} val={info_b['best_val_loss']:+.6f} (ep0={info_b['val_loss_epoch0']:+.6f}, step0={info_b['step0_parity_err']})",
            flush=True,
        )

    sig_m9a = _safe_nanmean_axis0(sig_m9a_seeds)
    sig_m9b = _safe_nanmean_axis0(sig_m9b_seeds)
    sig_e6 = x_raw_daily[:, :, 0].copy()

    npz_path = CKPT_DIR / "signals_phase8.npz"
    np.savez_compressed(
        npz_path,
        day_idxs=day_idxs,
        day_ts_ms=day_ts_ms,
        symbols=np.asarray(panel.symbols),
        sig_E6=sig_e6,
        sig_M8=sig_m8,
        sig_M9a=sig_m9a,
        sig_M9b=sig_m9b,
        sig_M9a_seeds=sig_m9a_seeds,
        sig_M9b_seeds=sig_m9b_seeds,
    )

    # Signal correlations vs E6 on Selection top30_pit
    sel_t30 = np.zeros((d_len, n_sym), dtype=bool)
    sel_t30[sel_days] = top30_daily[sel_days]
    sig_corr: dict[str, Any] = {}
    for mk, smat in (("M8", sig_m8), ("M9a", sig_m9a), ("M9b", sig_m9b)):
        ok = sel_t30 & np.isfinite(sig_e6) & np.isfinite(smat)
        a, b = sig_e6[ok], smat[ok]
        corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")
        sig_corr[mk] = {"n_pairs": int(len(a)), "pearson_r_vs_e6": corr, "mean": float(np.mean(b)), "std": float(np.std(b, ddof=1))}

    # [6/9] Evaluate ALL 9 variants x 3 tracks x 2 costs
    print("[6/9] Evaluating 9 variants x 3 tracks x 2 costs...", flush=True)
    engine = BacktestEngine(panel=panel)
    tail_ctx_sel = build_tail_shock_market(panel, "selection")
    tail_ctx_pre = build_tail_shock_market(panel, "pretrain")
    sig_models: dict[str, SignalModel] = {
        "M8": M5LinearSignal(weights_path=None, precomputed_daily=sig_m8, day_ts_ms=day_ts_ms),
        "M9a": DailyMTFSignal(name="m9a_xasset", precomputed_daily=sig_m9a, day_ts_ms=day_ts_ms),
        "M9b": DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=day_ts_ms),
    }

    results_sel: list[dict[str, Any]] = []
    results_pre: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(account_size_usdt=trk["equity"], universe=trk["universe"])
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            cost = CostConfig(cost_mult=c_cfg["cost_mult"])
            for vid in VARIANTS:
                meta = VARIANT_META[vid]
                scfg = StrategyConfig(name=vid, signal_family=meta["signal_family"], sigma_target=meta["sigma_target"], g_max=meta["g_max"])
                smod = sig_models[meta["model"]]
                rp, _ = _run_diag_bt(engine, panel, BacktestConfig(strategy=scfg, account=acct, slice_name="pretrain", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_ctx_pre)
                results_pre.append(rp)
                rs, res_s = _run_diag_bt(engine, panel, BacktestConfig(strategy=scfg, account=acct, slice_name="selection", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_ctx_sel)
                if cname == "taker_1x":
                    rs["ex_sol_logg"] = _run_ex_sol_ablation(panel, scfg, smod, acct)
                else:
                    rs["ex_sol_logg"] = float("nan")
                results_sel.append(rs)
                sel_returns[(tid, cname, vid)] = res_s.hourly_net_r.copy()
                if cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    print(
                        f"      Sel {tid:20s} {vid:24s}: PnL=${rs['net_pnl_usdt']:+9.2f} "
                        f"Mo={rs['monthly_comp_return_pct']:+5.2f}% LogG={rs['ann_log_growth']:+.4f} "
                        f"NSR={rs['net_sharpe']:+.4f} DD={rs['max_drawdown_pct']:5.2f}% "
                        f"P30={rs['p_dd30_12m']:.4f}/{rs['p_dd30_12m_tail_rho1']:.4f} "
                        f"exSOL={rs['ex_sol_logg']:+.3f} Liq={rs['liquidations']}",
                        flush=True,
                    )

    # Seed dispersion on acct_10k_top30 taker_1x
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    seed_disp: dict[str, Any] = {}
    for mk, s_arr in (("M9a", sig_m9a_seeds), ("M9b", sig_m9b_seeds)):
        scfg = StrategyConfig(name=mk, signal_family=MODEL_FAM[mk], sigma_target=0.12, g_max=1.0)
        srs, lgs = [], []
        for si, seed in enumerate(SEEDS_P8_TORCH):
            sm_s = DailyMTFSignal(name=f"{mk}_s{seed}", precomputed_daily=s_arr[si], day_ts_ms=day_ts_ms)
            r = engine.run(BacktestConfig(strategy=scfg, account=acct_10k, slice_name="selection", skip_mc=True), signal_model=sm_s)
            srs.append(float(r.metrics["net_sharpe"]))
            lgs.append(float(r.metrics["ann_log_growth"]))
        seed_disp[mk] = {
            "sr_min": min(srs), "sr_max": max(srs), "sr_std": float(np.std(srs, ddof=1)),
            "logg_min": min(lgs), "logg_max": max(lgs), "logg_std": float(np.std(lgs, ddof=1)),
            "per_seed_sr": dict(zip(map(str, SEEDS_P8_TORCH), srs)),
        }

    # [7/9] Pooled DSR(498/505/508) & paired 168h bootstrap vs P1 and N4
    print("[7/9] Computing DSR(498/505/508) & paired 168h block-bootstrap diffs...", flush=True)
    prior_df = pd.read_parquet(TRIALS_PARQUET)
    sanitized_prior_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
        "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
        "phase7_daily_mtf",
    }
    prior_sel_sr = prior_df.loc[
        prior_df["phase"].isin(sanitized_prior_phases)
        & (prior_df["slice"] == "selection")
        & (prior_df["metric_name"] == "net_sharpe"),
        "metric_value",
    ].astype(float).to_numpy()
    assert len(prior_sel_sr) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING}, got {len(prior_sel_sr)}"
    p8_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    all_sr_hourly = (prior_sel_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p8_sr_hourly
    assert len(all_sr_hourly) == K_NOMINAL_EXITING
    var_sr_hourly = float(np.var(all_sr_hourly, ddof=1))

    for r in results_sel:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        d498 = _compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_hourly)
        d505 = _compute_dsr(rr, k_trials=K_AUDIT_BASE, var_sr_hourly=var_sr_hourly)
        d508 = _compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_hourly)
        r["dsr_k498"] = float(d498["dsr"])
        r["dsr_k505"] = float(d505["dsr"])
        r["dsr_k508"] = float(d508["dsr"])
        r["psr_k1"] = float(_psr_k1(rr))

    # Paired bootstrap vs locked anchors across 1x / 2x / 5x on acct_10k_top30 taker_1x (B=10,000)
    p1_r = engine.run(BacktestConfig(strategy=get_strategy_preset("p1_e6"), account=acct_10k, slice_name="selection", skip_mc=True))
    n4_r = engine.run(BacktestConfig(strategy=get_strategy_preset("n4_btcspill"), account=acct_10k, slice_name="selection", skip_mc=True))
    l1_r = engine.run(BacktestConfig(strategy=StrategyConfig(name="l1_e6_lev2x_s24", signal_family="e6", sigma_target=0.24, g_max=2.0), account=acct_10k, slice_name="selection", skip_mc=True))
    s1_2x_r = engine.run(BacktestConfig(strategy=get_strategy_preset("s1_e6_btc_2x"), account=acct_10k, slice_name="selection", skip_mc=True))
    n4_5x_r = engine.run(BacktestConfig(strategy=get_strategy_preset("n4_btcspill_5x"), account=acct_10k, slice_name="selection", skip_mc=True))
    s1_5x_r = engine.run(BacktestConfig(strategy=get_strategy_preset("s1_e6_btc_5x"), account=acct_10k, slice_name="selection", skip_mc=True))

    paired_10k: dict[str, Any] = {}
    for mk in MODELS:
        v1 = f"{MODEL_PREFIX[mk]}_s12"
        rr1 = sel_returns[("acct_10k_top30", "taker_1x", v1)]
        paired_10k[f"{v1}-P1"] = paired_block_boot_p4(rr1, p1_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v1}-P1") % 1000)
        paired_10k[f"{v1}-N4"] = paired_block_boot_p4(rr1, n4_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v1}-N4") % 1000)
        v2 = f"{MODEL_PREFIX[mk]}_lev2x_s24"
        rr2 = sel_returns[("acct_10k_top30", "taker_1x", v2)]
        paired_10k[f"{v2}-L1"] = paired_block_boot_p4(rr2, l1_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v2}-L1") % 1000)
        paired_10k[f"{v2}-S1_2x"] = paired_block_boot_p4(rr2, s1_2x_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v2}-S1_2x") % 1000)
        v5 = f"{MODEL_PREFIX[mk]}_lev5x_s60"
        rr5 = sel_returns[("acct_10k_top30", "taker_1x", v5)]
        paired_10k[f"{v5}-N4_5x"] = paired_block_boot_p4(rr5, n4_5x_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v5}-N4_5x") % 1000)
        paired_10k[f"{v5}-S1_5x"] = paired_block_boot_p4(rr5, s1_5x_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P8, seed=SEED_P8_BOOT + hash_id_to_int(f"{v5}-S1_5x") % 1000)

    # All 4 preregistered gates evaluation (P8-1X, P8-2X, P8-5X, P8-BAR-A)
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_sel}
    gates: dict[str, Any] = {}
    for mk in MODELS:
        # P8-1X
        v1 = f"{MODEL_PREFIX[mk]}_s12"
        r1 = by_sel[("acct_10k_top30", "taker_1x", v1)]
        r1_2x = by_sel[("acct_10k_top30", "taker_2x", v1)]
        p_vs_p1 = 1.0 - float(paired_10k[f"{v1}-P1"]["p_delta_logg_gt0"])
        p_vs_n4 = 1.0 - float(paired_10k[f"{v1}-N4"]["p_delta_logg_gt0"])
        ok_1x = (
            r1["net_pnl_usdt"] > ANCHOR_P1_SEL_10K_PNL
            and r1["net_pnl_usdt"] > ANCHOR_N4_SEL_10K_PNL
            and p_vs_p1 < 0.05 and p_vs_n4 < 0.05
            and r1["p_dd30_12m"] < 0.05
            and r1["dsr_k498"] >= 0.95 and r1["dsr_k508"] >= 0.95
            and r1["ex_sol_logg"] > 0.0 and r1["ex_2023_03_logg"] > 0.0
            and r1_2x["ann_log_growth"] > 0.0 and (not r1["ruin"])
        )
        gates.setdefault(v1, {}).update({"P8-1X": "PASS" if ok_1x else "FAIL", "p_vs_P1": p_vs_p1, "p_vs_N4": p_vs_n4})

        # P8-2X
        v2 = f"{MODEL_PREFIX[mk]}_lev2x_s24"
        r2 = by_sel[("acct_10k_top30", "taker_1x", v2)]
        r2_2x = by_sel[("acct_10k_top30", "taker_2x", v2)]
        ok_2x = (
            r2["net_pnl_usdt"] > ANCHOR_L1_SEL_10K_PNL
            and r2["net_pnl_usdt"] > ANCHOR_S1_2X_SEL_10K_PNL
            and r2["p_dd30_12m"] < 0.05
            and r2["dsr_k498"] >= 0.95 and r2["dsr_k508"] >= 0.95
            and r2["ex_sol_logg"] > 0.0 and r2["ex_2023_03_logg"] > 0.0
            and r2_2x["ann_log_growth"] > 0.0 and (not r2["ruin"])
        )
        gates.setdefault(v2, {}).update({
            "P8-2X": "PASS" if ok_2x else "FAIL",
            "p_vs_L1": 1.0 - float(paired_10k[f"{v2}-L1"]["p_delta_logg_gt0"]),
            "p_vs_S1_2x": 1.0 - float(paired_10k[f"{v2}-S1_2x"]["p_delta_logg_gt0"]),
        })

        # P8-5X (research-only risk disclosure gate)
        v5 = f"{MODEL_PREFIX[mk]}_lev5x_s60"
        r5 = by_sel[("acct_10k_top30", "taker_1x", v5)]
        r5_2x = by_sel[("acct_10k_top30", "taker_2x", v5)]
        ok_5x = (
            r5["net_pnl_usdt"] > ANCHOR_N4_5X_SEL_10K_PNL
            and r5["net_pnl_usdt"] > ANCHOR_S1_5X_SEL_10K_PNL
        )
        gates.setdefault(v5, {}).update({
            "P8-5X": "PASS_BEATS_BENCHMARKS_RESEARCH_ONLY" if ok_5x else "FAIL",
            "p_vs_N4_5x": 1.0 - float(paired_10k[f"{v5}-N4_5x"]["p_delta_logg_gt0"]),
            "p_vs_S1_5x": 1.0 - float(paired_10k[f"{v5}-S1_5x"]["p_delta_logg_gt0"]),
            "p30_base": r5["p_dd30_12m"],
            "p30_rho1": r5["p_dd30_12m_tail_rho1"],
            "flash_crash_30pct_ruin": r5["flash_crash_30pct"]["liquidated_ruin"],
            "min_eq_mm_ratio": r5["min_eq_mm_ratio"],
            "taker_2x_net_pnl_usdt": r5_2x["net_pnl_usdt"],
        })

    # P8-BAR-A ($100 alt5_pit_nosurv) across ALL 9 variants
    for vid in VARIANTS:
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        net_after_2mo = r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        ok_bara = (net_after_2mo > 0.0) and (r100["ex_sol_logg"] > 0.0) and (r100["p_dd30_12m"] < 0.05) and (not r100["ruin"])
        gates.setdefault(vid, {})["P8-BAR-A"] = "PASS" if ok_bara else "FAIL"

    # [8/9] Independent NautilusTrader cross-check on top Phase 8 1x model
    top_1x_vid = max(("M8_lin8_cal_s12", "M9a_xasset_s12", "M9b_xasset_s12"), key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"])
    top_meta = VARIANT_META[top_1x_vid]
    print(f"[8/9] Running NautilusTrader 1.231.0 cross-check on top Phase 8 1x model: {top_1x_vid}...", flush=True)
    nt_res = run_nautilus_comparison(
        BacktestConfig(
            strategy=StrategyConfig(name=top_1x_vid, signal_family=top_meta["signal_family"], sigma_target=0.12, g_max=1.0),
            account=acct_10k,
            slice_name="selection",
            skip_mc=True,
        ),
        panel=panel,
        signal_model=sig_models[top_meta["model"]],
        fill_mode="p_fill",
    )
    print(
        f"      NautilusTrader {top_1x_vid}: Custom=${nt_res['custom_net_pnl_usdt']:+.2f} | "
        f"NT=${nt_res['nautilus_reconciled_net_pnl_usdt']:+.2f} | Δ={nt_res['net_pnl_diff_usdt']:+.2f} "
        f"({nt_res['net_pnl_diff_pct_of_pnl']:.2f}%) | {'PASS' if nt_res['parity_ok_5pct'] else 'FAIL'}",
        flush=True,
    )

    # [9/9] Append +486 rows to research/trials.parquet
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_trials_append:
        print(f"[9/9] Appending +{EXPECTED_ROWS_APPEND} rows to research/trials.parquet...", flush=True)
        new_rows: list[dict[str, Any]] = []
        tnum = TRIAL_ID_START_NUM - 1
        for r in results_sel:
            mk = r["model"]
            sd = seed_disp.get(mk)
            smin = f"{sd['sr_min']:.4f}" if sd else "n/a"
            smax = f"{sd['sr_max']:.4f}" if sd else "n/a"
            notes = (
                f"phase={PHASE_TAG};model={mk};mode={r['mode']};cost_regime={r['cost_regime']};"
                f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit_base={K_AUDIT_BASE};"
                f"K_audit_grid={K_AUDIT_EXITING};dsr_k505={r['dsr_k505']:.4f};dsr_k508={r['dsr_k508']:.4f};"
                f"psr_k1={r['psr_k1']:.4f};monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
                f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
                f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f};m8_selected_shrinkage={sel_sh};"
                f"seed_min_sr={smin};seed_max_sr={smax}"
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
                "dsr_running": (r["dsr_k498"], float("nan"), float("nan")),
            }
            for mname, (mv, clo, chi) in m_vals.items():
                tnum += 1
                new_rows.append({
                    "trial_id": f"P8-{tnum:04d}",
                    "phase": PHASE_TAG,
                    "date_utc": date_str,
                    "author": "ml_engineer",
                    "variant_name": f"{r['variant_id']}_{r['cost_regime']}",
                    "universe": r["universe"],
                    "account_size_usdt": r["equity_start_usdt"],
                    "slice": "selection",
                    "metric_name": mname,
                    "metric_value": float(mv),
                    "ci_low": float(clo),
                    "ci_high": float(chi),
                    "status": "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k498"] < 0.50 else "PASS_DSR"),
                    "notes": notes,
                    "code_ref": "research/phase8/run_phase8_gpu_models.py",
                })
        assert len(new_rows) == EXPECTED_ROWS_APPEND
        add_df = normalise_trials_frame(pd.DataFrame(new_rows, columns=TRIALS_COLUMNS))
        append_trials_rows(add_df, path=TRIALS_PARQUET)
        rows_after = count_trials_rows(TRIALS_PARQUET)
        assert rows_after == EXPECTED_TRIALS_AFTER, f"Expected {EXPECTED_TRIALS_AFTER}, got {rows_after}"
    else:
        rows_after = rows_before

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "prereg_sha256": prereg_sha,
        "device_info": dev_info,
        "benchmark_cpu": bench_cpu,
        "benchmark_gpu": bench_gpu,
        "gpu_speedup_vs_cpu": round(speedup, 3),
        "architecture_tests": arch_tests,
        "m8_training": m8_ckpt,
        "m9a_training": m9a_infos,
        "m9b_training": m9b_infos,
        "signal_corr_vs_e6": sig_corr,
        "seed_dispersion_10k_sel_1x": seed_disp,
        "paired_diffs_10k_sel_1x": paired_10k,
        "gates": gates,
        "top_1x_nautilus_check": nt_res,
        "multiple_testing": {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_appended": rows_after - rows_before,
            "k_nominal": K_NOMINAL_EXITING,
            "k_audit_base": K_AUDIT_BASE,
            "k_audit_grid": K_AUDIT_EXITING,
            "var_sr_hourly": var_sr_hourly,
        },
        "results_selection": results_sel,
        "results_pretrain": results_pre,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise markdown report
    lines = [
        "# Phase 8 Report — Enlarged GPU Cross-Asset Transformer (`~251k` params), `M8_lin8_cal` & NautilusTrader Check",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}` (`elapsed {payload['elapsed_s']:.1f}s`)",
        f"- **Prereg SHA-256:** `{prereg_sha}` (`PASS`)",
        f"- **Hardware:** `{dev_info['device_name']}` (`torch {dev_info['torch_version']}`, `hip={dev_info['hip_version']}`, `device={dev_info['device']}`)",
        f"- **GPU vs CPU Benchmark:** CPU `{bench_cpu['ms_per_step']:.1f} ms/step` vs `{dev_info['device']}` `{bench_gpu['ms_per_step']:.1f} ms/step` (**`{speedup:.2f}×`**, peak VRAM `{bench_gpu['peak_vram_mb']:.1f} MB`)",
        f"- **Multiple-Testing Ledger:** `{rows_before} -> {rows_after}` (`K_nominal={K_NOMINAL_EXITING}`, `K_audit_base={K_AUDIT_BASE}`, `K_audit_grid={K_AUDIT_EXITING}`)",
        f"- **NautilusTrader Cross-Check (`{top_1x_vid}`):** Custom `${nt_res['custom_net_pnl_usdt']:+.2f}` vs NT `${nt_res['nautilus_reconciled_net_pnl_usdt']:+.2f}` (`Δ=${nt_res['net_pnl_diff_usdt']:+.2f}`, `{nt_res['net_pnl_diff_pct_of_pnl']:.2f}%`, `{'PASS' if nt_res['parity_ok_5pct'] else 'FAIL'}`)",
        "",
        "## Selection OOS — `$10,000 top30_pit` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Ann LogG | Net SR | Max DD | `P30` Base / `ρ=1` | `ex-SOL` | `ex-23-03` | `2×` LogG | `DSR(498/508)` | `-30%` Gap |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for vid in VARIANTS:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        fc = "RUIN" if r1["flash_crash_30pct"]["liquidated_ruin"] else "SURV"
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | "
            f"`{r1['net_sharpe']:+.4f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']:.4f}/{r1['p_dd30_12m_tail_rho1']:.4f}` | "
            f"`{r1['ex_sol_logg']:+.3f}` | `{r1['ex_2023_03_logg']:+.3f}` | `{r2['ann_log_growth']:+.4f}` | "
            f"`{r1['dsr_k498']*100:.2f}%/{r1['dsr_k508']*100:.2f}%` | `{fc}` |"
        )
    lines.extend([
        "",
        "## Selection OOS — `$100 alt5_pit_nosurv` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Avg ($) | Ann (%) | Max DD | `P30` Base | `$2/mo` Net | `ex-SOL` | Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for vid in VARIANTS:
        r1 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        f2 = r1["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        g_tag = gates.get(vid, {}).get("P8-BAR-A", "n/a")
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+.2f}` | `${r1['net_pnl_usdt']/14.17:+.2f}` | `{r1['ann_comp_return_pct']:+.1f}%` | "
            f"`{r1['max_drawdown_pct']:.1f}%` | `{r1['p_dd30_12m']:.3f}` | `${f2:+.2f}` | `{r1['ex_sol_logg']:+.3f}` | `{g_tag}` |"
        )
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
