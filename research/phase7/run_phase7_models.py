"""Phase 7 — Daily 00:00Z Multi-Timeframe Factor Set (M5_lin8), Low-Capacity Causal
Momentum-Transformer (M6a-M6c), Post-Hoc Benchmark (S1) & Multiple-Testing Ledger Update.

Strictly implements locked ``research/phase7/phase7_preregistration.md``
(SHA-256 verified against ``research/phase7/phase7_preregistration.sha256`` at runtime).

Imports model, feature, and simulator logic directly from ``src/trade/`` (zero duplicated
model/feature/simulator code). Reuses Phase 2/4/4B audited bootstrap, DSR, and Monte Carlo
diagnostics directly.

Evaluates ALL 15 locked variants (5 models x 3 leverage modes: 1x, 2x, 5x):
  - S1_e6btc_{s12,lev2x_s24,lev5x_s60}        (POST_HOC_ABLATION_BENCHMARK)
  - M5_lin8_{s12,lev2x_s24,lev5x_s60}         (8-param zero-intercept linear)
  - M6a_dmtf_pre_{s12,lev2x_s24,lev5x_s60}    (3-seed multi-horizon pre-train, frozen)
  - M6b_dmtf_pt_{s12,lev2x_s24,lev5x_s60}     (3-seed zero-init M5-res, frozen)
  - M6c_dmtf_cont_{s12,lev2x_s24,lev5x_s60}   (3-seed contiguous weekly continual + SBS)

Across 3 tracks x 2 cost regimes on Selection (primary OOS; +810 rows to trials.parquet,
P7-4240..P7-5049, K_nominal=444, K_audit_grid=451) and Pre-training (IN_SAMPLE_PRETRAIN
caveat for fitted models).

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import contextlib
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

# Audited clean package imports (ZERO duplicated model/feature/simulator code)
import trade.engine.backtest as bt_mod
from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import (
    DAY_MS,
    GAP1_START_MS,
    HOUR_MS,
    PRETRAIN_END_MS,
    SEALED_CUTOFF_MS,
    assert_unsealed,
)
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.signals.base import SignalModel
from trade.signals.daily_mtf import (
    EXPECTED_M6A_PARAMS,
    EXPECTED_M6BC_PARAMS,
    EXPECTED_M6_BACKBONE_PARAMS,
    DailyMomentumTransformer,
    DailyMTFSignal,
    compute_multihorizon_targets,
    run_m6c_continual,
    train_m6a_pretrain,
    train_m6b_posttrain,
)
from trade.signals.factors import (
    CORE_FACTOR_NAMES,
    DAILY_FEATURE_NAMES,
    build_daily_features_12,
)
from trade.signals.meta_linear import (
    M5LinearSignal,
    compute_daily_labels_and_costs,
    train_m5_linear,
)
from trade.signals.n4_btcspill import S1E6BTCBlendSignal

# Audited Phase 2 / 4 / 4B statistical & MC machinery
from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_BOOT,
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
from research.pipeline.artifacts import (
    TRIALS_COLUMNS,
    append_trials_rows,
    count_trials_rows,
    normalise_trials_frame,
    read_trials,
)

# ---------------------------------------------------------------------------
# Phase 7 Locked Constants (phase7_preregistration.md)
# ---------------------------------------------------------------------------

PHASE7_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE7_DIR / "phase7_preregistration.md"
PREREG_SHA_PATH = PHASE7_DIR / "phase7_preregistration.sha256"
CKPT_DIR = PHASE7_DIR / "checkpoints"
RESULTS_JSON_PATH = PHASE7_DIR / "phase7_results.json"
REPORT_MD_PATH = PHASE7_DIR / "phase7_report.md"

PHASE_TAG = "phase7_daily_mtf"
SEEDS_P7_TORCH: tuple[int, ...] = (20260701, 20260702, 20260703)
SEED_P7_M5: int = 20260701
SEED_P7_BOOT: int = 20260711
SEED_P7_MC_DD: int = 20260712

EXPECTED_TRIALS_BEFORE: int = 4239
EXPECTED_ROWS_APPEND: int = 810
EXPECTED_TRIALS_AFTER: int = 5049
TRIAL_ID_START_NUM: int = 4240
K_NOMINAL_ENTERING: int = 354
K_NOMINAL_NEW: int = 90
K_NOMINAL_EXITING: int = 444
K_AUDIT_EXITING: int = 451

# Verified entering baseline anchors (Sec 1.3, NOT re-added to trials.parquet)
ANCHOR_P1_SEL_10K_PNL: float = 1971.55
ANCHOR_P1_SEL_10K_LOGG: float = 0.1524
ANCHOR_P1_SEL_10K_NSR: float = 1.1590
ANCHOR_P1_PRE_10K_LOGG: float = 0.1349
ANCHOR_L1_SEL_10K_PNL: float = 4326.03
ANCHOR_L1_SEL_10K_LOGG: float = 0.3045
ANCHOR_L1_SEL_10K_NSR: float = 1.2255
ANCHOR_L3_SEL_10K_PNL: float = 11887.13
ANCHOR_L3_SEL_10K_LOGG: float = 0.6634
ANCHOR_L3_SEL_10K_NSR: float = 1.2978
ANCHOR_N4_5X_SEL_10K_PNL: float = 18800.10
ANCHOR_N4_5X_SEL_10K_LOGG: float = 0.8959
ANCHOR_N4_5X_SEL_10K_NSR: float = 1.6623

BAR_A_SEL_MONTHLY_PCT: float = 10.0
BAR_A_SEL_LOGG: float = 12.0 * math.log(1.10)  # 1.143722
BAR_A_PRE_MONTHLY_PCT: float = 3.0
BAR_A_PRE_LOGG: float = 12.0 * math.log(1.03)  # 0.354706

MODELS: tuple[str, ...] = ("S1", "M5", "M6a", "M6b", "M6c")
MODES: tuple[dict[str, Any], ...] = (
    {"mode": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0},
    {"mode": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0},
    {"mode": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0},
)
MODEL_PREFIX: dict[str, str] = {
    "S1": "S1_e6btc",
    "M5": "M5_lin8",
    "M6a": "M6a_dmtf_pre",
    "M6b": "M6b_dmtf_pt",
    "M6c": "M6c_dmtf_cont",
}
MODEL_FAM: dict[str, str] = {
    "S1": "s1_e6_btc",
    "M5": "m5_lin8",
    "M6a": "m6a_dmtf",
    "M6b": "m6b_dmtf",
    "M6c": "m6c_dmtf",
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
            "role": "POST_HOC_ABLATION_BENCHMARK" if _m == "S1" else "BLIND_OOS_CANDIDATE",
        }
VARIANTS_TUPLE: tuple[str, ...] = tuple(VARIANTS)

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
COST_REGIMES: tuple[dict[str, Any], ...] = (
    {"cost_regime": "taker_1x", "cost_mult": 1.0},
    {"cost_regime": "taker_2x", "cost_mult": 2.0},
)
METRIC_ORDER: tuple[str, ...] = (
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


# ---------------------------------------------------------------------------
# Integrity, Determinism & Pre-Result Unit Tests
# ---------------------------------------------------------------------------

def verify_prereg_lock() -> str:
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 7 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def assert_zero_oi_panel(panel: MarketPanel) -> None:
    field_names = [f.name for f in dataclasses.fields(panel)]
    bad = [
        fn for fn in field_names
        if ("open_interest" in fn.lower()) or (fn.lower() == "oi") or fn.lower().startswith("oi_") or fn.lower().endswith("_oi")
    ]
    if bad:
        raise AssertionError(f"OI fields forbidden in Phase 7 panel: {bad}")


def test_feature_future_perturbation(panel: MarketPanel, feats_base: dict[str, Any]) -> dict[str, Any]:
    """T0: perturb all raw hourly arrays strictly after cutoff t_cut and assert max|delta| == 0.0."""
    # Choose cutoff strictly inside Selection (2023-06-01 00:00Z) so Pre-train scaler is untouched too
    day_idxs = feats_base["day_idxs"]
    day_ts_ms = feats_base["day_ts_ms"]
    target_ms = int(pd.Timestamp("2023-06-01T00:00:00Z").value // 1_000_000)
    d_cut = int(np.searchsorted(day_ts_ms, target_ms))
    t_cut = int(day_idxs[d_cut])

    def _bump(arr: np.ndarray, scale: float = 1.37, offset: float = 0.013) -> np.ndarray:
        c = arr.copy()
        if np.issubdtype(c.dtype, np.floating):
            c[t_cut + 1 :] = np.where(np.isfinite(c[t_cut + 1 :]), c[t_cut + 1 :] * scale + offset, c[t_cut + 1 :])
        return c

    panel_pert = dataclasses.replace(
        panel,
        close=_bump(panel.close, 1.42, 0.25),
        quote_volume=_bump(panel.quote_volume, 2.1, 1000.0),
        taker_buy_quote_volume=_bump(panel.taker_buy_quote_volume, 1.8, 500.0),
        premium_close=_bump(panel.premium_close, -1.5, 0.008),
        funding_per_h=_bump(panel.funding_per_h, -2.0, 0.0002),
        r_1h=_bump(panel.r_1h, -1.3, 0.02),
        r_72h=_bump(panel.r_72h, -1.2, 0.05),
        r_168h=_bump(panel.r_168h, -1.2, 0.07),
        r_336h=_bump(panel.r_336h, -1.2, 0.09),
        r_720h=_bump(panel.r_720h, -1.2, 0.11),
        sigma_720=_bump(panel.sigma_720, 1.9, 0.005),
    )
    feats_pert = build_daily_features_12(
        panel_pert,
        scaler_params=feats_base["scaler"],
        assert_ofi_centered=False,
    )

    r0 = feats_base["x_raw_daily"][: d_cut + 1]
    r1 = feats_pert["x_raw_daily"][: d_cut + 1]
    nan_match = bool(np.array_equal(np.isnan(r0), np.isnan(r1)))
    fin_m = np.isfinite(r0) & np.isfinite(r1)
    max_raw_delta = float(np.max(np.abs(r1[fin_m] - r0[fin_m]))) if np.any(fin_m) else 0.0

    s0 = feats_base["x_std_daily"][: d_cut + 1]
    s1 = feats_pert["x_std_daily"][: d_cut + 1]
    max_std_delta = float(np.max(np.abs(s1 - s0)))

    assert nan_match, "NaN mask changed under future perturbation!"
    assert max_raw_delta == 0.0, f"Future perturbation leaked into x_raw_daily: max|d|={max_raw_delta}"
    assert max_std_delta == 0.0, f"Future perturbation leaked into x_std_daily: max|d|={max_std_delta}"
    return {
        "cutoff_utc": "2023-06-01T00:00:00+00:00",
        "d_cut": d_cut,
        "t_cut": t_cut,
        "nan_mask_identical": nan_match,
        "max_abs_delta_raw": max_raw_delta,
        "max_abs_delta_std": max_std_delta,
        "pass": True,
    }


def test_transformer_causality(head_type: str, expected_params: int) -> dict[str, Any]:
    """T0: verify exact causal masking (max|d_h(<=k)| == 0.0) & param count on DailyMomentumTransformer."""
    torch.manual_seed(SEEDS_P7_TORCH[0])
    model = DailyMomentumTransformer(head_type=head_type)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = (
        sum(p.numel() for p in model.input_proj.parameters() if p.requires_grad)
        + sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
        + sum(p.numel() for p in model.final_norm.parameters() if p.requires_grad)
    )
    assert n_params == expected_params, f"{head_type} param mismatch: {n_params} != {expected_params}"
    assert backbone_params == EXPECTED_M6_BACKBONE_PARAMS, (
        f"backbone param mismatch: {backbone_params} != {EXPECTED_M6_BACKBONE_PARAMS}"
    )

    captured: list[torch.Tensor] = []

    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
        captured.append(out.detach().clone())

    handle = model.final_norm.register_forward_hook(_hook)
    try:
        x = torch.randn(4, 32, 12, dtype=torch.float32)
        with torch.no_grad():
            captured.clear()
            y_base = model(x)
            h_base = captured[-1]
            max_delta = 0.0
            for k in (0, 7, 15, 24, 30):
                xp = x.clone()
                xp[:, k + 1 :, :] = xp[:, k + 1 :, :] + 100.0
                captured.clear()
                _ = model(xp)
                h_pert = captured[-1]
                d = float(torch.max(torch.abs(h_pert[:, : k + 1, :] - h_base[:, : k + 1, :])).item())
                max_delta = max(max_delta, d)
            # Also check output changes when final token changes (non-degenerate)
            xp_last = x.clone()
            xp_last[:, -1, :] += 5.0
            y_last = model(xp_last)
            last_sens = float(torch.max(torch.abs(y_last - y_base)).item())
    finally:
        handle.remove()

    assert max_delta == 0.0, f"Transformer({head_type}) future leak: max|d|={max_delta}"
    assert last_sens > 0.0, f"Transformer({head_type}) degenerate zero sensitivity!"
    return {
        "head_type": head_type,
        "trainable_params": int(n_params),
        "backbone_params": int(backbone_params),
        "max_abs_delta_past_tokens": max_delta,
        "last_token_sensitivity": last_sens,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# BacktestEngine Execution with Exact w_pre Observation for rho=1.0 Tail MC
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def observe_w_pre(panel: MarketPanel, s_idx: int, t_steps: int) -> Any:
    """Read-only observer capturing exact pre-bar held weights w_pre_list inside BacktestEngine.run().

    Zero edits to src/trade/ and zero duplicated simulator logic: intercepts only read-only
    arguments passed to ``check_cross_margin_liquidation`` (step 1 intra-bar check) and
    ``DailyLossBreaker.update`` (step 4 bar timestamp alignment).
    """
    w_pre_list: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array([], dtype=np.int64), np.array([], dtype=np.float64)) for _ in range(t_steps)
    ]
    start_ms = int(panel.ts_ms[s_idx])
    pending: dict[str, Any] = {"val": None}

    orig_check = bt_mod.check_cross_margin_liquidation
    orig_update = bt_mod.DailyLossBreaker.update

    def _wrapped_check(
        qtys: np.ndarray,
        ref_px: np.ndarray,
        mark_px: np.ndarray,
        equity_ref: float,
        mmr_arr: np.ndarray,
    ) -> tuple[bool, float, float, float]:
        # Step 1 intra-bar check passes distinct objects (last_fill_px, full_adv) and eq_before.
        # Step 3 close-mark check passes the same object (full_mk, full_mk).
        if ref_px is not mark_px and equity_ref > 0.0:
            hp = np.flatnonzero(qtys != 0.0)
            if len(hp) > 0:
                w = (qtys[hp] * ref_px[hp]) / equity_ref
                pending["val"] = (hp.copy(), w.copy())
        return orig_check(qtys, ref_px, mark_px, equity_ref, mmr_arr)

    def _wrapped_update(self: Any, ts_ms: int, equity: float) -> bool:
        step_i = (int(ts_ms) - start_ms) // HOUR_MS
        if 0 <= step_i < t_steps and pending["val"] is not None:
            w_pre_list[step_i] = pending["val"]
            pending["val"] = None
        else:
            pending["val"] = None
        return orig_update(self, ts_ms, equity)

    bt_mod.check_cross_margin_liquidation = _wrapped_check  # type: ignore[assignment]
    bt_mod.DailyLossBreaker.update = _wrapped_update  # type: ignore[method-assign]
    try:
        yield w_pre_list
    finally:
        bt_mod.check_cross_margin_liquidation = orig_check  # type: ignore[assignment]
        bt_mod.DailyLossBreaker.update = orig_update  # type: ignore[method-assign]


def run_backtest_with_diagnostics(
    engine: BacktestEngine,
    panel: MarketPanel,
    cfg: BacktestConfig,
    signal_model: SignalModel,
    *,
    variant_id: str,
    track_id: str,
    cost_regime: str,
    tail_ctx: tuple[np.ndarray, np.ndarray, np.ndarray],
    compute_boot_mc: bool = True,
    boot_seed: int = SEED_P7_BOOT,
    mc_seed: int = SEED_P7_MC_DD,
) -> tuple[dict[str, Any], BacktestResult]:
    """Run BacktestEngine(..., skip_mc=True) + audited Phase 2/4/4B bootstrap & base/tail MC."""
    slice_name = cfg.slice_name
    s_idx = panel.pretrain_start_idx if slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if slice_name == "pretrain" else panel.sel_end_idx
    t_steps = e_idx - s_idx + 1

    run_cfg = dataclasses.replace(cfg, skip_mc=True)
    with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
        bt_res = engine.run(run_cfg, signal_model=signal_model)

    m = dict(bt_res.metrics)
    r_net = bt_res.hourly_net_r
    r_gross = bt_res.hourly_gross_r
    hourly_non_price = r_net - r_gross
    ruin = bool(m["ruin"])
    net_sr = float(m["net_sharpe"])
    realized_vol_ann = float(np.std(r_net, ddof=1) * math.sqrt(HOURS_PER_YEAR)) if len(r_net) > 1 else 0.0
    kelly_gmax = float((max(net_sr, 0.0) ** 2) / 2.0)

    if compute_boot_mc:
        b_seed = boot_seed + (hash_id_to_int(f"{slice_name}|{track_id}|{cost_regime}|{variant_id}|boot") % 10000)
        m_seed_b = mc_seed + (hash_id_to_int(f"{slice_name}|{track_id}|{cost_regime}|{variant_id}|mc") % 10000)
        m_seed_t = mc_seed + (hash_id_to_int(f"{slice_name}|{track_id}|{cost_regime}|{variant_id}|tail") % 10000)

        boot_res = _circular_block_boot_sharpe(r_net, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=b_seed)
        ci_low = float(boot_res["boot_ci_low"])
        ci_high = float(boot_res["boot_ci_high"])
        l95_1s = float(boot_res["boot_l95"])

        if ruin:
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
            tail_mask, r_mkt_sl, sig_mkt_sl = tail_ctx
            rr_tail = r_net.copy()
            for step_i in range(1, t_steps):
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
    else:
        ci_low, ci_high, l95_1s = float("nan"), float("nan"), float("nan")
        mc_base = {"p_dd30_12m": float("nan"), "median_max_dd_pct": float("nan"), "p95_max_dd_pct": float("nan"), "p99_max_dd_pct": float("nan"), "breaker_trip_path_rate": float("nan")}
        mc_tail = dict(mc_base)

    meta = VARIANT_META.get(variant_id, {})
    model_key = str(meta.get("model", variant_id))
    in_sample_flag = (slice_name == "pretrain") and (model_key in ("M5", "M6a", "M6b", "M6c"))

    rec: dict[str, Any] = {
        "variant_id": variant_id,
        "model": model_key,
        "role": meta.get("role", "REFERENCE_ANCHOR"),
        "mode": meta.get("mode", "ref"),
        "slice": slice_name,
        "sample_caveat": (
            "POST_HOC_ABLATION_BENCHMARK"
            if model_key == "S1"
            else ("IN_SAMPLE_PRETRAIN" if in_sample_flag else "OOS_BLIND")
        ),
        "track_id": track_id,
        "universe": cfg.account.universe,
        "account_size_usdt": float(cfg.account.account_size_usdt),
        "cost_regime": cost_regime,
        "sigma_target": float(cfg.strategy.sigma_target),
        "g_max": float(cfg.strategy.g_max),
        "equity_start_usdt": float(m["equity_start_usdt"]),
        "equity_end_usdt": float(m["equity_end_usdt"]),
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "net_return_pct": float(m["net_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_comp_return_pct": float(m["ann_comp_return_pct"]),
        "net_sharpe": net_sr,
        "gross_sharpe": float(m["gross_sharpe"]),
        "net_sharpe_ci_low": ci_low,
        "net_sharpe_ci_high": ci_high,
        "net_sharpe_l95_1s": l95_1s,
        "realized_vol_ann": realized_vol_ann,
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": float(mc_base["p_dd30_12m"]),
        "p_dd30_12m_tail_rho1": float(mc_tail["p_dd30_12m"]),
        "mc_base": mc_base,
        "mc_tail_rho1": mc_tail,
        "liquidations": int(m["liquidations"]),
        "ruin": ruin,
        "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
        "kelly_ceiling_gmax": kelly_gmax,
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
        "t_hours": int(m["t_hours"]),
        "months": float(m["months"]),
        "years": float(m["years"]),
        "fixed_cost_scenarios": m["fixed_cost_scenarios"],
    }
    return rec, bt_res


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------

def _fmt_ratio(v: float | None) -> str:
    return "inf" if v is None else f"{v:.2f}"


def write_markdown_report(payload: dict[str, Any], out_path: Path) -> None:
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_selection"]}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_pretrain"]}
    ut = payload["unit_tests"]
    ofi = ut["ofi_diagnostics"]
    mt = payload["multiple_testing"]
    m5 = payload["m5_training"]
    m6_info = payload["m6_training"]
    seed_disp = payload["seed_dispersion_10k_sel_1x"]
    sig_corr = payload["signal_corr_vs_e6_sel_top30"]
    gates = payload["preliminary_gates"]

    lines: list[str] = []
    lines.append("# Phase 7 Report — Daily `00:00Z` Multi-Timeframe Factor Set (`M5_lin8`), Causal Daily MTF (`M6a`–`M6c`) & Post-Hoc `S1`")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase7_preregistration.sha256`)")
    lines.append(f"- **Hard Seal (`assert_unsealed`):** **`PASS`** — `max(ts_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) `< {SEALED_CUTOFF_MS}`; **0 OI fields** (`measured`).")
    lines.append(f"- **Determinism & Seeds (`assumed` locked constants):** `torch {torch.__version__}`, `threads=6`, `deterministic=True`, `SEEDS_P7_TORCH={list(SEEDS_P7_TORCH)}`, `SEED_P7_M5={SEED_P7_M5}`, `SEED_P7_BOOT={SEED_P7_BOOT}`, `SEED_P7_MC_DD={SEED_P7_MC_DD}`.")
    lines.append(f"- **Multiple-Testing Ledger (`trials.parquet`):** `{mt['rows_before']}` → **`{mt['rows_after']}`** rows (`+{mt['rows_appended']}`, `{mt['first_id']}..{mt['last_id']}`), `K_nominal = {mt['k_nominal_exiting']}` (`K_audit_grid = {mt['k_audit_exiting']}`), pooled `var_sr_hourly = {mt['var_sr_hourly']:.6e}` (`measured`).")
    lines.append("")

    # 1. Pre-result unit tests
    lines.append("## 1. Mandatory Pre-Result Unit Checks (`measured`)")
    lines.append("")
    lines.append("| Check | Result | Measured Value |")
    lines.append("| --- | :---: | --- |")
    lines.append(f"| `s_ofi_z` Pre-train `top30_pit` mean (`RT-P6-02`) | **`{'PASS' if ut['ofi_centered_pass'] else 'FAIL'}`** | `mean={ofi['pretrain_mean']:+.4f}` ∈ `[-0.15, +0.15]`, `med={ofi['pretrain_median']:+.4f}`, `%<0={ofi['pretrain_pct_neg']:.1f}%`, `BTC %>0={ofi['pretrain_btc_pct_pos']:.1f}%`, `%|s|>0.9={ofi['pretrain_pct_abs_gt_09']:.1f}%` {'(`FLAG >25%`)' if ofi['pretrain_pct_abs_gt_09'] > 25.0 else ''} |")
    ff = ut["feature_future_perturbation"]
    lines.append(f"| `T0` `build_daily_features_12` future perturbation | **`PASS`** | `max|Δraw|={ff['max_abs_delta_raw']:.1f}`, `max|Δstd|={ff['max_abs_delta_std']:.1f}`, NaN mask identical=`{ff['nan_mask_identical']}` (cutoff `{ff['cutoff_utc']}`) |")
    tm6a = ut["transformer_m6a_causality"]
    tm6bc = ut["transformer_m6bc_causality"]
    lines.append(f"| `T0` `M6a` causal mask & params | **`PASS`** | `params={tm6a['trainable_params']}` (backbone `{tm6a['backbone_params']}`), `max|Δ(<=k)|={tm6a['max_abs_delta_past_tokens']:.1f}`, last-tok sens=`{tm6a['last_token_sensitivity']:.4f}` |")
    lines.append(f"| `T0` `M6b/c` causal mask & params | **`PASS`** | `params={tm6bc['trainable_params']}` (backbone `{tm6bc['backbone_params']}`), `max|Δ(<=k)|={tm6bc['max_abs_delta_past_tokens']:.1f}`, last-tok sens=`{tm6bc['last_token_sensitivity']:.4f}` |")
    lines.append(f"| `M5_lin8` param count & Purge Gap 1 | **`PASS`** | `params=8`, `max_label_end_ms={m5['max_label_end_ms']} < GAP1_START_MS={GAP1_START_MS}` |")
    s0_errs = m6_info["m6b_step0_max_abs_err_by_seed"]
    lines.append(f"| `M6b` step-0 exact `M5` parity (3 seeds) | **`PASS`** | `{s0_errs}` (all `== 0.0`) |")
    m6c_gaps = {str(s): m6_info["m6c_stats_by_seed"][str(s)]["max_target_minus_cutoff_ms"] for s in SEEDS_P7_TORCH}
    lines.append(f"| `M6c` contiguous `1d` chunks & `<= t-26h` maturity | **`PASS`** | `0` dupes, `100%` `1d` spacing, `max(target-cutoff) ms = {m6c_gaps}` (`<= 0`) |")
    sp = ut["simulator_parity"]
    for pk, pv in sp.items():
        lines.append(f"| Simulator parity `{pk}` | **`PASS`** | replay `+$`=`{pv['replay_pnl']:+.2f}` vs anchor `{pv['anchor_pnl']:+.2f}` (`|Δ|=${pv['abs_diff']:.4f} < ${pv['tol']:.2f}`) |")
    lines.append("")

    # 2. M5 weights, M6c SBS swap rates, Signal correlations
    lines.append("## 2. Trained `M5_lin8` Weights, `M6c` `SBS` Swap Rates & Signal Correlation vs `E6` (`measured`)")
    lines.append("")
    lines.append(f"**`M5_lin8`** (`n_train_days={m5['n_train_days']}`, `n_valid_coin_days={m5['n_valid_coin_days']}`, loss `{m5['loss_history'][0]:+.6f}` → `{m5['loss_history'][-1]:+.6f}`):")
    lines.append("")
    lines.append("| Factor | Weight (`w_k`) |")
    lines.append("| --- | ---: |")
    for fn, wv in m5["weights"].items():
        lines.append(f"| `{fn}` | `{wv:+.5f}` |")
    lines.append("")
    lines.append("**`M6c` Weekly `SBS` Swap Rates (per seed):**")
    lines.append("")
    lines.append("| Seed | Weeks | Swaps | Swap Rate | `max(label_end - cutoff) ms` |")
    lines.append("| :---: | ---: | ---: | ---: | ---: |")
    for s in SEEDS_P7_TORCH:
        st = m6_info["m6c_stats_by_seed"][str(s)]
        lines.append(f"| `{s}` | `{st['n_weeks']}` | `{st['n_swaps']}` | `{st['sbs_swap_rate']*100:.1f}%` | `{st['max_target_minus_cutoff_ms']}` |")
    lines.append("")
    lines.append("**Selection `top30_pit` Daily Signal Pearson Correlation vs `E6`:**")
    lines.append("")
    lines.append("| Signal | `n_pairs` | Pearson `r` vs `E6` | Mean | Std |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for mk, cv in sig_corr.items():
        lines.append(f"| `{mk}` | `{cv['n_pairs']}` | `{cv['pearson_r_vs_e6']:+.4f}` | `{cv['mean']:+.4f}` | `{cv['std']:.4f}` |")
    lines.append("")

    # 3. Main Selection Tables (acct_10k_top30 and acct_100_alt5_nosurv)
    for tid, title in (
        ("acct_10k_top30", "3A. Selection OOS — `acct_10k_top30` (`$10,000`, `taker_1x` primary; `taker_2x` shown)"),
        ("acct_1k_top30", "3B. Selection OOS — `acct_1k_top30` (`$1,000`, `taker_1x`)"),
        ("acct_100_alt5_nosurv", "3C. Selection OOS — `acct_100_alt5_nosurv` (`$100` Zero-Survivorship, `taker_1x`)"),
    ):
        lines.append(f"## {title} (`measured`)")
        lines.append("")
        lines.append("| Variant | Role | Net PnL ($) | Mo Comp (%) | Ann LogG | Net SR (`95% CI`) | Gross SR | Max DD (%) | `P30` Base / `ρ=1.0` | Liq/Brk | `2×` LogG | `DSR(444)` / `DSR(451)` | `PSR(1)` |")
        lines.append("| --- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: | :---: | ---: |")
        for vid in VARIANTS:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            role_tag = "POST_HOC" if r1["model"] == "S1" else "BLIND_OOS"
            lines.append(
                f"| `{vid}` | `{role_tag}` | `${r1['net_pnl_usdt']:+.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | "
                f"`{r1['net_sharpe']:+.4f}` (`{r1['net_sharpe_ci_low']:+.2f},{r1['net_sharpe_ci_high']:+.2f}`) | `{r1['gross_sharpe']:+.4f}` | "
                f"`{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']:.4f}` / `{r1['p_dd30_12m_tail_rho1']:.4f}` | "
                f"`{r1['liquidations']}/{r1['breaker_trips']}` | `{r2['ann_log_growth']:+.4f}` | "
                f"`{r1['dsr_k444']*100:.2f}%` / `{r1['dsr_k451']*100:.2f}%` | `{r1['psr_k1']*100:.2f}%` |"
            )
        lines.append("")

    # 4. Pre-training reference table (acct_10k_top30 taker_1x)
    lines.append("## 4. Pre-Training Reference — `acct_10k_top30` (`taker_1x`, `IN_SAMPLE_PRETRAIN` for `M5/M6*`, `measured`)")
    lines.append("")
    lines.append("| Variant | Caveat | Net PnL ($) | Mo Comp (%) | Ann LogG | Net SR | Max DD (%) | `P30` Base / `ρ=1.0` | Liq/Brk |")
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for vid in VARIANTS:
        rp = by_pre[("acct_10k_top30", "taker_1x", vid)]
        lines.append(
            f"| `{vid}` | `{rp['sample_caveat']}` | `${rp['net_pnl_usdt']:+.2f}` | `{rp['monthly_comp_return_pct']:+.2f}%` | "
            f"`{rp['ann_log_growth']:+.4f}` | `{rp['net_sharpe']:+.4f}` | `{rp['max_drawdown_pct']:.2f}%` | "
            f"`{rp['p_dd30_12m']:.4f}` / `{rp['p_dd30_12m_tail_rho1']:.4f}` | `{rp['liquidations']}/{rp['breaker_trips']}` |"
        )
    lines.append("")

    # 5. Individual 3-seed dispersion
    lines.append("## 5. Individual 3-Seed Dispersion — `acct_10k_top30` Selection `taker_1x` (`measured`)")
    lines.append("")
    lines.append("| Model | Mode | Ensemble SR / LogG | Seed `min..max` SR (`std`) | Seed `min..max` LogG (`std`) |")
    lines.append("| --- | :---: | :---: | :---: | :---: |")
    for key, sd in seed_disp.items():
        ens_r = by_sel[("acct_10k_top30", "taker_1x", sd["ensemble_variant_id"])]
        lines.append(
            f"| `{sd['model']}` | `{sd['mode']}` | `{ens_r['net_sharpe']:+.4f}` / `{ens_r['ann_log_growth']:+.4f}` | "
            f"`{sd['sr_min']:+.4f}..{sd['sr_max']:+.4f}` (`{sd['sr_std']:.4f}`) | "
            f"`{sd['logg_min']:+.4f}..{sd['logg_max']:+.4f}` (`{sd['logg_std']:.4f}`) |"
        )
    lines.append("")

    # 6. Paired bootstrap diffs (acct_10k_top30)
    lines.append("## 6. Paired `168h` Circular Block-Bootstrap Diffs — `acct_10k_top30` (`taker_1x`, `B=1,000`, `measured`)")
    lines.append("")
    lines.append("| Comparison | `ΔLogG` (`95% CI`) | `P(ΔLogG>0)` | `ΔNSR` (`95% CI`) | `P(ΔNSR>0)` |")
    lines.append("| --- | :---: | ---: | :---: | ---: |")
    pd10 = payload["paired_diffs"]["acct_10k_top30"]
    for group_name, grp in pd10.items():
        for comp_name, dv in grp.items():
            lines.append(
                f"| `{group_name}: {comp_name}` | `{dv['delta_logg']:+.4f}` (`{dv['delta_logg_ci_low']:+.3f},{dv['delta_logg_ci_high']:+.3f}`) | "
                f"`{dv['p_delta_logg_gt0']:.3f}` | `{dv['delta_nsr']:+.4f}` (`{dv['delta_nsr_ci_low']:+.3f},{dv['delta_nsr_ci_high']:+.3f}`) | "
                f"`{dv['p_delta_nsr_gt0']:.3f}` |"
            )
    lines.append("")

    # 7. Preliminary Promotion Gates
    lines.append("## 7. Preliminary Promotion Gates (Pre-Stress; `ex-SOL`/`ex-2023-03` Audited in Step 3, `measured`)")
    lines.append("")
    lines.append("| Variant | Role | `P7-1X_pre_stress` | `P7-2X` | `P7-5X` | `BAR-A` |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: |")
    for vid in VARIANTS:
        gv = gates["by_variant"][vid]
        lines.append(
            f"| `{vid}` | `{VARIANT_META[vid]['role']}` | `{gv.get('P7-1X_pre_stress', 'n/a')}` | "
            f"`{gv.get('P7-2X', 'n/a')}` | `{gv.get('P7-5X', 'n/a')}` | `{gv.get('BAR-A', 'n/a')}` |"
        )
    lines.append("")
    lines.append(f"**Summary Note:** `src/trade/config.py` `DEFAULT_PHASE7_SIGNALS` points to `research/phase7/signals_phase7.npz`; Phase 7 checkpoints/signals are stored under `research/phase7/checkpoints/` per spec.")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Phase 7 daily MTF models & evaluation.")
    ap.add_argument("--skip-trials-append", action="store_true", help="Do not append rows to research/trials.parquet.")
    ap.add_argument("--epochs-m6a", type=int, default=15)
    ap.add_argument("--epochs-m6b", type=int, default=12)
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 7: Daily 00:00Z MTF Factors (M5_lin8) & Causal Transformer (M6a-M6c) ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/9] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    # Entering trials check
    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, (
            f"Expected {EXPECTED_TRIALS_BEFORE} entering trials rows, found {rows_before}"
        )
    print(f"      Entering trials.parquet rows: {rows_before} (K_nominal={K_NOMINAL_ENTERING})", flush=True)

    # Load unsealed panel & hard-seal / zero-OI guards
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase7_models")
    assert_zero_oi_panel(panel)
    max_ts_ms = int(panel.ts_ms.max())
    max_ts_utc = datetime.fromtimestamp(max_ts_ms / 1000.0, tz=timezone.utc).isoformat()
    print(f"[2/9] Loaded unsealed panel: shape={panel.close.shape}, max_ts={max_ts_utc} (< {SEALED_CUTOFF_MS}), 0 OI fields", flush=True)

    # Build 12 strictly-causal daily 00:00Z features + RT-P6-02 OFI check
    feats = build_daily_features_12(panel, assert_ofi_centered=True)
    day_idxs = feats["day_idxs"]
    day_ts_ms = feats["day_ts_ms"]
    x_raw_daily = feats["x_raw_daily"]
    x_core_daily = feats["x_core_daily"]
    x_std_daily = feats["x_std_daily"]
    missing_count_daily = feats["missing_count_daily"]
    ofi_diag = feats["ofi_diagnostics"]
    print(
        f"[3/9] Built 12 daily features: D={len(day_idxs)}, N={len(panel.symbols)} | "
        f"s_ofi_z Pre-train mean={ofi_diag['pretrain_mean']:+.4f} (PASS in [-0.15,+0.15]), "
        f"%neg={ofi_diag['pretrain_pct_neg']:.1f}%, BTC%>0={ofi_diag['pretrain_btc_pct_pos']:.1f}%, "
        f"%|s|>0.9={ofi_diag['pretrain_pct_abs_gt_09']:.1f}%",
        flush=True,
    )

    # Mandatory T0 causality & param-count unit tests
    feat_t0 = test_feature_future_perturbation(panel, feats)
    m6a_t0 = test_transformer_causality("multi_horizon", EXPECTED_M6A_PARAMS)
    m6bc_t0 = test_transformer_causality("scalar", EXPECTED_M6BC_PARAMS)
    print(
        f"      T0 Unit Tests PASS: features max|d|={feat_t0['max_abs_delta_raw']}, "
        f"M6a({m6a_t0['trainable_params']}) max|d|={m6a_t0['max_abs_delta_past_tokens']}, "
        f"M6b/c({m6bc_t0['trainable_params']}) max|d|={m6bc_t0['max_abs_delta_past_tokens']}",
        flush=True,
    )

    # Simulator parity checks against verified entering anchors
    engine = BacktestEngine(panel=panel)
    acct_10k = AccountConfig(account_size_usdt=10_000.0, universe="top30_pit")
    tail_ctx_sel = build_tail_shock_market(panel, "selection")
    tail_ctx_pre = build_tail_shock_market(panel, "pretrain")
    parity_specs = [
        ("p1_e6", get_strategy_preset("p1_e6"), ANCHOR_P1_SEL_10K_PNL, 0.10),
        ("l1_e6_lev2x_s24", StrategyConfig(name="l1_e6_lev2x_s24", signal_family="e6", sigma_target=0.24, g_max=2.0), ANCHOR_L1_SEL_10K_PNL, 0.50),
        ("l3_e6_lev5x_s60", get_strategy_preset("l3_e6_5x"), ANCHOR_L3_SEL_10K_PNL, 0.50),
        ("n4_btcspill_lev5x_s60", get_strategy_preset("n4_btcspill_5x"), ANCHOR_N4_5X_SEL_10K_PNL, 0.50),
    ]
    parity_report: dict[str, Any] = {}
    for pk, pcfg, anchor_pnl, tol in parity_specs:
        pres = engine.run(BacktestConfig(strategy=pcfg, account=acct_10k, slice_name="selection", skip_mc=True))
        pnl = float(pres.metrics["net_pnl_usdt"])
        diff = abs(pnl - anchor_pnl)
        assert diff < tol, f"Simulator parity FAILED for {pk}: replay={pnl:.2f}, anchor={anchor_pnl:.2f}, |d|={diff:.4f} >= {tol}"
        parity_report[pk] = {"replay_pnl": pnl, "anchor_pnl": anchor_pnl, "abs_diff": diff, "tol": tol, "pass": True}
    print(f"[4/9] Simulator parity PASS: " + ", ".join(f"{k}=${v['replay_pnl']:+.2f}(d=${v['abs_diff']:.3f})" for k, v in parity_report.items()), flush=True)

    # Slice day index ranges & masks
    active_nf = (
        panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
        & np.isfinite(panel.close) & (panel.close > 0.0)
    )
    top30_daily = panel.in_top30[day_idxs] & active_nf[day_idxs]
    sigma_ann_daily = panel.sigma_ann[day_idxs]
    is_mon_daily = np.asarray(pd.to_datetime(day_ts_ms, unit="ms", utc=True).dayofweek == 0, dtype=bool)

    pretrain_day_indices = np.flatnonzero((day_idxs >= panel.pretrain_start_idx) & (day_idxs <= panel.pretrain_end_idx))
    sel_day_indices = np.flatnonzero((day_idxs >= panel.sel_start_idx) & (day_idxs <= panel.sel_end_idx))
    pre_start_d = int(pretrain_day_indices[0])
    sel_start_d = int(sel_day_indices[0])
    sel_end_d = int(sel_day_indices[-1])

    # Daily labels & Purge Gap 1 maturity check
    labels = compute_daily_labels_and_costs(panel, day_idxs)
    max_pre_label_ms = int(np.max(labels["label_end_ms"][pretrain_day_indices]))
    assert max_pre_label_ms < GAP1_START_MS, (
        f"Purge Gap 1 violation in M5/M6b labels: {max_pre_label_ms} >= {GAP1_START_MS}"
    )
    # Save scaler checkpoint
    (CKPT_DIR / "scaler_daily12.json").write_text(json.dumps(feats["scaler"], indent=2), encoding="utf-8")

    # Train M5_lin8 (8 params, zero intercept)
    print("[5/9] Training M5_lin8 (8 params, zero intercept, VolNorm L_log)...", flush=True)
    set_all_seeds(SEED_P7_M5)
    m5_out = train_m5_linear(
        x_core_daily=x_core_daily,
        sigma_ann_daily=sigma_ann_daily,
        top30_daily=top30_daily,
        labels=labels,
        pretrain_day_indices=pretrain_day_indices,
        epochs=30,
        lr=2e-2,
        shrinkage=0.02,
        seed=SEED_P7_M5,
    )
    assert len(m5_out["weights_vec"]) == 8
    m5_ckpt = {
        "weights": m5_out["weights"],
        "weights_vec": m5_out["weights_vec"],
        "loss_history": m5_out["loss_history"],
        "n_train_days": m5_out["n_train_days"],
        "n_valid_coin_days": m5_out["n_valid_coin_days"],
        "seed": SEED_P7_M5,
        "max_label_end_ms": max_pre_label_ms,
    }
    (CKPT_DIR / "m5_lin8.json").write_text(json.dumps(m5_ckpt, indent=2), encoding="utf-8")
    sig_m5 = m5_out["daily_signals"]
    print(
        f"      M5_lin8 done (n_days={m5_out['n_train_days']}, valid={m5_out['n_valid_coin_days']}, "
        f"loss {m5_out['loss_history'][0]:+.5f}->{m5_out['loss_history'][-1]:+.5f}) weights="
        + " ".join(f"{k}:{v:+.3f}" for k, v in m5_out["weights"].items()),
        flush=True,
    )

    # Multi-horizon targets for M6a (per-horizon Purge Gap 1 guard)
    mh_targets, mh_masks = compute_multihorizon_targets(panel, day_idxs, purge_end_ms=PRETRAIN_END_MS)

    # Train 3-seed M6a -> M6b -> M6c chains
    print(f"[6/9] Training 3-seed M6a -> M6b -> M6c chains ({list(SEEDS_P7_TORCH)})...", flush=True)
    d_len, n_sym = x_core_daily.shape[0], x_core_daily.shape[1]
    sig_m6a_seeds = np.full((len(SEEDS_P7_TORCH), d_len, n_sym), np.nan, dtype=np.float64)
    sig_m6b_seeds = np.full((len(SEEDS_P7_TORCH), d_len, n_sym), np.nan, dtype=np.float64)
    sig_m6c_seeds = np.full((len(SEEDS_P7_TORCH), d_len, n_sym), np.nan, dtype=np.float64)

    m6a_loss_by_seed: dict[str, list[float]] = {}
    m6b_loss_by_seed: dict[str, list[float]] = {}
    m6b_step0_errs: dict[str, float] = {}
    m6c_stats_by_seed: dict[str, dict[str, Any]] = {}

    for si, seed in enumerate(SEEDS_P7_TORCH):
        ts_seed = time.time()
        set_all_seeds(seed)
        m6a_mod, l_a, s_a = train_m6a_pretrain(
            x_std_daily=x_std_daily,
            missing_count_daily=missing_count_daily,
            top30_daily=top30_daily,
            targets=mh_targets,
            target_masks=mh_masks,
            pretrain_day_indices=pretrain_day_indices,
            seed=seed,
            epochs=args.epochs_m6a,
            batch_size=256,
            lr=1e-3,
            weight_decay=2e-2,
        )
        torch.save(m6a_mod.state_dict(), CKPT_DIR / f"m6a_seed{seed}.pt")
        sig_m6a_seeds[si] = s_a
        m6a_loss_by_seed[str(seed)] = l_a

        set_all_seeds(seed)
        m6b_mod, l_b, s_b, step0_err = train_m6b_posttrain(
            m6a_model=m6a_mod,
            x_std_daily=x_std_daily,
            s_m5_daily=sig_m5,
            sigma_ann_daily=sigma_ann_daily,
            top30_daily=top30_daily,
            missing_count_daily=missing_count_daily,
            labels=labels,
            pretrain_day_indices=pretrain_day_indices,
            seed=seed,
            epochs=args.epochs_m6b,
            chunk_len=32,
            lr=5e-4,
            weight_decay=2e-2,
        )
        assert step0_err == 0.0
        torch.save(m6b_mod.state_dict(), CKPT_DIR / f"m6b_seed{seed}.pt")
        sig_m6b_seeds[si] = s_b
        m6b_loss_by_seed[str(seed)] = l_b
        m6b_step0_errs[str(seed)] = step0_err

        set_all_seeds(seed)
        m6c_mod, s_c, st_c = run_m6c_continual(
            m6b_model=m6b_mod,
            x_std_daily=x_std_daily,
            s_m5_daily=sig_m5,
            sigma_ann_daily=sigma_ann_daily,
            top30_daily=top30_daily,
            missing_count_daily=missing_count_daily,
            labels=labels,
            day_ts_ms=day_ts_ms,
            is_mon_daily=is_mon_daily,
            sel_start_d=sel_start_d,
            sel_end_d=sel_end_d,
            pretrain_start_d=pre_start_d,
            seed=seed,
            steps_per_week=4,
            chunk_len=16,
            sbs_val_days=28,
            alpha_w=0.25,
            lr=1e-4,
            weight_decay=2e-2,
            l2_anchor=2e-3,
        )
        assert st_c["max_target_minus_cutoff_ms"] <= 0
        torch.save(m6c_mod.state_dict(), CKPT_DIR / f"m6c_seed{seed}_final.pt")
        sig_m6c_seeds[si] = s_c
        m6c_stats_by_seed[str(seed)] = st_c
        print(
            f"      Seed {seed} done ({time.time()-ts_seed:.1f}s): "
            f"M6a {l_a[0]:.4f}->{l_a[-1]:.4f} | M6b {l_b[0]:+.5f}->{l_b[-1]:+.5f} (step0={step0_err}) | "
            f"M6c SBS swaps={st_c['n_swaps']}/{st_c['n_weeks']} ({st_c['sbs_swap_rate']*100:.1f}%) "
            f"max_gap_ms={st_c['max_target_minus_cutoff_ms']}",
            flush=True,
        )

    def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(arr)
        cnt = np.sum(fin, axis=0)
        tot = np.sum(np.where(fin, arr, 0.0), axis=0)
        out = np.full(arr.shape[1:], np.nan, dtype=np.float64)
        np.divide(tot, cnt, out=out, where=cnt > 0)
        return out

    sig_e6 = x_raw_daily[:, :, 0].copy()
    sig_btc = x_raw_daily[:, :, 1].copy()
    sig_s1 = np.where(np.isfinite(sig_e6) & np.isfinite(sig_btc), 0.65 * sig_e6 + 0.35 * sig_btc, np.nan)
    sig_m6a = _safe_nanmean_axis0(sig_m6a_seeds)
    sig_m6b = _safe_nanmean_axis0(sig_m6b_seeds)
    sig_m6c = _safe_nanmean_axis0(sig_m6c_seeds)

    # Save signals_phase7.npz checkpoint
    npz_path = CKPT_DIR / "signals_phase7.npz"
    np.savez_compressed(
        npz_path,
        day_idxs=day_idxs,
        day_ts_ms=day_ts_ms,
        symbols=np.asarray(panel.symbols),
        sig_E6=sig_e6,
        sig_S1=sig_s1,
        sig_M5=sig_m5,
        sig_M6a=sig_m6a,
        sig_M6b=sig_m6b,
        sig_M6c=sig_m6c,
        sig_M6a_seeds=sig_m6a_seeds,
        sig_M6b_seeds=sig_m6b_seeds,
        sig_M6c_seeds=sig_m6c_seeds,
    )
    print(f"      Saved checkpoints & signals to {npz_path}", flush=True)

    # Signal correlations vs E6 on Selection top30_pit
    sig_map = {"S1": sig_s1, "M5": sig_m5, "M6a": sig_m6a, "M6b": sig_m6b, "M6c": sig_m6c}
    sel_t30_mask = np.zeros((d_len, n_sym), dtype=bool)
    sel_t30_mask[sel_day_indices] = top30_daily[sel_day_indices]
    sig_corr: dict[str, Any] = {}
    for mk, s_mat in sig_map.items():
        ok = sel_t30_mask & np.isfinite(sig_e6) & np.isfinite(s_mat)
        a = sig_e6[ok]
        b = s_mat[ok]
        corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")
        sig_corr[mk] = {
            "n_pairs": int(len(a)),
            "pearson_r_vs_e6": corr,
            "mean": float(np.mean(b)) if len(b) > 0 else float("nan"),
            "std": float(np.std(b, ddof=1)) if len(b) > 1 else float("nan"),
        }

    # Build reusable SignalModel instances
    signal_models: dict[str, SignalModel] = {
        "S1": S1E6BTCBlendSignal(),
        "M5": M5LinearSignal(weights_path=None, precomputed_daily=sig_m5, day_ts_ms=day_ts_ms),
        "M6a": DailyMTFSignal(name="m6a_dmtf", precomputed_daily=sig_m6a, day_ts_ms=day_ts_ms),
        "M6b": DailyMTFSignal(name="m6b_dmtf", precomputed_daily=sig_m6b, day_ts_ms=day_ts_ms),
        "M6c": DailyMTFSignal(name="m6c_dmtf", precomputed_daily=sig_m6c, day_ts_ms=day_ts_ms),
    }

    # Evaluate ALL 15 variants x 3 tracks x 2 cost regimes on Selection & Pre-training
    print("[7/9] Evaluating 15 variants x 3 tracks x 2 cost regimes on Selection & Pre-training...", flush=True)
    results_selection: list[dict[str, Any]] = []
    results_pretrain: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(account_size_usdt=trk["equity"], universe=trk["universe"])
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            cost = CostConfig(cost_mult=c_cfg["cost_mult"])
            for vid in VARIANTS:
                meta = VARIANT_META[vid]
                scfg = StrategyConfig(
                    name=vid,
                    signal_family=meta["signal_family"],
                    sigma_target=meta["sigma_target"],
                    g_max=meta["g_max"],
                )
                smod = signal_models[meta["model"]]

                # Pre-training
                bt_pre_cfg = BacktestConfig(strategy=scfg, account=acct, slice_name="pretrain", cost=cost, skip_mc=True)
                r_pre, _ = run_backtest_with_diagnostics(
                    engine, panel, bt_pre_cfg, smod,
                    variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_ctx_pre,
                )
                results_pretrain.append(r_pre)

                # Selection
                bt_sel_cfg = BacktestConfig(strategy=scfg, account=acct, slice_name="selection", cost=cost, skip_mc=True)
                r_sel, res_sel = run_backtest_with_diagnostics(
                    engine, panel, bt_sel_cfg, smod,
                    variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_ctx_sel,
                )
                results_selection.append(r_sel)
                sel_returns[(tid, cname, vid)] = res_sel.hourly_net_r.copy()

                if cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    print(
                        f"      Sel {tid:20s} {vid:24s}: PnL=${r_sel['net_pnl_usdt']:+9.2f} "
                        f"LogG={r_sel['ann_log_growth']:+.4f} NSR={r_sel['net_sharpe']:+.4f} "
                        f"DD={r_sel['max_drawdown_pct']:5.2f}% P30={r_sel['p_dd30_12m']:.4f}/{r_sel['p_dd30_12m_tail_rho1']:.4f} "
                        f"Liq={r_sel['liquidations']}",
                        flush=True,
                    )

    # Individual 3-seed dispersion on acct_10k_top30 taker_1x Selection
    seed_dispersion: dict[str, Any] = {}
    seed_arr_map = {"M6a": sig_m6a_seeds, "M6b": sig_m6b_seeds, "M6c": sig_m6c_seeds}
    for mk in ("M6a", "M6b", "M6c"):
        for md in MODES:
            ens_vid = f"{MODEL_PREFIX[mk]}_{md['suffix']}"
            per_seed: list[dict[str, Any]] = []
            for si, seed in enumerate(SEEDS_P7_TORCH):
                scfg = StrategyConfig(
                    name=f"{ens_vid}_s{seed}",
                    signal_family=MODEL_FAM[mk],
                    sigma_target=md["sigma_target"],
                    g_max=md["g_max"],
                )
                smod_s = DailyMTFSignal(name=f"{mk}_s{seed}", precomputed_daily=seed_arr_map[mk][si], day_ts_ms=day_ts_ms)
                bt_s = engine.run(BacktestConfig(strategy=scfg, account=acct_10k, slice_name="selection", skip_mc=True), signal_model=smod_s)
                per_seed.append({
                    "seed": int(seed),
                    "net_sharpe": float(bt_s.metrics["net_sharpe"]),
                    "ann_log_growth": float(bt_s.metrics["ann_log_growth"]),
                    "net_pnl_usdt": float(bt_s.metrics["net_pnl_usdt"]),
                    "max_drawdown_pct": float(bt_s.metrics["max_drawdown_pct"]),
                })
            srs = [p["net_sharpe"] for p in per_seed]
            lgs = [p["ann_log_growth"] for p in per_seed]
            seed_dispersion[f"{mk}_{md['mode']}"] = {
                "model": mk,
                "mode": md["mode"],
                "ensemble_variant_id": ens_vid,
                "sr_min": float(min(srs)),
                "sr_max": float(max(srs)),
                "sr_std": float(np.std(srs, ddof=1)),
                "logg_min": float(min(lgs)),
                "logg_max": float(max(lgs)),
                "logg_std": float(np.std(lgs, ddof=1)),
                "per_seed": per_seed,
            }

    # Reference anchor hourly return series for paired diffs (acct_10k_top30 & acct_100_alt5_nosurv, taker_1x)
    anchor_cfgs = {
        "P1_e6_base": get_strategy_preset("p1_e6"),
        "L1_e6_lev2x_s24": StrategyConfig(name="l1_e6_lev2x_s24", signal_family="e6", sigma_target=0.24, g_max=2.0),
        "L3_e6_lev5x_s60": get_strategy_preset("l3_e6_5x"),
        "N4_btcspill_lev5x_s60": get_strategy_preset("n4_btcspill_5x"),
    }
    anchor_sel_res: dict[str, dict[str, dict[str, Any]]] = {}
    anchor_sel_ret: dict[str, dict[str, np.ndarray]] = {}
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        univ = "top30_pit" if tid == "acct_10k_top30" else "alt5_pit_nosurv"
        eq0 = 10_000.0 if tid == "acct_10k_top30" else 100.0
        acct_t = AccountConfig(account_size_usdt=eq0, universe=univ)
        anchor_sel_res[tid] = {}
        anchor_sel_ret[tid] = {}
        for aid, acfg in anchor_cfgs.items():
            ar = engine.run(BacktestConfig(strategy=acfg, account=acct_t, slice_name="selection", skip_mc=True))
            anchor_sel_res[tid][aid] = ar.metrics
            anchor_sel_ret[tid][aid] = ar.hourly_net_r.copy()

    # 8. Exact pooled multiple-testing ledger math (drop phase2_round1!)
    print("[8/9] Computing pooled DSR(K=444/451) & paired 168h circular block-bootstrap diffs...", flush=True)
    prior_df = pd.read_parquet(TRIALS_PARQUET)
    sanitized_prior_phases = {
        "phase2_round1_sanitized",
        "phase2_round2",
        "phase2_round3",
        "phase3_stage1",
        "phase4_portfolio",
        "phase4b_leverage_rr",
        "phase6a_new_edges",
        "phase6b_transformer",
    }
    prior_sel_sr = (
        prior_df.loc[
            prior_df["phase"].isin(sanitized_prior_phases)
            & (prior_df["slice"] == "selection")
            & (prior_df["metric_name"] == "net_sharpe"),
            "metric_value",
        ]
        .astype(float)
        .to_numpy()
    )
    assert len(prior_sel_sr) == K_NOMINAL_ENTERING, (
        f"Expected {K_NOMINAL_ENTERING} sanitized prior Selection net_sharpe rows, got {len(prior_sel_sr)}"
    )
    prior_sr_hourly = (prior_sel_sr / math.sqrt(HOURS_PER_YEAR)).tolist()
    p7_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    assert len(p7_sr_hourly) == K_NOMINAL_NEW
    all_sr_hourly = prior_sr_hourly + p7_sr_hourly
    assert len(all_sr_hourly) == K_NOMINAL_EXITING
    var_sr_hourly = float(np.var(all_sr_hourly, ddof=1))

    for r in results_selection:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        d444 = _compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_hourly)
        d451 = _compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_hourly)
        psr1 = _psr_k1(rr)
        r["dsr_k444"] = float(d444["dsr"])
        r["dsr_k451"] = float(d451["dsr"])
        r["psr_k1"] = float(psr1)
        r["sr0_ann_k444"] = float(d444["sr_0_ann"])
        r["sr0_ann_k451"] = float(d451["sr_0_ann"])
        r["honesty_status"] = (
            "RUIN_LIQUIDATED"
            if r["ruin"]
            else ("LOW_DSR_UNVALIDATED" if r["dsr_k444"] < 0.50 else "PASS_DSR")
        )

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_selection}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_pretrain}

    def _paired(tid: str, rr_a: np.ndarray, lg_a: float, sr_a: float, dd_a: float, rr_b: np.ndarray, lg_b: float, sr_b: float, dd_b: float, tag: str) -> dict[str, Any]:
        pb = paired_block_boot_p4(
            rr_a, rr_b, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
            seed=SEED_P7_BOOT + (hash_id_to_int(f"{tid}|{tag}") % 10000),
        )
        return {
            "delta_logg": float(lg_a - lg_b),
            "delta_nsr": float(sr_a - sr_b),
            "delta_max_dd_pp": float(dd_a - dd_b),
            **pb,
        }

    paired_diffs: dict[str, Any] = {}
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        grp: dict[str, dict[str, Any]] = {
            "1x_minus_P1": {},
            "M6_minus_M5_1x": {},
            "M6_minus_S1_1x": {},
            "2x_minus_L1": {},
            "5x_minus_L3": {},
            "5x_minus_N4_5x": {},
            "M6c_minus_M6b": {},
        }
        p1m = anchor_sel_res[tid]["P1_e6_base"]
        l1m = anchor_sel_res[tid]["L1_e6_lev2x_s24"]
        l3m = anchor_sel_res[tid]["L3_e6_lev5x_s60"]
        n4m = anchor_sel_res[tid]["N4_btcspill_lev5x_s60"]

        rm5 = by_sel[(tid, "taker_1x", "M5_lin8_s12")]
        rs1 = by_sel[(tid, "taker_1x", "S1_e6btc_s12")]

        for mk in MODELS:
            v1 = f"{MODEL_PREFIX[mk]}_s12"
            r1 = by_sel[(tid, "taker_1x", v1)]
            grp["1x_minus_P1"][v1] = _paired(
                tid, sel_returns[(tid, "taker_1x", v1)], r1["ann_log_growth"], r1["net_sharpe"], r1["max_drawdown_pct"],
                anchor_sel_ret[tid]["P1_e6_base"], p1m["ann_log_growth"], p1m["net_sharpe"], p1m["max_drawdown_pct"], f"{v1}-P1",
            )
            if mk in ("M6a", "M6b", "M6c"):
                grp["M6_minus_M5_1x"][v1] = _paired(
                    tid, sel_returns[(tid, "taker_1x", v1)], r1["ann_log_growth"], r1["net_sharpe"], r1["max_drawdown_pct"],
                    sel_returns[(tid, "taker_1x", "M5_lin8_s12")], rm5["ann_log_growth"], rm5["net_sharpe"], rm5["max_drawdown_pct"], f"{v1}-M5",
                )
                grp["M6_minus_S1_1x"][v1] = _paired(
                    tid, sel_returns[(tid, "taker_1x", v1)], r1["ann_log_growth"], r1["net_sharpe"], r1["max_drawdown_pct"],
                    sel_returns[(tid, "taker_1x", "S1_e6btc_s12")], rs1["ann_log_growth"], rs1["net_sharpe"], rs1["max_drawdown_pct"], f"{v1}-S1",
                )

            v2 = f"{MODEL_PREFIX[mk]}_lev2x_s24"
            r2 = by_sel[(tid, "taker_1x", v2)]
            grp["2x_minus_L1"][v2] = _paired(
                tid, sel_returns[(tid, "taker_1x", v2)], r2["ann_log_growth"], r2["net_sharpe"], r2["max_drawdown_pct"],
                anchor_sel_ret[tid]["L1_e6_lev2x_s24"], l1m["ann_log_growth"], l1m["net_sharpe"], l1m["max_drawdown_pct"], f"{v2}-L1",
            )

            v5 = f"{MODEL_PREFIX[mk]}_lev5x_s60"
            r5 = by_sel[(tid, "taker_1x", v5)]
            grp["5x_minus_L3"][v5] = _paired(
                tid, sel_returns[(tid, "taker_1x", v5)], r5["ann_log_growth"], r5["net_sharpe"], r5["max_drawdown_pct"],
                anchor_sel_ret[tid]["L3_e6_lev5x_s60"], l3m["ann_log_growth"], l3m["net_sharpe"], l3m["max_drawdown_pct"], f"{v5}-L3",
            )
            grp["5x_minus_N4_5x"][v5] = _paired(
                tid, sel_returns[(tid, "taker_1x", v5)], r5["ann_log_growth"], r5["net_sharpe"], r5["max_drawdown_pct"],
                anchor_sel_ret[tid]["N4_btcspill_lev5x_s60"], n4m["ann_log_growth"], n4m["net_sharpe"], n4m["max_drawdown_pct"], f"{v5}-N4_5x",
            )

        for md in MODES:
            vc = f"M6c_dmtf_cont_{md['suffix']}"
            vb = f"M6b_dmtf_pt_{md['suffix']}"
            rc = by_sel[(tid, "taker_1x", vc)]
            rb = by_sel[(tid, "taker_1x", vb)]
            grp["M6c_minus_M6b"][f"M6c-M6b_{md['mode']}"] = _paired(
                tid, sel_returns[(tid, "taker_1x", vc)], rc["ann_log_growth"], rc["net_sharpe"], rc["max_drawdown_pct"],
                sel_returns[(tid, "taker_1x", vb)], rb["ann_log_growth"], rb["net_sharpe"], rb["max_drawdown_pct"], f"{vc}-{vb}",
            )
        paired_diffs[tid] = grp

    # Preliminary promotion gates (primary check on acct_10k_top30; note ex-SOL/ex-2023-03 checked in Step 3!)
    gates_by_variant: dict[str, dict[str, Any]] = {}
    for vid in VARIANTS:
        meta = VARIANT_META[vid]
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        rp = by_pre[("acct_10k_top30", "taker_1x", vid)]
        gv: dict[str, Any] = {}
        bar_a_ok = (
            r1["monthly_comp_return_pct"] >= BAR_A_SEL_MONTHLY_PCT
            and r1["ann_log_growth"] >= BAR_A_SEL_LOGG
            and (not r1["ruin"])
            and r2["ann_log_growth"] > 0.0
            and rp["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT
            and rp["ann_log_growth"] >= BAR_A_PRE_LOGG
        )
        gv["BAR-A"] = "PASS" if bar_a_ok else "FAIL"
        if meta["mode"] == "1x":
            if meta["model"] == "S1":
                gv["P7-1X_pre_stress"] = "EXCLUDED_POST_HOC"
            else:
                ok_1x = (
                    r1["ann_log_growth"] > ANCHOR_P1_SEL_10K_LOGG
                    and r1["net_sharpe"] > ANCHOR_P1_SEL_10K_NSR
                    and r1["p_dd30_12m"] < 0.05
                    and r1["p_dd30_12m_tail_rho1"] < 0.05
                    and (not r1["ruin"])
                    and r2["ann_log_growth"] > 0.0
                    and rp["ann_log_growth"] >= ANCHOR_P1_PRE_10K_LOGG
                )
                gv["P7-1X_pre_stress"] = "PASS_PRE_STRESS" if ok_1x else "FAIL"
        elif meta["mode"] == "2x":
            ok_2x = (
                r1["ann_log_growth"] > ANCHOR_L1_SEL_10K_LOGG
                and r1["net_sharpe"] > ANCHOR_L1_SEL_10K_NSR
                and (not r1["ruin"])
                and r2["ann_log_growth"] > 0.0
            )
            gv["P7-2X"] = "PASS" if ok_2x else "FAIL"
        elif meta["mode"] == "5x":
            ok_5x = (
                r1["ann_log_growth"] > ANCHOR_L3_SEL_10K_LOGG
                and r1["net_sharpe"] > ANCHOR_L3_SEL_10K_NSR
                and (not r1["ruin"])
                and r2["ann_log_growth"] > 0.0
            )
            gv["P7-5X"] = "PASS" if ok_5x else "FAIL"
        gates_by_variant[vid] = gv

    # 9. Atomically append +810 rows to research/trials.parquet (P7-4240..P7-5049)
    print("[9/9] Appending +810 rows to research/trials.parquet & writing JSON/MD reports...", flush=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_rows: list[dict[str, Any]] = []
    trial_num = TRIAL_ID_START_NUM - 1
    for r in results_selection:
        mk = r["model"]
        md = r["mode"]
        sd_info = seed_dispersion.get(f"{mk}_{md}")
        smin_str = f"{sd_info['sr_min']:.4f}" if sd_info else "n/a"
        smax_str = f"{sd_info['sr_max']:.4f}" if sd_info else "n/a"
        swap_str = (
            ",".join(f"{s}:{m6c_stats_by_seed[str(s)]['sbs_swap_rate']:.3f}" for s in SEEDS_P7_TORCH)
            if mk == "M6c"
            else "n/a"
        )
        notes_str = (
            f"phase={PHASE_TAG};model={mk};role={r['role']};mode={md};cost_regime={r['cost_regime']};"
            f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit={K_AUDIT_EXITING};"
            f"dsr_k451={r['dsr_k451']:.4f};psr_k1={r['psr_k1']:.4f};"
            f"monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
            f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
            f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f};"
            f"seed_min_sr={smin_str};seed_max_sr={smax_str};sbs_swap_rate={swap_str}"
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
            "dsr_running": (r["dsr_k444"], float("nan"), float("nan")),
        }
        for mn in METRIC_ORDER:
            trial_num += 1
            mv, cil, cih = m_vals[mn]
            new_rows.append({
                "trial_id": f"P7-{trial_num:04d}",
                "phase": PHASE_TAG,
                "date_utc": date_str,
                "author": "ml_engineer",
                "variant_name": f"{r['variant_id']}|{r['cost_regime']}",
                "universe": r["universe"],
                "account_size_usdt": int(round(r["account_size_usdt"])),
                "slice": "selection",
                "metric_name": mn,
                "metric_value": float(mv),
                "ci_low": float(cil),
                "ci_high": float(cih),
                "status": r["honesty_status"],
                "notes": notes_str,
                "code_ref": "research/phase7/run_phase7_models.py",
            })

    assert len(new_rows) == EXPECTED_ROWS_APPEND
    assert new_rows[0]["trial_id"] == "P7-4240" and new_rows[-1]["trial_id"] == "P7-5049"
    first_id, last_id = new_rows[0]["trial_id"], new_rows[-1]["trial_id"]
    if not args.skip_trials_append:
        appended = append_trials_rows(new_rows, TRIALS_PARQUET, TRIALS_COLUMNS)
        rows_after = count_trials_rows(TRIALS_PARQUET)
        assert appended == EXPECTED_ROWS_APPEND
        assert rows_after == EXPECTED_TRIALS_AFTER, f"Expected {EXPECTED_TRIALS_AFTER} rows after append, got {rows_after}"
        # Reload schema verification
        chk_df = read_trials(TRIALS_PARQUET)
        assert list(chk_df.columns) == list(TRIALS_COLUMNS)
        assert len(chk_df) == EXPECTED_TRIALS_AFTER
        print(f"      Appended +{appended} rows ({first_id}..{last_id}) -> {rows_after} total rows in trials.parquet", flush=True)
    else:
        rows_after = rows_before
        print(f"      --skip-trials-append set (would append +{len(new_rows)} rows, {first_id}..{last_id})", flush=True)

    payload: dict[str, Any] = {
        "phase": PHASE_TAG,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(time.time() - t0),
        "prereg_sha256": prereg_sha,
        "meta": {
            "max_open_time_ms": max_ts_ms,
            "max_open_time_utc": max_ts_utc,
            "sealed_cutoff_ms": SEALED_CUTOFF_MS,
            "zero_oi_verified": True,
            "torch_version": torch.__version__,
            "torch_threads": 6,
            "torch_deterministic": True,
            "seeds": {
                "SEEDS_P7_TORCH": list(SEEDS_P7_TORCH),
                "SEED_P7_M5": SEED_P7_M5,
                "SEED_P7_BOOT": SEED_P7_BOOT,
                "SEED_P7_MC_DD": SEED_P7_MC_DD,
            },
            "checkpoints_dir": str(CKPT_DIR),
            "signals_npz": str(npz_path),
        },
        "unit_tests": {
            "ofi_centered_pass": True,
            "ofi_diagnostics": ofi_diag,
            "feature_future_perturbation": feat_t0,
            "transformer_m6a_causality": m6a_t0,
            "transformer_m6bc_causality": m6bc_t0,
            "simulator_parity": parity_report,
        },
        "m5_training": m5_ckpt,
        "m6_training": {
            "m6a_loss_by_seed": m6a_loss_by_seed,
            "m6b_loss_by_seed": m6b_loss_by_seed,
            "m6b_step0_max_abs_err_by_seed": m6b_step0_errs,
            "m6c_stats_by_seed": m6c_stats_by_seed,
        },
        "signal_corr_vs_e6_sel_top30": sig_corr,
        "results_selection": results_selection,
        "results_pretrain": results_pretrain,
        "seed_dispersion_10k_sel_1x": seed_dispersion,
        "paired_diffs": paired_diffs,
        "multiple_testing": {
            "rows_before": rows_before,
            "rows_appended": 0 if args.skip_trials_append else EXPECTED_ROWS_APPEND,
            "rows_after": rows_after,
            "first_id": first_id,
            "last_id": last_id,
            "k_nominal_entering": K_NOMINAL_ENTERING,
            "k_nominal_new": K_NOMINAL_NEW,
            "k_nominal_exiting": K_NOMINAL_EXITING,
            "k_audit_exiting": K_AUDIT_EXITING,
            "var_sr_hourly": var_sr_hourly,
            "dsr_stored_in_dsr_running": "dsr_k444",
        },
        "preliminary_gates": {
            "note": "ex-SOLUSDT and ex-2023-03 concentration checks are executed in Step 3 stress suite.",
            "by_variant": gates_by_variant,
        },
    }

    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown_report(payload, REPORT_MD_PATH)
    print(f"      Wrote {RESULTS_JSON_PATH} and {REPORT_MD_PATH}", flush=True)
    print(f"=== Phase 7 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
