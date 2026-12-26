"""Phase 9 — ~1.01M-param GPU LargeCrossAssetTradingTransformer with SFT, PPO & GRPO
Post-Training (AMD Radeon RX 7800 XT, ROCm 7.2.1).

Strictly implements locked ``research/phase9/phase9_preregistration.md``
(SHA-256 verified at runtime).

Hard rules:
- Zero reads of Purge Gap 2 / Final (>= 2023-12-18 00:00:00Z).
- Zero Open Interest (OI), zero live orders, zero exchange keys.
- Early stopping & RL checkpoint selection use internal Pre-train Val ONLY (zero Selection peek).
- Exact +648 rows appended to research/trials.parquet (5,535 -> 6,183; K_nominal=570, K_audit_grid=580).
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
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.device import get_device_info, peak_memory_mb, reset_peak_memory, resolve_device, sync_device
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.engine.nautilus_bridge import run_nautilus_comparison
from trade.signals.base import SignalModel
from trade.signals.cross_asset_mtf import (
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    compute_multihorizon_targets_4h,
    count_parameters,
)
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.factors import FEATURE_CLIP, STD_FLOOR, build_daily_features_12
from trade.signals.large_rl_transformer import (
    EXPECTED_M10_RL_PARAMS,
    EXPECTED_M10_SFT_MH_PARAMS,
    LargeCrossAssetTradingTransformer,
    rollout_deterministic_signals,
    train_m10a_sft,
    train_m10b_ppo,
    train_m10c_grpo,
)
from trade.signals.meta_linear import compute_daily_labels_and_costs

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
# Phase 9 Locked Constants
# ---------------------------------------------------------------------------

PHASE9_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE9_DIR / "phase9_preregistration.md"
PREREG_SHA_PATH = PHASE9_DIR / "phase9_preregistration.sha256"
CKPT_DIR = PHASE9_DIR / "checkpoints"
RESULTS_JSON_PATH = PHASE9_DIR / "phase9_results.json"
REPORT_MD_PATH = PHASE9_DIR / "phase9_report.md"

P8_CKPT_DIR = ROOT / "research" / "phase8" / "checkpoints"

PHASE_TAG = "phase9_rl_posttrain"
SEEDS_P9_TORCH: tuple[int, ...] = (20260901, 20260902, 20260903)
SEED_P9_BOOT: int = 20260911
SEED_P9_MC_DD: int = 20260912
N_BOOT_P9: int = 10_000

INTERNAL_TRAIN_END_MS: int = int(pd.Timestamp("2022-04-30T00:00:00Z").value // 1_000_000)
INTERNAL_PURGE_END_MS: int = 1651532400000  # 2022-05-02T23:00:00Z
INTERNAL_VAL_START_MS: int = int(pd.Timestamp("2022-05-03T00:00:00Z").value // 1_000_000)
PG1_PURGE_END_MS: int = 1665442800000  # 2022-10-10T23:00:00Z

EXPECTED_TRIALS_BEFORE: int = 5535
EXPECTED_ROWS_APPEND: int = 648
EXPECTED_TRIALS_AFTER: int = 6183
TRIAL_ID_START_NUM: int = 5536
K_NOMINAL_ENTERING: int = 498
K_NOMINAL_NEW: int = 72
K_NOMINAL_EXITING: int = 570
K_AUDIT_BASE: int = 577
K_AUDIT_EXITING: int = 580

ANCHOR_P1_SEL_10K_PNL: float = 1971.55
ANCHOR_N4_SEL_10K_PNL: float = 2691.26
ANCHOR_M9B_SEL_10K_PNL: float = 2608.07
TEN_PCT_MO_LOGG: float = 12.0 * math.log(1.10)  # 1.143722/yr

MODELS: tuple[str, ...] = ("M10a", "M10b", "M10c")
MODES: tuple[dict[str, Any], ...] = (
    {"mode": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0},
    {"mode": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0},
    {"mode": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0},
    {"mode": "8x", "suffix": "lev8x_s96", "sigma_target": 0.96, "g_max": 8.0},
)
MODEL_PREFIX: dict[str, str] = {"M10a": "M10a_1m_sft", "M10b": "M10b_1m_ppo", "M10c": "M10c_1m_grpo"}
MODEL_FAM: dict[str, str] = {"M10a": "m10a_1m_sft", "M10b": "m10b_1m_ppo", "M10c": "m10c_1m_grpo"}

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
        raise RuntimeError(f"Phase 9 prereg SHA-256 mismatch: actual={actual} expected={expected}")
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
        raise AssertionError(f"OI fields forbidden in Phase 9 panel: {bad}")


def benchmark_large_step(device: torch.device, *, batch_size: int = 16, n_coins: int = 30, n_warmup: int = 1, n_iters: int = 4) -> dict[str, Any]:
    torch.manual_seed(20260900)
    m = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic").to(device)
    x = torch.randn(batch_size, n_coins, XASSET_SEQ_LEN, XASSET_IN_DIM, device=device)
    mask = torch.ones(batch_size, n_coins, dtype=torch.bool, device=device)
    st = torch.randn(batch_size, n_coins, 3, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    reset_peak_memory(device)

    for _ in range(n_warmup):
        opt.zero_grad()
        mu, rm, val = m(x, mask, state_feats=st)
        ((mu**2).mean() + (rm**2).mean() + (val**2).mean()).backward()
        opt.step()
    sync_device(device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad()
        mu, rm, val = m(x, mask, state_feats=st)
        ((mu**2).mean() + (rm**2).mean() + (val**2).mean()).backward()
        opt.step()
    sync_device(device)
    ms = (time.perf_counter() - t0) * 1000.0 / max(n_iters, 1)
    return {
        "device": str(device),
        "ms_per_step": round(ms, 3),
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "n_params": count_parameters(m),
    }


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=0)
    tot = np.sum(np.where(fin, arr, 0.0), axis=0)
    out = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    np.divide(tot, cnt, out=out, where=cnt > 0)
    return out


def _ex_ablation_logg(hourly_net_r: np.ndarray, ts_slice_ms: np.ndarray, month_str: str) -> float:
    months = pd.to_datetime(ts_slice_ms, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    keep = months != month_str
    r = np.clip(hourly_net_r[keep], -0.999, 10.0)
    return float(np.sum(np.log1p(r)) / max(len(r) / HOURS_PER_YEAR, 1e-12))


def _flash_crash_30pct(max_gross_hourly: float, g_max: float, universe: str, mmr_alt: float = 0.010, liq_fee: float = 0.005) -> dict[str, Any]:
    peak_g = float(max_gross_hourly)
    shock_pnl_frac = -0.30 * peak_g
    raw_eq = 1.0 + shock_pnl_frac
    mm_after = 0.70 * peak_g * mmr_alt
    liq = raw_eq <= mm_after
    return {
        "peak_gross_ratio": round(peak_g, 4),
        "g_max": float(g_max),
        "universe": universe,
        "shock_loss_pct": round(shock_pnl_frac * 100.0, 2),
        "eq_after_frac": round(0.0 if liq else max(raw_eq, 0.0), 4),
        "liquidated_ruin": bool(liq),
        "breaker_25pct_bypassed": bool(raw_eq < 0.75),
        "liq_clearance_fee_est_frac": round(0.70 * peak_g * liq_fee, 4),
    }


def _run_ex_sol(panel: MarketPanel, scfg: StrategyConfig, smod: SignalModel, acct: AccountConfig) -> float:
    if "SOLUSDT" not in panel.sym_to_idx:
        return float("nan")
    si = panel.sym_to_idx["SOLUSDT"]
    ot, oa = panel.in_top30[:, si].copy(), panel.in_alt5[:, si].copy()
    try:
        panel.in_top30[:, si] = False
        panel.in_alt5[:, si] = False
        r = BacktestEngine(panel=panel).run(BacktestConfig(scfg, acct, "selection", skip_mc=True), signal_model=smod)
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
) -> tuple[dict[str, Any], BacktestResult]:
    s_idx = panel.pretrain_start_idx if bt_cfg.slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if bt_cfg.slice_name == "pretrain" else panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
        res = engine.run(bt_cfg, signal_model=smod)
    m = res.metrics
    rr = res.hourly_net_r
    non_price = rr - res.hourly_gross_r
    boot_res = _circular_block_boot_sharpe(
        rr, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P9,
        seed=SEED_P9_BOOT + (hash_id_to_int(f"{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
    )
    ruin = bool(m["ruin"])
    if ruin:
        p30_base, p30_rho1 = 1.0, 1.0
    else:
        mc_b = mc_dd_diagnostics(
            rr, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H,
            breaker_frac=DAILY_BREAKER_FRAC,
            seed=SEED_P9_MC_DD + (hash_id_to_int(f"base|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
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
            seed=SEED_P9_MC_DD + (hash_id_to_int(f"rho1|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000),
        )
        p30_rho1 = float(mc_t["p_dd30_12m"])

    ts_sl = panel.ts_ms[s_idx : e_idx + 1]
    ex_23_03 = _ex_ablation_logg(rr, ts_sl, "2023-03") if bt_cfg.slice_name == "selection" else float("nan")
    meta = VARIANT_META[variant_id]
    return {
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
        "net_sharpe_ci_low": float(boot_res["boot_ci_low"]),
        "net_sharpe_ci_high": float(boot_res["boot_ci_high"]),
        "gross_sharpe": float(m["gross_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": p30_base,
        "p_dd30_12m_tail_rho1": p30_rho1,
        "liquidations": int(m["liquidations"]),
        "ruin": ruin,
        "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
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
        "flash_crash_30pct": _flash_crash_30pct(m["max_gross_hourly"], meta["g_max"], bt_cfg.account.universe),
    }, res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 9 ~1.01M-param RL post-training (SFT/PPO/GRPO) on GPU.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-trials-append", action="store_true")
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 9: ~1.01M-param LargeCrossAssetTradingTransformer (SFT -> PPO & GRPO) ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/9] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    dev = resolve_device(args.device)
    dev_info = get_device_info(dev)
    print(f"[2/9] Compute device: {dev_info}", flush=True)

    bench_cpu = benchmark_large_step(torch.device("cpu"), batch_size=4, n_coins=16, n_warmup=1, n_iters=1)
    bench_gpu = benchmark_large_step(dev, batch_size=16, n_coins=30, n_warmup=1, n_iters=4) if dev.type != "cpu" else bench_cpu
    # Normalize per-(day*coin) sample throughput for honest apples-to-apples speedup
    cpu_ms_per_item = bench_cpu["ms_per_step"] / (4 * 16)
    gpu_ms_per_item = bench_gpu["ms_per_step"] / (16 * 30 if dev.type != "cpu" else 4 * 16)
    speedup = cpu_ms_per_item / max(gpu_ms_per_item, 1e-6)
    print(
        f"      1.01M Bench: CPU={bench_cpu['ms_per_step']:.1f}ms (B=4,N=16) | GPU={bench_gpu['ms_per_step']:.1f}ms (B=16,N=30) "
        f"| Per-sample speedup={speedup:.1f}x | PeakVRAM={bench_gpu['peak_vram_mb']:.1f}MB",
        flush=True,
    )

    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE}, got {rows_before}"

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase9_rl_gpu")
    assert_zero_oi_panel(panel)

    # Reuse locked Phase 8 scaler & M8_lin8_cal baseline (exact reproducibility)
    scaler_p8 = json.loads((P8_CKPT_DIR / "scaler_daily12_p8.json").read_text(encoding="utf-8"))
    m8_ckpt = json.loads((P8_CKPT_DIR / "m8_lin8_cal.json").read_text(encoding="utf-8"))
    p8_npz = np.load(P8_CKPT_DIR / "signals_phase8.npz")
    sig_m8 = np.asarray(p8_npz["sig_M8"], dtype=np.float64)

    feats = build_daily_features_12(panel, assert_ofi_centered=True)
    day_idxs = feats["day_idxs"]
    day_ts_ms = feats["day_ts_ms"]
    x_raw = feats["x_raw_daily"]
    missing_count = feats["missing_count_daily"]
    means = np.asarray(scaler_p8["mean"], dtype=np.float64)
    stds = np.maximum(np.asarray(scaler_p8["std"], dtype=np.float64), STD_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_std = np.clip((x_raw - means[None, None, :]) / stds[None, None, :], -FEATURE_CLIP, FEATURE_CLIP)
    x_std = np.where(np.isfinite(x_std), x_std, 0.0).astype(np.float32)

    active_nf = panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0) & np.isfinite(panel.close) & (panel.close > 0.0)
    top30_daily = panel.in_top30[day_idxs] & active_nf[day_idxs]
    sigma_ann_daily = panel.sigma_ann[day_idxs]

    train_days = np.flatnonzero((day_idxs >= panel.pretrain_start_idx) & (day_ts_ms <= INTERNAL_TRAIN_END_MS))
    val_days = np.flatnonzero((day_ts_ms >= INTERNAL_VAL_START_MS) & (day_idxs <= panel.pretrain_end_idx))
    sel_days = np.flatnonzero((day_idxs >= panel.sel_start_idx) & (day_idxs <= panel.sel_end_idx))
    all_days = np.arange(len(day_idxs), dtype=np.int64)
    assert int(day_ts_ms[train_days[-1]]) < INTERNAL_PURGE_END_MS < int(day_ts_ms[val_days[0]])

    labels = compute_daily_labels_and_costs(panel, day_idxs)
    assert int(np.max(labels["label_end_ms"][train_days])) <= INTERNAL_PURGE_END_MS
    assert int(np.max(labels["label_end_ms"][val_days])) <= PG1_PURGE_END_MS

    # Purged 4-horizon targets for Stage 1a SFT
    t_tr, m_tr = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=INTERNAL_PURGE_END_MS)
    t_va, m_va = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=PG1_PURGE_END_MS)
    mh_targets = np.full_like(t_tr, np.nan)
    mh_masks = np.zeros_like(m_tr, dtype=bool)
    mh_targets[train_days], mh_masks[train_days] = t_tr[train_days], m_tr[train_days]
    mh_targets[val_days], mh_masks[val_days] = t_va[val_days], m_va[val_days]

    print(f"[3/9] Training 3-seed ~1.01M-param SFT -> PPO & GRPO on {dev}...", flush=True)
    d_len, n_sym = len(day_idxs), len(panel.symbols)
    sig_m10a_s = np.full((3, d_len, n_sym), np.nan, dtype=np.float64)
    sig_m10b_s = np.full((3, d_len, n_sym), np.nan, dtype=np.float64)
    sig_m10c_s = np.full((3, d_len, n_sym), np.nan, dtype=np.float64)
    rm_m10b_s = np.ones((3, d_len), dtype=np.float64)
    rm_m10c_s = np.ones((3, d_len), dtype=np.float64)

    m10a_infos, m10b_infos, m10c_infos = {}, {}, {}
    for si, seed in enumerate(SEEDS_P9_TORCH):
        ts_s = time.time()
        set_all_seeds(seed)
        m_sft, i_sft = train_m10a_sft(
            x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, mh_targets, mh_masks, labels,
            train_days, val_days, dev, seed=seed,
        )
        torch.save(m_sft.state_dict(), CKPT_DIR / f"m10a_seed{seed}.pt")
        sa, _, _ = rollout_deterministic_signals(m_sft, x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, labels, all_days, dev)
        sig_m10a_s[si] = sa
        m10a_infos[str(seed)] = i_sft

        set_all_seeds(seed)
        m_ppo, i_ppo = train_m10b_ppo(
            m_sft, x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, labels,
            train_days, val_days, dev, seed=seed, n_iters=18, ep_len=64, ppo_epochs=2, lr=5e-5, beta_kl=0.05,
        )
        torch.save(m_ppo.state_dict(), CKPT_DIR / f"m10b_seed{seed}.pt")
        sb, rmb, _ = rollout_deterministic_signals(m_ppo, x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, labels, all_days, dev)
        sig_m10b_s[si], rm_m10b_s[si] = sb, rmb
        m10b_infos[str(seed)] = i_ppo

        set_all_seeds(seed)
        m_grpo, i_grpo = train_m10c_grpo(
            m_sft, x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, labels,
            train_days, val_days, dev, seed=seed, n_iters=18, ep_len=64, group_size=8, lr=5e-5, beta_kl=0.05,
        )
        torch.save(m_grpo.state_dict(), CKPT_DIR / f"m10c_seed{seed}.pt")
        sc, rmc, _ = rollout_deterministic_signals(m_grpo, x_std, sig_m8, sigma_ann_daily, top30_daily, missing_count, labels, all_days, dev)
        sig_m10c_s[si], rm_m10c_s[si] = sc, rmc
        m10c_infos[str(seed)] = i_grpo

        print(
            f"      Seed {seed} ({time.time()-ts_s:.1f}s) | "
            f"SFT pre_ep={i_sft['pre_best_ep']} ft_ep={i_sft['ft_best_ep']} val={i_sft['ft_best_val']:+.5f} (ep0={i_sft['ft_val0']:+.5f}) | "
            f"PPO best_it={i_ppo['best_iter']} vsc={i_ppo['best_val_score']:+.4f} (it0={i_ppo['val_score_iter0']:+.4f}) rm=[{rmb[sel_days].min():.3f},{rmb[sel_days].max():.3f}] | "
            f"GRPO best_it={i_grpo['best_iter']} vsc={i_grpo['best_val_score']:+.4f} rm=[{rmc[sel_days].min():.3f},{rmc[sel_days].max():.3f}]",
            flush=True,
        )

    sig_m10a = _safe_nanmean_axis0(sig_m10a_s)
    sig_m10b = _safe_nanmean_axis0(sig_m10b_s)
    sig_m10c = _safe_nanmean_axis0(sig_m10c_s)
    rm_m10b = np.clip(np.mean(rm_m10b_s, axis=0), 0.50, 1.50)
    rm_m10c = np.clip(np.mean(rm_m10c_s, axis=0), 0.50, 1.50)

    npz_path = CKPT_DIR / "signals_phase9.npz"
    np.savez_compressed(
        npz_path,
        day_idxs=day_idxs, day_ts_ms=day_ts_ms, symbols=np.asarray(panel.symbols),
        sig_M10a=sig_m10a, sig_M10b=sig_m10b, sig_M10c=sig_m10c,
        rm_M10b=rm_m10b, rm_M10c=rm_m10c,
        sig_M10a_seeds=sig_m10a_s, sig_M10b_seeds=sig_m10b_s, sig_M10c_seeds=sig_m10c_s,
        rm_M10b_seeds=rm_m10b_s, rm_M10c_seeds=rm_m10c_s,
    )

    # Also build alt5 fallback notice: signals exist for top30_pit slots; check coverage!
    sig_models: dict[str, SignalModel] = {
        "M10a": DailyMTFSignal(name="m10a_1m_sft", precomputed_daily=sig_m10a, day_ts_ms=day_ts_ms),
        "M10b": DailyMTFSignal(name="m10b_1m_ppo", precomputed_daily=sig_m10b, day_ts_ms=day_ts_ms, risk_mult_daily=rm_m10b),
        "M10c": DailyMTFSignal(name="m10c_1m_grpo", precomputed_daily=sig_m10c, day_ts_ms=day_ts_ms, risk_mult_daily=rm_m10c),
    }

    print("[4/9] Evaluating 12 variants x 3 tracks x 2 cost regimes...", flush=True)
    engine = BacktestEngine(panel=panel)
    tail_sel = build_tail_shock_market(panel, "selection")
    tail_pre = build_tail_shock_market(panel, "pretrain")
    results_sel, results_pre = [], []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(trk["equity"], trk["universe"])
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            cost = CostConfig(cost_mult=c_cfg["cost_mult"])
            for vid in VARIANTS:
                meta = VARIANT_META[vid]
                scfg = StrategyConfig(name=vid, signal_family=meta["signal_family"], sigma_target=meta["sigma_target"], g_max=meta["g_max"])
                smod = sig_models[meta["model"]]
                rp, _ = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "pretrain", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_pre)
                results_pre.append(rp)
                rs, res_s = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "selection", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_sel)
                rs["ex_sol_logg"] = _run_ex_sol(panel, scfg, smod, acct) if cname == "taker_1x" else float("nan")
                results_sel.append(rs)
                sel_returns[(tid, cname, vid)] = res_s.hourly_net_r.copy()
                if cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    print(
                        f"      Sel {tid:20s} {vid:24s}: PnL=${rs['net_pnl_usdt']:+9.2f} "
                        f"Mo={rs['monthly_comp_return_pct']:+5.2f}% NSR={rs['net_sharpe']:+.3f} "
                        f"DD={rs['max_drawdown_pct']:5.2f}% P30={rs['p_dd30_12m']:.3f}/{rs['p_dd30_12m_tail_rho1']:.3f} "
                        f"exSOL={rs['ex_sol_logg']:+.3f} Liq={rs['liquidations']}",
                        flush=True,
                    )

    # Seed dispersion on acct_10k_top30 taker_1x 1x
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    seed_disp = {}
    for mk, sa_arr, rm_arr in (("M10a", sig_m10a_s, None), ("M10b", sig_m10b_s, rm_m10b_s), ("M10c", sig_m10c_s, rm_m10c_s)):
        scfg = StrategyConfig(name=mk, signal_family=MODEL_FAM[mk], sigma_target=0.12, g_max=1.0)
        srs = []
        for si, seed in enumerate(SEEDS_P9_TORCH):
            sm_s = DailyMTFSignal(name=f"{mk}_s{seed}", precomputed_daily=sa_arr[si], day_ts_ms=day_ts_ms, risk_mult_daily=(rm_arr[si] if rm_arr is not None else None))
            r = engine.run(BacktestConfig(scfg, acct_10k, "selection", skip_mc=True), signal_model=sm_s)
            srs.append(float(r.metrics["net_sharpe"]))
        seed_disp[mk] = {"sr_min": min(srs), "sr_max": max(srs), "sr_std": float(np.std(srs, ddof=1)), "per_seed_sr": dict(zip(map(str, SEEDS_P9_TORCH), srs))}

    # Signal correlations vs M8
    sel_t30 = np.zeros((d_len, n_sym), dtype=bool)
    sel_t30[sel_days] = top30_daily[sel_days]
    sig_corr = {}
    for mk, sm in (("M10a", sig_m10a), ("M10b", sig_m10b), ("M10c", sig_m10c)):
        ok = sel_t30 & np.isfinite(sig_m8) & np.isfinite(sm)
        sig_corr[mk] = {"n_pairs": int(np.sum(ok)), "pearson_r_vs_m8": float(np.corrcoef(sig_m8[ok], sm[ok])[0, 1]) if np.sum(ok) > 2 else float("nan")}

    # [5/9] Pooled DSR(570/577/580)
    print("[5/9] Computing DSR(570/577/580) & B=10,000 paired bootstraps...", flush=True)
    prior_df = pd.read_parquet(TRIALS_PARQUET)
    san_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
        "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
        "phase7_daily_mtf", "phase8_xasset_gpu",
    }
    prior_sr = prior_df.loc[prior_df["phase"].isin(san_phases) & (prior_df["slice"] == "selection") & (prior_df["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    assert len(prior_sr) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING}, got {len(prior_sr)}"
    p9_sr_h = [float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0 for rr in sel_returns.values()]
    var_sr_h = float(np.var((prior_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p9_sr_h, ddof=1))

    for r in results_sel:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        r["dsr_k570"] = float(_compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k577"] = float(_compute_dsr(rr, k_trials=K_AUDIT_BASE, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k580"] = float(_compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["psr_k1"] = float(_psr_k1(rr))

    # Paired bootstrap diffs
    p1_r = engine.run(BacktestConfig(get_strategy_preset("p1_e6"), acct_10k, "selection", skip_mc=True))
    n4_r = engine.run(BacktestConfig(get_strategy_preset("n4_btcspill"), acct_10k, "selection", skip_mc=True))
    m9b_r = engine.run(BacktestConfig(get_strategy_preset("m9b_xasset"), acct_10k, "selection", skip_mc=True))
    paired_10k = {}
    for mk in MODELS:
        v1 = f"{MODEL_PREFIX[mk]}_s12"
        rr1 = sel_returns[("acct_10k_top30", "taker_1x", v1)]
        paired_10k[f"{v1}-P1"] = paired_block_boot_p4(rr1, p1_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P9, seed=SEED_P9_BOOT + 1)
        paired_10k[f"{v1}-N4"] = paired_block_boot_p4(rr1, n4_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P9, seed=SEED_P9_BOOT + 2)
        paired_10k[f"{v1}-M9b"] = paired_block_boot_p4(rr1, m9b_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P9, seed=SEED_P9_BOOT + 3)
    for md in MODES:
        va = f"M10a_1m_sft_{md['suffix']}"
        for rl_m in ("M10b", "M10c"):
            vr = f"{MODEL_PREFIX[rl_m]}_{md['suffix']}"
            paired_10k[f"{vr}-{va}"] = paired_block_boot_p4(
                sel_returns[("acct_10k_top30", "taker_1x", vr)],
                sel_returns[("acct_10k_top30", "taker_1x", va)],
                block_len=BLOCK_LEN_H, n_boot=N_BOOT_P9, seed=SEED_P9_BOOT + (hash_id_to_int(f"{vr}-{va}") % 1000),
            )

    # Evaluate all 4 immutable gates
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_sel}
    gates: dict[str, Any] = {}
    for vid in VARIANTS:
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2x = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        g_map: dict[str, Any] = {}
        # P9-10PCT-10K
        ok_10k = (
            r10["monthly_comp_return_pct"] >= 10.0 and r10["ann_log_growth"] >= TEN_PCT_MO_LOGG
            and r10_2x["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0
            and (not r10["ruin"])
        )
        g_map["P9-10PCT-10K"] = "PASS" if ok_10k else "FAIL"
        # P9-10PCT-100
        f2 = r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        ok_100 = (r100["monthly_comp_return_pct"] >= 10.0) and (f2 > 0.0) and (r100["ex_sol_logg"] > 0.0) and (not r100["ruin"])
        g_map["P9-10PCT-100"] = "PASS" if ok_100 else "FAIL"
        if VARIANT_META[vid]["mode"] == "1x":
            p_p1 = 1.0 - float(paired_10k[f"{vid}-P1"]["p_delta_logg_gt0"])
            p_n4 = 1.0 - float(paired_10k[f"{vid}-N4"]["p_delta_logg_gt0"])
            p_m9b = 1.0 - float(paired_10k[f"{vid}-M9b"]["p_delta_logg_gt0"])
            ok_1x = (
                r10["net_pnl_usdt"] > max(ANCHOR_P1_SEL_10K_PNL, ANCHOR_N4_SEL_10K_PNL, ANCHOR_M9B_SEL_10K_PNL)
                and p_p1 < 0.05 and p_n4 < 0.05 and p_m9b < 0.05
                and r10["p_dd30_12m"] < 0.05 and r10["dsr_k570"] >= 0.95 and r10["dsr_k580"] >= 0.95
                and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0 and r10_2x["ann_log_growth"] > 0.0 and (not r10["ruin"])
            )
            g_map["P9-1X"] = "PASS" if ok_1x else "FAIL"
        if VARIANT_META[vid]["model"] in ("M10b", "M10c"):
            va = f"M10a_1m_sft_{dict(s12='s12', lev2x_s24='lev2x_s24', lev5x_s60='lev5x_s60', lev8x_s96='lev8x_s96')[vid.split('_', 3)[-1]]}"
            p_rl = 1.0 - float(paired_10k[f"{vid}-{va}"]["p_delta_logg_gt0"])
            g_map["P9-RL-GAIN"] = "PASS" if p_rl < 0.05 else "FAIL"
            g_map["p_vs_sft"] = p_rl
        gates[vid] = g_map

    # [6/9] Independent NautilusTrader 1.231.0 cross-check on top 1x & top non-ruined high-lev (5x/8x)
    top_1x = max([f"{MODEL_PREFIX[m]}_s12" for m in MODELS], key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"])
    hi_cands = [v for v in VARIANTS if VARIANT_META[v]["mode"] in ("5x", "8x") and not by_sel[("acct_10k_top30", "taker_1x", v)]["ruin"]]
    top_hi = max(hi_cands, key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"]) if hi_cands else None
    nt_checks = {}
    for vchk in ([top_1x] + ([top_hi] if top_hi else [])):
        mt = VARIANT_META[vchk]
        print(f"[6/9] NautilusTrader cross-check on {vchk}...", flush=True)
        ntr = run_nautilus_comparison(
            BacktestConfig(StrategyConfig(vchk, mt["signal_family"], mt["sigma_target"], mt["g_max"]), acct_10k, "selection", skip_mc=True),
            panel=panel, signal_model=sig_models[mt["model"]], fill_mode="p_fill",
        )
        nt_checks[vchk] = ntr
        print(f"      NT {vchk}: Custom=${ntr['custom_net_pnl_usdt']:+.2f} | NT=${ntr['nautilus_reconciled_net_pnl_usdt']:+.2f} | Δ={ntr['net_pnl_diff_usdt']:+.2f} ({ntr['net_pnl_diff_pct_of_pnl']:.3f}%) | {'PASS' if ntr['parity_ok_5pct'] else 'FAIL'}", flush=True)

    # [7/9] Atomic append +648 rows to research/trials.parquet
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_trials_append:
        print(f"[7/9] Appending +{EXPECTED_ROWS_APPEND} rows to research/trials.parquet...", flush=True)
        new_rows = []
        tnum = TRIAL_ID_START_NUM - 1
        for r in results_sel:
            sd = seed_disp.get(r["model"], {})
            notes = (
                f"phase={PHASE_TAG};model={r['model']};mode={r['mode']};cost_regime={r['cost_regime']};"
                f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit_base={K_AUDIT_BASE};"
                f"K_audit_grid={K_AUDIT_EXITING};dsr_k577={r['dsr_k577']:.4f};dsr_k580={r['dsr_k580']:.4f};"
                f"psr_k1={r['psr_k1']:.4f};monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
                f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
                f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f};"
                f"seed_min_sr={sd.get('sr_min', 0.0):.4f};seed_max_sr={sd.get('sr_max', 0.0):.4f}"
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
                "dsr_running": (r["dsr_k570"], float("nan"), float("nan")),
            }
            for mn, (mv, cl, ch) in m_vals.items():
                tnum += 1
                new_rows.append({
                    "trial_id": f"P9-{tnum:04d}", "phase": PHASE_TAG, "date_utc": date_str,
                    "author": "ml_engineer", "variant_name": f"{r['variant_id']}_{r['cost_regime']}",
                    "universe": r["universe"], "account_size_usdt": r["equity_start_usdt"], "slice": "selection",
                    "metric_name": mn, "metric_value": float(mv), "ci_low": float(cl), "ci_high": float(ch),
                    "status": "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k570"] < 0.50 else "PASS_DSR"),
                    "notes": notes, "code_ref": "research/phase9/run_phase9_rl_gpu.py",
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
        "device_info": dev_info,
        "benchmark_cpu": bench_cpu,
        "benchmark_gpu": bench_gpu,
        "gpu_speedup_per_sample": round(speedup, 2),
        "m10a_training": m10a_infos,
        "m10b_training": m10b_infos,
        "m10c_training": m10c_infos,
        "signal_corr_vs_m8": sig_corr,
        "risk_mult_stats_sel": {
            "M10b": {"mean": float(rm_m10b[sel_days].mean()), "min": float(rm_m10b[sel_days].min()), "max": float(rm_m10b[sel_days].max())},
            "M10c": {"mean": float(rm_m10c[sel_days].mean()), "min": float(rm_m10c[sel_days].min()), "max": float(rm_m10c[sel_days].max())},
        },
        "seed_dispersion_10k_sel_1x": seed_disp,
        "paired_diffs_10k_sel": paired_10k,
        "gates": gates,
        "nautilus_checks": nt_checks,
        "multiple_testing": {"rows_before": rows_before, "rows_after": rows_after, "rows_appended": rows_after - rows_before, "k_nominal": K_NOMINAL_EXITING, "k_audit_base": K_AUDIT_BASE, "k_audit_grid": K_AUDIT_EXITING, "var_sr_hourly": var_sr_h},
        "results_selection": results_sel,
        "results_pretrain": results_pre,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise report
    lines = [
        "# Phase 9 Report — `~1.01M`-Param `LargeCrossAssetTradingTransformer` (SFT → PPO & GRPO on RX 7800 XT)",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}` (`elapsed {payload['elapsed_s']:.1f}s`)",
        f"- **Prereg SHA-256:** `{prereg_sha}` (`PASS`)",
        f"- **Hardware:** `{dev_info['device_name']}` (`torch {dev_info['torch_version']}`, `hip={dev_info['hip_version']}`, per-sample speedup **`{speedup:.1f}×`**, peak VRAM `{bench_gpu['peak_vram_mb']:.1f} MB`)",
        f"- **Multiple-Testing Ledger:** `{rows_before} -> {rows_after}` (`K_nominal={K_NOMINAL_EXITING}`, `K_audit_base={K_AUDIT_BASE}`, `K_audit_grid={K_AUDIT_EXITING}`)",
        "",
        "## Selection OOS — `$10,000 top30_pit` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Ann LogG | Net SR | Max DD | `P30` Base / `ρ=1` | `ex-SOL` | `2×` LogG | `DSR(570/580)` | `-30%` Gap | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for vid in VARIANTS:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        fc = "RUIN" if r1["flash_crash_30pct"]["liquidated_ruin"] else "SURV"
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | "
            f"`{r1['net_sharpe']:+.3f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | "
            f"`{r1['ex_sol_logg']:+.3f}` | `{r2['ann_log_growth']:+.4f}` | `{r1['dsr_k570']*100:.2f}%/{r1['dsr_k580']*100:.2f}%` | "
            f"`{fc}` | `{gates[vid]['P9-10PCT-10K']}` |"
        )
    lines.extend([
        "",
        "## Selection OOS — `$100 alt5_pit_nosurv` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Ann (%) | Max DD | `P30` Base / `ρ=1` | `$2/mo` Net | `ex-SOL` | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ])
    for vid in VARIANTS:
        r1 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        f2 = r1["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_comp_return_pct']:+.1f}%` | "
            f"`{r1['max_drawdown_pct']:.1f}%` | `{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `${f2:+.2f}` | `{r1['ex_sol_logg']:+.3f}` | `{gates[vid]['P9-10PCT-100']}` |"
        )
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
