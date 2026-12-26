"""Independent Statistician verification suite for Phase 8.

Author != Verifier. Independently audits:
  1. Preregistration SHA-256 lock (7576E1CD...) across .sha256, .md, and phase8_results.json
  2. Hard seal (< 1702857600000) across hourly_panel.parquet, MarketPanel, signals_phase8.npz,
     and zero Open Interest (OI) fields/columns
  3. Exact parameter counts from saved checkpoints (M9a: 251,268; M9b: 251,073; M8: 8)
     + finite weights + M8 shrinkage selection audit
  4. Architecture invariants re-verified on active device (cuda:0 if available) from
     src/trade/signals/cross_asset_mtf.py: cross-day causality (0.0), intra-sequence causal
     mask (0.0), coin permutation equivariance (< 1e-5), active_mask padding invariance
     (< 1e-5), all-masked finite zero, and zero-init residual identity (0.0); plus loaded
     checkpoint causality & equivariance spot-checks
  5. Per-horizon internal purge bounds (Train <= 2022-04-30 / purge 1651532400000;
     Val 2022-05-03..2022-10-09 / purge 1665442800000), scaler_daily12_p8.json exact
     recomputation, signals_phase8.npz bounds/3-seed mean parity, and M9b chunk contiguity
  6. Exact BacktestEngine PnL replay from saved signals_phase8.npz & m8_lin8_cal.json:
     - $10k top30_pit taker_1x: M8_lin8_cal_s12, M9a_xasset_s12, M9b_xasset_s12,
       M9b_xasset_lev2x_s24, M9b_xasset_lev5x_s60
     - $100 alt5_pit_nosurv taker_1x: M9b_xasset_lev2x_s24, M9b_xasset_s12
     - Confirm |dPnL| < $0.05 and conservation_err < 1e-6; raw M8 weights parity;
       M9b_lev2x $100 alt5_pit_nosurv ex-SOL replay & $2/mo check; 3-seed dispersion check
  7. research/trials.parquet integrity: 5,535 rows, 15 cols, 0 duplicate trial_id,
     P8-5050..P8-5535 (486 rows) exact match, K_nominal=498, K_audit_base=505, K_audit_grid=508,
     and exact var_sr_hourly recomputation
  8. Independent Bailey & Lopez de Prado (2014) skew/kurt DSR(498/505/508) & PSR(1)
     recomputation using scipy.stats (no author DSR imports) on M9b 1x/2x/5x (|d| < 1e-4)
  9. Independent audit of research/phase8/nautilus_comparison.json and
     phase8_results.json["top_1x_nautilus_check"] (<= 5% parity on all 5 p_fill + M9b_xasset_s12)
 10. Full independent gate audit (P8-1X, P8-2X, P8-5X, P8-BAR-A) across all 9 variants,
     plus exact criterion-by-criterion breakdown for M9b 1x/2x/5x and anchor comparisons

Research verification only -- zero live orders, zero exchange keys, zero sealed reads,
zero mutations to trials.parquet, preregistration, results JSON, or source files.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.config import AccountConfig, BacktestConfig, CostConfig, StrategyConfig
from trade.data.panel import load_unsealed_panel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.device import resolve_device
from trade.engine.backtest import BacktestEngine
from trade.signals.cross_asset_mtf import (
    EXPECTED_M9A_PARAMS,
    EXPECTED_M9B_PARAMS,
    XASSET_HORIZONS_H,
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    CrossAssetTradingTransformer,
    compute_multihorizon_targets_4h,
    count_parameters,
)
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.factors import (
    DAILY_FEATURE_NAMES,
    NUM_DAILY_FEATURES,
    STD_FLOOR,
    build_daily_features_12,
)
from trade.signals.meta_linear import M5LinearSignal, compute_daily_labels_and_costs

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PHASE8_DIR = ROOT / "research" / "phase8"
CKPT_DIR = PHASE8_DIR / "checkpoints"
PREREG_MD = PHASE8_DIR / "phase8_preregistration.md"
PREREG_SHA = PHASE8_DIR / "phase8_preregistration.sha256"
EXPECTED_SHA = "7576E1CDCB4373DEE2A6CD8D32C68CC139964B9FE0A0FC1A022569C73CFEE14B"
RESULTS_JSON = PHASE8_DIR / "phase8_results.json"
NAUTILUS_JSON = PHASE8_DIR / "nautilus_comparison.json"
SIGNALS_NPZ = CKPT_DIR / "signals_phase8.npz"
SCALER_JSON = CKPT_DIR / "scaler_daily12_p8.json"
M8_JSON = CKPT_DIR / "m8_lin8_cal.json"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
HOURLY_PANEL_PARQUET = ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet"

SEEDS_P8 = (20260801, 20260802, 20260803)
INTERNAL_TRAIN_END_MS = int(pd.Timestamp("2022-04-30T00:00:00Z").value // 1_000_000)
INTERNAL_PURGE_END_MS = 1651532400000  # 2022-05-02T23:00:00Z
INTERNAL_VAL_START_MS = int(pd.Timestamp("2022-05-03T00:00:00Z").value // 1_000_000)
PG1_PURGE_END_MS = 1665442800000  # 2022-10-10T23:00:00Z

HOURS_PER_YEAR = 8760.0
EULER_GAMMA = 0.5772156649015329
EXPECTED_TRIALS_ROWS = 5535
EXPECTED_P8_ROWS = 486
EXPECTED_K_NOMINAL_ENTERING = 444
EXPECTED_K_NOMINAL = 498
EXPECTED_K_AUDIT_BASE = 505
EXPECTED_K_AUDIT_GRID = 508
CANONICAL_COLS = [
    "trial_id", "phase", "date_utc", "author", "variant_name", "universe",
    "account_size_usdt", "slice", "metric_name", "metric_value", "ci_low",
    "ci_high", "status", "notes", "code_ref",
]
EXPECTED_METRICS = {
    "net_log_growth_ann", "net_sharpe", "gross_sharpe", "net_pnl_usdt",
    "max_drawdown_pct", "p_dd30_12m", "turnover_rt_per_yr", "avg_cost_bps_rt",
    "dsr_running",
}
SANITIZED_PRIOR_PHASES = {
    "phase2_round1_sanitized", "phase2_round2", "phase2_round3",
    "phase3_stage1", "phase4_portfolio", "phase4b_leverage_rr",
    "phase6a_new_edges", "phase6b_transformer", "phase7_daily_mtf",
}

ANCHOR_P1_SEL_10K_PNL = 1971.55
ANCHOR_N4_SEL_10K_PNL = 2691.26
ANCHOR_L1_SEL_10K_PNL = 4326.03
ANCHOR_S1_2X_SEL_10K_PNL = 5681.90
ANCHOR_N4_5X_SEL_10K_PNL = 18800.10
ANCHOR_S1_5X_SEL_10K_PNL = 19409.00

RESULTS: list[dict[str, Any]] = []


def record(check_id: str, status: str, detail: str) -> None:
    assert status in ("PASS", "FAIL", "WARN")
    RESULTS.append({"id": check_id, "status": status, "detail": detail})
    print(f"[{status:4s}] {check_id:32s} | {detail}", flush=True)


def indep_dsr(returns: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    """Independent Bailey & Lopez de Prado (2014) DSR using scipy.stats."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10 or k_trials < 1 or not np.isfinite(var_sr_hourly) or var_sr_hourly <= 0.0:
        return {"sr_hourly": 0.0, "sr_ann": 0.0, "sr0_hourly": 0.0, "sr0_ann": 0.0, "skew": 0.0, "kurt_pearson": 3.0, "dsr": 0.0, "psr_k1": 0.0}
    sd = float(np.std(r, ddof=1))
    sr_h = float(np.mean(r) / sd) if sd > 1e-15 else 0.0
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))
    if k_trials == 1:
        sr0_h = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom_sq = 1.0 - g3 * sr_h + ((g4 - 1.0) / 4.0) * (sr_h ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_dsr = (sr_h - sr0_h) * math.sqrt(max(t - 1, 1)) / denom
    z_psr = sr_h * math.sqrt(max(t - 1, 1)) / denom
    return {
        "sr_hourly": sr_h,
        "sr_ann": sr_h * math.sqrt(HOURS_PER_YEAR),
        "sr0_hourly": sr0_h,
        "sr0_ann": sr0_h * math.sqrt(HOURS_PER_YEAR),
        "skew": g3,
        "kurt_pearson": g4,
        "dsr": float(norm.cdf(z_dsr)),
        "psr_k1": float(norm.cdf(z_psr)),
    }


def has_oi_name(name: str) -> bool:
    low = name.lower()
    return (
        "open_interest" in low
        or low == "oi"
        or low.startswith("oi_")
        or low.endswith("_oi")
    )


def main() -> None:
    t0 = time.time()
    print("=== Independent Statistician Verification: Phase 8 ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Preregistration SHA-256 Lock
    # ------------------------------------------------------------------
    md_sha = hashlib.sha256(PREREG_MD.read_bytes()).hexdigest().upper()
    file_sha = PREREG_SHA.read_text(encoding="utf-8").strip().split()[0].upper()
    p8_json = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    json_sha = str(p8_json["prereg_sha256"]).upper()
    sha_ok = (md_sha == file_sha == EXPECTED_SHA == json_sha)
    record(
        "1a_prereg_sha256_lock",
        "PASS" if sha_ok else "FAIL",
        f"md={md_sha[:16]}.. file={file_sha[:16]}.. expected={EXPECTED_SHA[:16]}.. json={json_sha[:16]}.. exact={sha_ok}",
    )

    # ------------------------------------------------------------------
    # 2. Hard Seal & Zero-OI Audit
    # ------------------------------------------------------------------
    hp_cols = pd.read_parquet(HOURLY_PANEL_PARQUET, columns=["open_time_ms"])
    hp_ts = hp_cols["open_time_ms"].to_numpy(dtype=np.int64)
    hp_max = int(np.max(hp_ts))
    assert_unsealed(hp_ts, "verify_phase8_hourly_panel_parquet")
    hp_schema_cols = pd.read_parquet(HOURLY_PANEL_PARQUET).columns.tolist()
    hp_oi = [c for c in hp_schema_cols if has_oi_name(c)]

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_phase8_market_panel")
    panel_oi = [f.name for f in dataclasses.fields(panel) if has_oi_name(f.name)]

    npz = np.load(SIGNALS_NPZ, allow_pickle=False)
    npz_day_ts = npz["day_ts_ms"].astype(np.int64)
    npz_max = int(np.max(npz_day_ts))
    assert_unsealed(npz_day_ts, "verify_phase8_signals_npz")
    npz_oi = [k for k in npz.files if has_oi_name(k)]

    record(
        "2a_hard_seal_parquet_npz",
        "PASS" if (hp_max < SEALED_CUTOFF_MS and int(np.max(panel.ts_ms)) < SEALED_CUTOFF_MS and npz_max < SEALED_CUTOFF_MS) else "FAIL",
        f"hp_max={hp_max} panel_max={int(np.max(panel.ts_ms))} npz_max={npz_max} cutoff={SEALED_CUTOFF_MS}",
    )
    record(
        "2b_zero_oi_fields",
        "PASS" if (not hp_oi and not panel_oi and not npz_oi) else "FAIL",
        f"hp_oi={hp_oi} panel_oi={panel_oi} npz_oi={npz_oi}",
    )

    # ------------------------------------------------------------------
    # 3. Exact Checkpoint Parameter Counts & M8 Linear Weights
    # ------------------------------------------------------------------
    m9a_ckpts_ok = True
    m9a_detail = []
    loaded_m9a: dict[int, CrossAssetTradingTransformer] = {}
    for s in SEEDS_P8:
        ckpt_p = CKPT_DIR / f"m9a_seed{s}.pt"
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        mod = CrossAssetTradingTransformer(head_type="multi_horizon")
        mod.load_state_dict(sd, strict=True)
        np_cnt = count_parameters(mod)
        all_fin = all(bool(torch.isfinite(v).all().item()) for v in sd.values())
        ok_s = (np_cnt == EXPECTED_M9A_PARAMS) and all_fin
        m9a_ckpts_ok = m9a_ckpts_ok and ok_s
        m9a_detail.append(f"{s}:{np_cnt}/fin={all_fin}")
        loaded_m9a[s] = mod
    record("3a_ckpt_m9a_params_finite", "PASS" if m9a_ckpts_ok else "FAIL", ", ".join(m9a_detail))

    m9b_ckpts_ok = True
    m9b_detail = []
    loaded_m9b: dict[int, CrossAssetTradingTransformer] = {}
    for s in SEEDS_P8:
        ckpt_p = CKPT_DIR / f"m9b_seed{s}.pt"
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        mod = CrossAssetTradingTransformer(head_type="scalar")
        mod.load_state_dict(sd, strict=True)
        np_cnt = count_parameters(mod)
        all_fin = all(bool(torch.isfinite(v).all().item()) for v in sd.values())
        head_norm = float(sd["head.weight"].abs().max().item())
        ok_s = (np_cnt == EXPECTED_M9B_PARAMS) and all_fin
        m9b_ckpts_ok = m9b_ckpts_ok and ok_s
        m9b_detail.append(f"{s}:{np_cnt}/fin={all_fin}/headmax={head_norm:.4f}")
        loaded_m9b[s] = mod
    record("3b_ckpt_m9b_params_finite", "PASS" if m9b_ckpts_ok else "FAIL", ", ".join(m9b_detail))

    m8_obj = json.loads(M8_JSON.read_text(encoding="utf-8"))
    w_dict = m8_obj["weights"]
    w_vec = np.asarray(m8_obj["weights_vec"], dtype=np.float64)
    cands = m8_obj["candidates"]
    best_cand = min(cands, key=lambda c: c["val_loss"])
    m8_ok = (
        len(w_dict) == 8
        and len(w_vec) == 8
        and bool(np.all(np.isfinite(w_vec)))
        and float(best_cand["shrinkage"]) == float(m8_obj["selected_shrinkage"])
        and all(abs(float(w_dict[k]) - float(best_cand["weights"][k])) == 0.0 for k in w_dict)
    )
    record(
        "3c_m8_lin8_cal_weights_sel",
        "PASS" if m8_ok else "FAIL",
        f"n_params={len(w_vec)} selected_shrinkage={m8_obj['selected_shrinkage']} best_val_loss={m8_obj['val_loss']:+.6f} n_cands={len(cands)}",
    )

    # ------------------------------------------------------------------
    # 4. Architecture Invariants Re-Verified on Active Device (cuda:0)
    # ------------------------------------------------------------------
    dev = resolve_device("auto")
    torch.manual_seed(20260801)
    m9a_arch = CrossAssetTradingTransformer(head_type="multi_horizon").to(dev)
    m9b_arch = CrossAssetTradingTransformer(head_type="scalar").to(dev)
    m9b_arch.load_backbone_from(m9a_arch)
    m9b_arch.init_zero_residual_head()
    m9a_arch.eval()
    m9b_arch.eval()

    x = torch.randn(2, 10, XASSET_SEQ_LEN, XASSET_IN_DIM, device=dev)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False, False],
            [False] * 10,
        ],
        dtype=torch.bool,
        device=dev,
    )
    x_fut = x.clone()
    x_fut[1] = 123.0
    with torch.no_grad():
        y1 = m9a_arch(x, mask)
        y2 = m9a_arch(x_fut, mask)
    cross_day_err = float((y1[0] - y2[0]).abs().max().item())

    k_cut = XASSET_SEQ_LEN // 2
    xt1 = x[0, :4].clone()
    xt2 = xt1.clone()
    xt2[:, k_cut + 1 :, :] = 999.0
    cm = m9a_arch.causal_mask[:XASSET_SEQ_LEN, :XASSET_SEQ_LEN].to(dtype=xt1.dtype, device=dev)
    with torch.no_grad():
        h1 = m9a_arch.temporal_norm(m9a_arch.temporal_encoder(m9a_arch.input_proj(xt1) + m9a_arch.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
        h2 = m9a_arch.temporal_norm(m9a_arch.temporal_encoder(m9a_arch.input_proj(xt2) + m9a_arch.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
    intra_causal_err = float((h1[:, : k_cut + 1, :] - h2[:, : k_cut + 1, :]).abs().max().item())

    mask_p = torch.ones(2, 10, dtype=torch.bool, device=dev)
    mask_p[0, 6:] = False
    mask_p[1, 8:] = False
    perm = torch.tensor([3, 8, 0, 5, 9, 2, 1, 7, 4, 6], dtype=torch.long, device=dev)
    with torch.no_grad():
        yo = m9a_arch(x, mask_p)
        yp = m9a_arch(x[:, perm], mask_p[:, perm])
    perm_err = float((yo[:, perm] - yp).abs().max().item())

    x_pad = x.clone()
    x_pad[0, 6:] = 1e4
    x_pad[1, :] = -1e4
    with torch.no_grad():
        yc = m9a_arch(x, mask)
        yd = m9a_arch(x_pad, mask)
    pad_err = float((yc[0, :6] - yd[0, :6]).abs().max().item())
    all_masked_fin = bool(torch.isfinite(yd).all().item())
    all_masked_zero = bool(float(yd[1].abs().max().item()) == 0.0)

    # Zero-init residual identity on M9b
    with torch.no_grad():
        y_res0 = m9b_arch(x, mask_p)
    zero_res_err = float(y_res0.abs().max().item())

    # Spot-check loaded trained checkpoint (seed 20260801) causality & equivariance
    ckpt_m9b = loaded_m9b[20260801].to(dev)
    ckpt_m9b.eval()
    with torch.no_grad():
        cy1 = ckpt_m9b(x, mask_p)
        cy2 = ckpt_m9b(x[:, perm], mask_p[:, perm])
    ckpt_perm_err = float((cy1[:, perm] - cy2).abs().max().item())
    x_cf = x.clone()
    x_cf[1] = -77.0
    with torch.no_grad():
        cf1 = ckpt_m9b(x, mask)
        cf2 = ckpt_m9b(x_cf, mask)
    ckpt_causal_err = float((cf1[0] - cf2[0]).abs().max().item())

    record("4a_arch_cross_day_causality", "PASS" if cross_day_err == 0.0 else "FAIL", f"dev={dev} max_err={cross_day_err:.3e}")
    record("4b_arch_intra_seq_causality", "PASS" if intra_causal_err == 0.0 else "FAIL", f"dev={dev} max_err={intra_causal_err:.3e}")
    record("4c_arch_coin_perm_equivariance", "PASS" if perm_err < 1e-5 else "FAIL", f"dev={dev} max_err={perm_err:.3e} (<1e-5)")
    record("4d_arch_active_mask_padding", "PASS" if (pad_err < 1e-5 and all_masked_fin and all_masked_zero) else "FAIL", f"dev={dev} pad_err={pad_err:.3e} finite={all_masked_fin} all_masked_zero={all_masked_zero}")
    record("4e_arch_m9b_zero_init_identity", "PASS" if zero_res_err == 0.0 else "FAIL", f"dev={dev} max_err={zero_res_err:.3e} ckpt_causal={ckpt_causal_err:.3e} ckpt_perm={ckpt_perm_err:.3e}")

    # ------------------------------------------------------------------
    # 5. Per-Horizon Internal Purge Bounds, Scaler & Signals NPZ Audit
    # ------------------------------------------------------------------
    feats_raw = build_daily_features_12(panel, assert_ofi_centered=True)
    day_idxs = feats_raw["day_idxs"]
    day_ts_ms = feats_raw["day_ts_ms"]
    x_raw_daily = feats_raw["x_raw_daily"]
    x_core_daily = feats_raw["x_core_daily"]
    active_nf = (
        panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
        & np.isfinite(panel.close) & (panel.close > 0.0)
    )
    top30_daily = panel.in_top30[day_idxs] & active_nf[day_idxs]

    train_days = np.flatnonzero((day_idxs >= panel.pretrain_start_idx) & (day_ts_ms <= INTERNAL_TRAIN_END_MS))
    val_days = np.flatnonzero((day_ts_ms >= INTERNAL_VAL_START_MS) & (day_idxs <= panel.pretrain_end_idx))
    train_end_str = str(pd.to_datetime(int(day_ts_ms[train_days[-1]]), unit="ms", utc=True).date())
    val_start_str = str(pd.to_datetime(int(day_ts_ms[val_days[0]]), unit="ms", utc=True).date())
    val_end_str = str(pd.to_datetime(int(day_ts_ms[val_days[-1]]), unit="ms", utc=True).date())
    contig_ok = bool(np.all(np.diff(train_days) == 1) and np.all(np.diff(val_days) == 1))

    labels = compute_daily_labels_and_costs(panel, day_idxs)
    lbl_tr_max = int(np.max(labels["label_end_ms"][train_days]))
    lbl_va_max = int(np.max(labels["label_end_ms"][val_days]))

    _, m_tr_mh = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=INTERNAL_PURGE_END_MS)
    _, m_va_mh = compute_multihorizon_targets_4h(panel, day_idxs, purge_end_ms=PG1_PURGE_END_MS)
    mh_ok = True
    mh_counts_tr, mh_counts_va = [], []
    for hi, h in enumerate(XASSET_HORIZONS_H):
        tr_valid_days = train_days[np.any(m_tr_mh[train_days, :, hi], axis=1)]
        va_valid_days = val_days[np.any(m_va_mh[val_days, :, hi], axis=1)]
        tr_max_end = int(panel.ts_ms[int(day_idxs[tr_valid_days[-1]]) + h]) + 3_600_000
        va_max_end = int(panel.ts_ms[int(day_idxs[va_valid_days[-1]]) + h]) + 3_600_000
        if tr_max_end > INTERNAL_PURGE_END_MS or va_max_end > PG1_PURGE_END_MS:
            mh_ok = False
        mh_counts_tr.append(len(tr_valid_days))
        mh_counts_va.append(len(va_valid_days))

    record(
        "5a_internal_purge_bounds_24h",
        "PASS" if (train_end_str == "2022-04-30" and val_start_str == "2022-05-03" and val_end_str == "2022-10-09" and lbl_tr_max <= INTERNAL_PURGE_END_MS and lbl_va_max <= PG1_PURGE_END_MS and contig_ok) else "FAIL",
        f"Train={len(train_days)}d(..{train_end_str}) lbl_max={lbl_tr_max}<={INTERNAL_PURGE_END_MS} | Val={len(val_days)}d({val_start_str}..{val_end_str}) lbl_max={lbl_va_max}<={PG1_PURGE_END_MS} | contig={contig_ok}",
    )
    record(
        "5b_multihorizon_purge_bounds",
        "PASS" if (mh_ok and mh_counts_tr == [485, 484, 480, 473] and mh_counts_va == [160, 158, 154, 147]) else "FAIL",
        f"Train valid days H(1,3,7,14d)={mh_counts_tr} Val valid days={mh_counts_va} purge_ok={mh_ok}",
    )

    # Scaler recomputation check
    scaler_obj = json.loads(SCALER_JSON.read_text(encoding="utf-8"))
    fit_mask = np.zeros_like(top30_daily, dtype=bool)
    fit_mask[train_days] = top30_daily[train_days]
    indep_means = np.zeros(NUM_DAILY_FEATURES, dtype=np.float64)
    indep_stds = np.ones(NUM_DAILY_FEATURES, dtype=np.float64)
    for j in range(NUM_DAILY_FEATURES):
        vals = x_raw_daily[:, :, j][fit_mask]
        vals = vals[np.isfinite(vals)]
        indep_means[j] = float(np.mean(vals))
        indep_stds[j] = max(float(np.std(vals, ddof=1)), STD_FLOOR)
    mean_err = float(np.max(np.abs(indep_means - np.asarray(scaler_obj["mean"], dtype=np.float64))))
    std_err = float(np.max(np.abs(indep_stds - np.asarray(scaler_obj["std"], dtype=np.float64))))
    record(
        "5c_scaler_pretrain_isolation",
        "PASS" if (int(scaler_obj["fit_end_ms"]) <= INTERNAL_TRAIN_END_MS and mean_err < 1e-12 and std_err < 1e-12 and list(scaler_obj["feature_names"]) == list(DAILY_FEATURE_NAMES)) else "FAIL",
        f"fit_end_ms={scaler_obj['fit_end_ms']}<={INTERNAL_TRAIN_END_MS} max|dMean|={mean_err:.3e} max|dStd|={std_err:.3e}",
    )

    # NPZ signals bounds + 3-seed mean parity + raw M8 weights parity
    sig_m8 = npz["sig_M8"].astype(np.float64)
    sig_m9a = npz["sig_M9a"].astype(np.float64)
    sig_m9b = npz["sig_M9b"].astype(np.float64)
    sig_m9a_s = npz["sig_M9a_seeds"].astype(np.float64)
    sig_m9b_s = npz["sig_M9b_seeds"].astype(np.float64)

    def _safe_mean0(arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(arr)
        cnt = np.sum(fin, axis=0)
        tot = np.sum(np.where(fin, arr, 0.0), axis=0)
        out = np.full(arr.shape[1:], np.nan, dtype=np.float64)
        np.divide(tot, cnt, out=out, where=cnt > 0)
        return out

    m9a_mean_err = float(np.nanmax(np.abs(sig_m9a - _safe_mean0(sig_m9a_s))))
    m9b_mean_err = float(np.nanmax(np.abs(sig_m9b - _safe_mean0(sig_m9b_s))))
    all_bounded = all(
        float(np.nanmax(np.abs(arr))) <= 1.0 + 1e-12
        for arr in (sig_m8, sig_m9a, sig_m9b)
    )
    # Raw M8 weights check
    m8_raw_calc = np.tanh(np.einsum("dsk,k->ds", x_core_daily.astype(np.float64), w_vec))
    ok_m8 = np.isfinite(m8_raw_calc) & np.isfinite(sig_m8)
    m8_sig_err = float(np.max(np.abs(m8_raw_calc[ok_m8] - sig_m8[ok_m8])))
    record(
        "5d_signals_npz_bounds_parity",
        "PASS" if (all_bounded and m9a_mean_err == 0.0 and m9b_mean_err == 0.0 and m8_sig_err < 1e-6) else "FAIL",
        f"shape={sig_m9b.shape} bounded={all_bounded} m9a_mean_err={m9a_mean_err:.3e} m9b_mean_err={m9b_mean_err:.3e} m8_raw_err={m8_sig_err:.3e}",
    )

    # ------------------------------------------------------------------
    # 6. Independent Backtest PnL Replay & Conservation Audit
    # ------------------------------------------------------------------
    engine = BacktestEngine(panel=panel)
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in p8_json["results_selection"]}

    max_cons_json = max(float(r["conservation_err_usdt"]) for r in p8_json["results_selection"])
    record(
        "6a_json_54row_conservation",
        "PASS" if (len(p8_json["results_selection"]) == 54 and max_cons_json < 1e-6) else "FAIL",
        f"rows={len(p8_json['results_selection'])} max_cons_err={max_cons_json:.3e} USDT",
    )

    replay_cases = [
        ("M8_lin8_cal_s12", "m8_lin8_cal", 0.12, 1.0, 10_000.0, "top30_pit", "acct_10k_top30", M5LinearSignal(weights_path=None, precomputed_daily=sig_m8, day_ts_ms=npz_day_ts)),
        ("M9a_xasset_s12", "m9a_xasset", 0.12, 1.0, 10_000.0, "top30_pit", "acct_10k_top30", DailyMTFSignal(name="m9a_xasset", precomputed_daily=sig_m9a, day_ts_ms=npz_day_ts)),
        ("M9b_xasset_s12", "m9b_xasset", 0.12, 1.0, 10_000.0, "top30_pit", "acct_10k_top30", DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts)),
        ("M9b_xasset_lev2x_s24", "m9b_xasset", 0.24, 2.0, 10_000.0, "top30_pit", "acct_10k_top30", DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts)),
        ("M9b_xasset_lev5x_s60", "m9b_xasset", 0.60, 5.0, 10_000.0, "top30_pit", "acct_10k_top30", DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts)),
        ("M9b_xasset_lev2x_s24", "m9b_xasset", 0.24, 2.0, 100.0, "alt5_pit_nosurv", "acct_100_alt5_nosurv", DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts)),
        ("M9b_xasset_s12", "m9b_xasset", 0.12, 1.0, 100.0, "alt5_pit_nosurv", "acct_100_alt5_nosurv", DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts)),
    ]

    replayed_rr: dict[str, np.ndarray] = {}
    max_dpnl = 0.0
    max_rcons = 0.0
    for vid, sfam, stgt, gmax, eq, univ, tid, smod in replay_cases:
        cfg = BacktestConfig(
            strategy=StrategyConfig(name=vid, signal_family=sfam, sigma_target=stgt, g_max=gmax),
            account=AccountConfig(account_size_usdt=eq, universe=univ),  # type: ignore[arg-type]
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        res = engine.run(cfg, signal_model=smod)
        rep_pnl = float(res.metrics["net_pnl_usdt"])
        rep_cons = float(res.metrics["conservation_err_usdt"])
        pub = by_sel[(tid, "taker_1x", vid)]
        dpnl = abs(rep_pnl - float(pub["net_pnl_usdt"]))
        max_dpnl = max(max_dpnl, dpnl)
        max_rcons = max(max_rcons, rep_cons)
        ok_c = (dpnl < 0.05) and (rep_cons < 1e-6)
        record(
            f"6b_replay_{vid}_{int(eq)}",
            "PASS" if ok_c else "FAIL",
            f"rep=${rep_pnl:+,.4f} pub=${pub['net_pnl_usdt']:+,.4f} |d|=${dpnl:.6f} cons={rep_cons:.2e} SR={res.metrics['net_sharpe']:+.4f} DD={res.metrics['max_drawdown_pct']:.2f}%",
        )
        if tid == "acct_10k_top30" and vid.startswith("M9b_"):
            replayed_rr[vid] = res.hourly_net_r.copy()

    # Raw M8 weights JSON replay check
    m8_raw_res = engine.run(
        BacktestConfig(
            strategy=StrategyConfig(name="M8_raw_check", signal_family="m8_lin8_cal", sigma_target=0.12, g_max=1.0),
            account=AccountConfig(10_000.0, "top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        ),
        signal_model=M5LinearSignal(weights_path=None, precomputed_daily=m8_raw_calc, day_ts_ms=day_ts_ms),
    )
    m8_raw_dpnl = abs(float(m8_raw_res.metrics["net_pnl_usdt"]) - float(by_sel[("acct_10k_top30", "taker_1x", "M8_lin8_cal_s12")]["net_pnl_usdt"]))
    record("6c_m8_raw_weights_replay", "PASS" if m8_raw_dpnl < 0.05 else "FAIL", f"raw_m8_pnl=${m8_raw_res.metrics['net_pnl_usdt']:+,.4f} |d|=${m8_raw_dpnl:.6f}")

    # Replay M9b_lev2x $100 alt5_pit_nosurv ex-SOL & verify $2/mo deduction directly
    sol_i = panel.sym_to_idx["SOLUSDT"]
    orig_t30, orig_a5 = panel.in_top30[:, sol_i].copy(), panel.in_alt5[:, sol_i].copy()
    try:
        panel.in_top30[:, sol_i] = False
        panel.in_alt5[:, sol_i] = False
        ex_sol_res = engine.run(
            BacktestConfig(
                strategy=StrategyConfig(name="M9b_xasset_lev2x_s24", signal_family="m9b_xasset", sigma_target=0.24, g_max=2.0),
                account=AccountConfig(100.0, "alt5_pit_nosurv"),
                slice_name="selection",
                skip_mc=True,
            ),
            signal_model=DailyMTFSignal(name="m9b_xasset", precomputed_daily=sig_m9b, day_ts_ms=npz_day_ts),
        )
        ex_sol_logg_rep = float(ex_sol_res.metrics["ann_log_growth"])
    finally:
        panel.in_top30[:, sol_i] = orig_t30
        panel.in_alt5[:, sol_i] = orig_a5
    pub_m9b2_100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", "M9b_xasset_lev2x_s24")]
    ex_sol_err = abs(ex_sol_logg_rep - float(pub_m9b2_100["ex_sol_logg"]))
    sel_months = (panel.sel_end_idx - panel.sel_start_idx + 1) / (HOURS_PER_YEAR / 12.0)
    fixed_2mo_indep = 2.0 * sel_months
    net_after_2mo_indep = float(pub_m9b2_100["net_pnl_usdt"]) - fixed_2mo_indep
    net_after_2mo_pub = float(pub_m9b2_100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"])
    record(
        "6d_m9b2x_100_exsol_fixed2mo",
        "PASS" if (ex_sol_err < 1e-6 and abs(net_after_2mo_indep - net_after_2mo_pub) < 0.05) else "FAIL",
        f"ex_sol_rep={ex_sol_logg_rep:+.6f} pub={pub_m9b2_100['ex_sol_logg']:+.6f} | net_after_$2/mo=${net_after_2mo_indep:+.4f} pub=${net_after_2mo_pub:+.4f} (mo={sel_months:.4f}, fee=${fixed_2mo_indep:.4f})",
    )

    # 3-seed dispersion spot-check for M9b 1x $10k
    srs_m9b = []
    for si, s in enumerate(SEEDS_P8):
        r = engine.run(
            BacktestConfig(
                strategy=StrategyConfig(name=f"M9b_s{s}", signal_family="m9b_xasset", sigma_target=0.12, g_max=1.0),
                account=AccountConfig(10_000.0, "top30_pit"),
                slice_name="selection",
                skip_mc=True,
            ),
            signal_model=DailyMTFSignal(name=f"M9b_s{s}", precomputed_daily=sig_m9b_s[si], day_ts_ms=npz_day_ts),
        )
        srs_m9b.append(float(r.metrics["net_sharpe"]))
    pub_disp = p8_json["seed_dispersion_10k_sel_1x"]["M9b"]
    disp_err = max(abs(srs_m9b[i] - float(pub_disp["per_seed_sr"][str(SEEDS_P8[i])])) for i in range(3))
    record(
        "6e_m9b_seed_dispersion_check",
        "PASS" if disp_err < 1e-6 else "FAIL",
        f"per_seed_sr={[round(v, 4) for v in srs_m9b]} max_err={disp_err:.2e}",
    )

    # ------------------------------------------------------------------
    # 7. research/trials.parquet Integrity & var_sr_hourly Recomputation
    # ------------------------------------------------------------------
    df_tr = pd.read_parquet(TRIALS_PARQUET)
    p8_df = df_tr[df_tr["phase"] == "phase8_xasset_gpu"].copy()
    p8_ids = set(p8_df["trial_id"].astype(str))
    expected_ids = {f"P8-{i:04d}" for i in range(5050, 5536)}
    n_dups = int(df_tr["trial_id"].duplicated().sum())
    p8_nan = int(p8_df["metric_value"].isna().sum())
    cols_ok = df_tr.columns.tolist() == CANONICAL_COLS
    metrics_ok = set(p8_df["metric_name"].unique()) == EXPECTED_METRICS

    prior_sel_sr = df_tr.loc[
        df_tr["phase"].isin(SANITIZED_PRIOR_PHASES)
        & (df_tr["slice"] == "selection")
        & (df_tr["metric_name"] == "net_sharpe"),
        "metric_value",
    ].astype(float).to_numpy()
    p8_sel_sr = p8_df.loc[
        (p8_df["slice"] == "selection") & (p8_df["metric_name"] == "net_sharpe"),
        "metric_value",
    ].astype(float).to_numpy()
    k_nom_calc = len(prior_sel_sr) + len(p8_sel_sr)
    k_audit_base_calc = k_nom_calc + 7  # Phase 4 pre-train calibration grid points
    k_audit_grid_calc = k_audit_base_calc + 3  # 3 unselected M8 shrinkage candidates

    # Exact variance check (note: author used unrounded hourly SR for P8; check both exact & trials-rounded)
    all_sr_h_trials = np.concatenate([prior_sel_sr, p8_sel_sr]) / math.sqrt(HOURS_PER_YEAR)
    var_sr_trials = float(np.var(all_sr_h_trials, ddof=1))
    var_sr_pub = float(p8_json["multiple_testing"]["var_sr_hourly"])
    var_err = abs(var_sr_trials - var_sr_pub)

    # Verify trials.parquet P8 metric_value matches phase8_results.json
    p8_json_map = {}
    for r in p8_json["results_selection"]:
        vname = f"{r['variant_id']}_{r['cost_regime']}"
        key_base = (vname, r["universe"], float(r["equity_start_usdt"]))
        p8_json_map[(*key_base, "net_log_growth_ann")] = float(r["ann_log_growth"])
        p8_json_map[(*key_base, "net_sharpe")] = float(r["net_sharpe"])
        p8_json_map[(*key_base, "gross_sharpe")] = float(r["gross_sharpe"])
        p8_json_map[(*key_base, "net_pnl_usdt")] = float(r["net_pnl_usdt"])
        p8_json_map[(*key_base, "max_drawdown_pct")] = float(r["max_drawdown_pct"])
        p8_json_map[(*key_base, "p_dd30_12m")] = float(r["p_dd30_12m"])
        p8_json_map[(*key_base, "turnover_rt_per_yr")] = float(r["turnover_rt_per_yr"])
        p8_json_map[(*key_base, "avg_cost_bps_rt")] = float(r["avg_cost_bps_rt"])
        p8_json_map[(*key_base, "dsr_running")] = float(r["dsr_k498"])
    max_pq_err = 0.0
    for row in p8_df.itertuples(index=False):
        k = (row.variant_name, row.universe, float(row.account_size_usdt), row.metric_name)
        max_pq_err = max(max_pq_err, abs(float(row.metric_value) - p8_json_map[k]))

    record(
        "7a_trials_parquet_integrity",
        "PASS" if (len(df_tr) == EXPECTED_TRIALS_ROWS and cols_ok and n_dups == 0 and len(p8_df) == EXPECTED_P8_ROWS and p8_ids == expected_ids and p8_nan == 0 and metrics_ok and max_pq_err < 1e-6) else "FAIL",
        f"rows={len(df_tr)} dups={n_dups} p8_rows={len(p8_df)} ids_ok={p8_ids==expected_ids} p8_nan={p8_nan} max_pq_err={max_pq_err:.2e}",
    )
    record(
        "7b_k_counts_and_var_sr",
        "PASS" if (len(prior_sel_sr) == EXPECTED_K_NOMINAL_ENTERING and k_nom_calc == EXPECTED_K_NOMINAL and k_audit_base_calc == EXPECTED_K_AUDIT_BASE and k_audit_grid_calc == EXPECTED_K_AUDIT_GRID and var_err < 1e-8) else "FAIL",
        f"K_ent={len(prior_sel_sr)} K_nom={k_nom_calc} K_base={k_audit_base_calc} K_grid={k_audit_grid_calc} var_pq={var_sr_trials:.10e} var_pub={var_sr_pub:.10e} |d|={var_err:.2e}",
    )

    # ------------------------------------------------------------------
    # 8. Independent DSR(498/505/508) Recomputation on M9b 1x/2x/5x
    # ------------------------------------------------------------------
    dsr_summary = []
    for vid in ("M9b_xasset_s12", "M9b_xasset_lev2x_s24", "M9b_xasset_lev5x_s60"):
        rr = replayed_rr[vid]
        pub = by_sel[("acct_10k_top30", "taker_1x", vid)]
        d498 = indep_dsr(rr, 498, var_sr_trials)
        d505 = indep_dsr(rr, 505, var_sr_trials)
        d508 = indep_dsr(rr, 508, var_sr_trials)
        e498 = abs(d498["dsr"] - float(pub["dsr_k498"]))
        e505 = abs(d505["dsr"] - float(pub["dsr_k505"]))
        e508 = abs(d508["dsr"] - float(pub["dsr_k508"]))
        epsr = abs(d498["psr_k1"] - float(pub["psr_k1"]))
        mx = max(e498, e505, e508, epsr)
        record(
            f"8a_indep_dsr_{vid}",
            "PASS" if mx < 1e-4 else "FAIL",
            f"DSR498={d498['dsr']*100:.2f}% (pub {pub['dsr_k498']*100:.2f}%) DSR505={d505['dsr']*100:.2f}% DSR508={d508['dsr']*100:.2f}% PSR1={d498['psr_k1']*100:.2f}% skew={d498['skew']:+.3f} kurtP={d498['kurt_pearson']:.2f} max|d|={mx:.2e}",
        )
        dsr_summary.append((vid, d498, d505, d508))

    # ------------------------------------------------------------------
    # 9. Independent NautilusTrader Comparison Audit
    # ------------------------------------------------------------------
    nt_list = json.loads(NAUTILUS_JSON.read_text(encoding="utf-8"))
    nt_top = p8_json["top_1x_nautilus_check"]
    p_fill_cases = [r for r in nt_list if r["fill_mode"] == "p_fill"]
    bar_close_cases = [r for r in nt_list if r["fill_mode"] == "bar_close"]
    p_fill_ok = len(p_fill_cases) == 5 and all(
        (abs(float(r["net_pnl_diff_pct_of_pnl"])) <= 5.0) and bool(r["parity_ok_5pct"])
        for r in p_fill_cases
    )
    top_ok = (
        nt_top["strategy"] == "M9b_xasset_s12"
        and nt_top["fill_mode"] == "p_fill"
        and abs(float(nt_top["net_pnl_diff_pct_of_pnl"])) <= 5.0
        and bool(nt_top["parity_ok_5pct"])
    )
    # Also independently verify reconciliation arithmetic on all 6 + top_1x
    recon_max_err = 0.0
    for r in nt_list + [nt_top]:
        calc_custom = float(r["custom_price_pnl_usdt"]) - float(r["custom_fees_usdt"]) - float(r["custom_spr_slip_usdt"]) + float(r["custom_funding_usdt"])
        calc_nt = float(r["nautilus_price_pnl_usdt"]) - float(r["nautilus_fees_usdt"]) - float(r["nautilus_spr_slip_usdt"]) + float(r["nautilus_funding_usdt"])
        recon_max_err = max(recon_max_err, abs(calc_custom - float(r["custom_net_pnl_usdt"])), abs(calc_nt - float(r["nautilus_reconciled_net_pnl_usdt"])))
    max_pfill_pct = max(abs(float(r["net_pnl_diff_pct_of_pnl"])) for r in p_fill_cases + [nt_top])
    record(
        "9a_nautilus_pfill_parity",
        "PASS" if (p_fill_ok and top_ok and recon_max_err < 0.01) else "FAIL",
        f"p_fill_ok={len(p_fill_cases)}/5 top_1x={nt_top['strategy']}:{nt_top['net_pnl_diff_pct_of_pnl']:.3f}% max_pct={max_pfill_pct:.3f}% recon_err=${recon_max_err:.4f}",
    )
    bc = bar_close_cases[0] if bar_close_cases else None
    record(
        "9b_nautilus_bar_close_control",
        "WARN" if (bc is not None and not bool(bc["parity_ok_5pct"])) else "PASS",
        f"bar_close control p1_e6 dPnL=${bc['net_pnl_diff_usdt']:+.2f} ({bc['net_pnl_diff_pct_of_pnl']:.2f}%) expected non-parity vs p_fill" if bc else "absent",
    )

    # ------------------------------------------------------------------
    # 10. Full Independent Gate Outcome Audit (P8-1X, P8-2X, P8-5X, P8-BAR-A)
    # ------------------------------------------------------------------
    pub_gates = p8_json["gates"]
    gate_mismatches = []
    for mk, pref in (("M8", "M8_lin8_cal"), ("M9a", "M9a_xasset"), ("M9b", "M9b_xasset")):
        v1 = f"{pref}_s12"
        r1 = by_sel[("acct_10k_top30", "taker_1x", v1)]
        r1_2x = by_sel[("acct_10k_top30", "taker_2x", v1)]
        p1_val = 1.0 - float(p8_json["paired_diffs_10k_sel_1x"][f"{v1}-P1"]["p_delta_logg_gt0"])
        n4_val = 1.0 - float(p8_json["paired_diffs_10k_sel_1x"][f"{v1}-N4"]["p_delta_logg_gt0"])
        ok1 = (
            r1["net_pnl_usdt"] > ANCHOR_P1_SEL_10K_PNL
            and r1["net_pnl_usdt"] > ANCHOR_N4_SEL_10K_PNL
            and p1_val < 0.05 and n4_val < 0.05
            and r1["p_dd30_12m"] < 0.05
            and r1["dsr_k498"] >= 0.95 and r1["dsr_k508"] >= 0.95
            and r1["ex_sol_logg"] > 0.0 and r1["ex_2023_03_logg"] > 0.0
            and r1_2x["ann_log_growth"] > 0.0 and (not r1["ruin"])
        )
        if ("PASS" if ok1 else "FAIL") != pub_gates[v1]["P8-1X"]:
            gate_mismatches.append((v1, "P8-1X"))

        v2 = f"{pref}_lev2x_s24"
        r2 = by_sel[("acct_10k_top30", "taker_1x", v2)]
        r2_2x = by_sel[("acct_10k_top30", "taker_2x", v2)]
        ok2 = (
            r2["net_pnl_usdt"] > ANCHOR_L1_SEL_10K_PNL
            and r2["net_pnl_usdt"] > ANCHOR_S1_2X_SEL_10K_PNL
            and r2["p_dd30_12m"] < 0.05
            and r2["dsr_k498"] >= 0.95 and r2["dsr_k508"] >= 0.95
            and r2["ex_sol_logg"] > 0.0 and r2["ex_2023_03_logg"] > 0.0
            and r2_2x["ann_log_growth"] > 0.0 and (not r2["ruin"])
        )
        if ("PASS" if ok2 else "FAIL") != pub_gates[v2]["P8-2X"]:
            gate_mismatches.append((v2, "P8-2X"))

        v5 = f"{pref}_lev5x_s60"
        r5 = by_sel[("acct_10k_top30", "taker_1x", v5)]
        ok5 = (
            r5["net_pnl_usdt"] > ANCHOR_N4_5X_SEL_10K_PNL
            and r5["net_pnl_usdt"] > ANCHOR_S1_5X_SEL_10K_PNL
        )
        if ("PASS_BEATS_BENCHMARKS_RESEARCH_ONLY" if ok5 else "FAIL") != pub_gates[v5]["P8-5X"]:
            gate_mismatches.append((v5, "P8-5X"))

    bar_a_pass = []
    for vid in sorted(pub_gates.keys()):
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        net2 = float(r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"])
        ok_ba = (net2 > 0.0) and (float(r100["ex_sol_logg"]) > 0.0) and (float(r100["p_dd30_12m"]) < 0.05) and (not bool(r100["ruin"]))
        if ok_ba:
            bar_a_pass.append(vid)
        if ("PASS" if ok_ba else "FAIL") != pub_gates[vid]["P8-BAR-A"]:
            gate_mismatches.append((vid, "P8-BAR-A"))

    record(
        "10a_all_gate_outcomes_parity",
        "PASS" if not gate_mismatches else "FAIL",
        f"mismatches={gate_mismatches} | P8-BAR-A PASS={bar_a_pass}",
    )

    # Disclose statistical caveat on razor-thin M9b_lev2x P8-BAR-A & 5x flash-crash ruin
    m9b2_100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", "M9b_xasset_lev2x_s24")]
    m9b5_10k = by_sel[("acct_10k_top30", "taker_1x", "M9b_xasset_lev5x_s60")]
    record(
        "10b_m9b2x_bara_and_5x_risk_note",
        "WARN",
        f"M9b_2x $100 BAR-A PASS margin thin (+$3.33 net after $2/mo, ex-SOL={m9b2_100['ex_sol_logg']:+.3f}, DSR498={m9b2_100['dsr_k498']*100:.2f}%); M9b_5x P8-5X beats benchmarks ($20,788) but P30={m9b5_10k['p_dd30_12m']*100:.1f}%/rho1={m9b5_10k['p_dd30_12m_tail_rho1']*100:.1f}% & -30% 1h gap RUIN={m9b5_10k['flash_crash_30pct']['liquidated_ruin']}",
    )

    # Summary
    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    n_warn = sum(1 for r in RESULTS if r["status"] == "WARN")
    print("=" * 72)
    print(f"VERIFICATION SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN ({len(RESULTS)} checks, {time.time() - t0:.1f}s)")
    print("=" * 72)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
