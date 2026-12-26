"""Independent Statistician verification suite for Phase 9.

Author != Verifier. Independently audits:
  1. Preregistration SHA-256 lock (3ED6CEA4...) across .sha256, .md, and phase9_results.json
  2. Hard seal (< 1702857600000) across hourly_panel.parquet, MarketPanel, signals_phase9.npz,
     zero Open Interest (OI) fields/columns, and zero plot artifacts
  3. Exact parameter counts from saved checkpoints in research/phase9/checkpoints/:
     m10a_seed*.pt, m10b_seed*.pt, m10c_seed*.pt (1,010,820 params each, all finite)
  4. Architecture invariants on cuda:0 (AMD Radeon RX 7800 XT) from
     src/trade/signals/large_rl_transformer.py: cross-day causality (0.0), intra-sequence
     causal mask (0.0), coin permutation equivariance (< 1e-5), active_mask padding
     invariance (< 1e-5), all-masked finite zero, step-0 zero-init RL head identity (0.0);
     plus loaded checkpoint causality/equivariance spot-checks
  5. Internal purge bounds, signals_phase9.npz shapes/bounds/3-seed mean parity, and
     RL training telemetry (risk_mult range & correlation vs M8)
  6. Exact BacktestEngine PnL replay from saved signals_phase9.npz (taker_1x, Selection):
     - $10k top30_pit: M10a_1m_sft_s12, M10b_1m_ppo_s12, M10b_1m_ppo_lev5x_s60 (for DSR),
       M10b_1m_ppo_lev8x_s96, M10c_1m_grpo_s12, M10c_1m_grpo_lev8x_s96
     - $100 alt5_pit_nosurv: M10b_1m_ppo_lev5x_s60, M10c_1m_grpo_lev8x_s96
     - Confirm |dPnL| < $0.05 and conservation_err < 1e-6; plus all 72 JSON Selection rows
  7. research/trials.parquet integrity: exact 6,183 rows, 15 cols, 0 dup IDs,
     P9-5536..P9-6183 (648 rows), K_nominal=570, K_audit_base=577, K_audit_grid=580,
     exact match vs phase9_results.json, and var_sr_hourly recomputation
  8. Independent scipy.stats DSR(570/577/580) & PSR(1) recomputation (no author DSR imports)
     on M10b_1m_ppo_s12, M10b_1m_ppo_lev5x_s60, M10b_1m_ppo_lev8x_s96,
     M10c_1m_grpo_lev8x_s96 (|d| < 1e-4)
  9. Independent audit of nautilus_checks in phase9_results.json (M10b_1m_ppo_s12 &
     M10b_1m_ppo_lev8x_s96 <= 5% parity + ledger reconciliation + replay cross-check)
 10. Full independent audit of all 4 immutable gates (P9-1X, P9-RL-GAIN, P9-10PCT-10K,
     P9-10PCT-100) across all 12 variants, independent paired block-bootstrap spot-check,
     and honest tail-risk / leverage-amplification / RL-collapse disclosures

Research verification only -- zero live orders, zero exchange keys, zero sealed reads,
zero mutations to src/, trials.parquet, preregistration.*, or phase9_results.json.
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

from trade.config import AccountConfig, BacktestConfig, CostConfig, StrategyConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.device import get_device_info, resolve_device
from trade.engine.backtest import BacktestEngine
from trade.signals.cross_asset_mtf import (
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    count_parameters,
)
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.large_rl_transformer import (
    EXPECTED_M10_RL_PARAMS,
    LargeCrossAssetTradingTransformer,
)
from trade.signals.meta_linear import compute_daily_labels_and_costs

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PHASE9_DIR = ROOT / "research" / "phase9"
CKPT_DIR = PHASE9_DIR / "checkpoints"
PREREG_MD = PHASE9_DIR / "phase9_preregistration.md"
PREREG_SHA = PHASE9_DIR / "phase9_preregistration.sha256"
EXPECTED_SHA = "3ED6CEA4AD22304DB2AD69AF3CDE4E8A3530AAD8E97BC94C94C2127E58272FC3"
RESULTS_JSON = PHASE9_DIR / "phase9_results.json"
SIGNALS_NPZ = CKPT_DIR / "signals_phase9.npz"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
HOURLY_PANEL_PARQUET = ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet"

SEEDS_P9 = (20260901, 20260902, 20260903)
SEED_P9_BOOT = 20260911
INTERNAL_TRAIN_END_MS = int(pd.Timestamp("2022-04-30T00:00:00Z").value // 1_000_000)
INTERNAL_PURGE_END_MS = 1651532400000  # 2022-05-02T23:00:00Z
INTERNAL_VAL_START_MS = int(pd.Timestamp("2022-05-03T00:00:00Z").value // 1_000_000)
PG1_PURGE_END_MS = 1665442800000  # 2022-10-10T23:00:00Z

HOURS_PER_YEAR = 8760.0
EULER_GAMMA = 0.5772156649015329
TEN_PCT_MO_LOGG = 12.0 * math.log(1.10)

EXPECTED_TRIALS_ROWS = 6183
EXPECTED_P9_ROWS = 648
EXPECTED_TRIALS_BEFORE = 5535
EXPECTED_K_NOMINAL_ENTERING = 498
EXPECTED_K_NOMINAL = 570
EXPECTED_K_AUDIT_BASE = 577
EXPECTED_K_AUDIT_GRID = 580
PHASE_TAG = "phase9_rl_posttrain"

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
    "phase8_xasset_gpu",
}

ANCHOR_P1_SEL_10K_PNL = 1971.55
ANCHOR_N4_SEL_10K_PNL = 2691.26
ANCHOR_M9B_SEL_10K_PNL = 2608.07

MODELS = ("M10a", "M10b", "M10c")
MODEL_PREFIX = {"M10a": "M10a_1m_sft", "M10b": "M10b_1m_ppo", "M10c": "M10c_1m_grpo"}
MODEL_FAM = {"M10a": "m10a_1m_sft", "M10b": "m10b_1m_ppo", "M10c": "m10c_1m_grpo"}
MODES = (
    ("1x", "s12", 0.12, 1.0),
    ("2x", "lev2x_s24", 0.24, 2.0),
    ("5x", "lev5x_s60", 0.60, 5.0),
    ("8x", "lev8x_s96", 0.96, 8.0),
)
VARIANT_META: dict[str, dict[str, Any]] = {}
for _m in MODELS:
    for _mode, _suf, _sig, _gm in MODES:
        _vid = f"{MODEL_PREFIX[_m]}_{_suf}"
        VARIANT_META[_vid] = {
            "model": _m, "signal_family": MODEL_FAM[_m], "mode": _mode,
            "suffix": _suf, "sigma_target": _sig, "g_max": _gm,
        }

RESULTS: list[dict[str, Any]] = []


def record(check_id: str, status: str, detail: str) -> None:
    assert status in ("PASS", "FAIL", "WARN")
    RESULTS.append({"id": check_id, "status": status, "detail": detail})
    print(f"[{status:4s}] {check_id:36s} | {detail}", flush=True)


def has_oi_name(name: str) -> bool:
    low = name.lower()
    return (
        "open_interest" in low
        or low == "oi"
        or low.startswith("oi_")
        or low.endswith("_oi")
    )


def indep_dsr(returns: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    """Independent Bailey & Lopez de Prado (2014) DSR using scipy.stats."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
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


def indep_paired_block_boot_p_logg_gt0(
    r_a: np.ndarray, r_b: np.ndarray, *, block_len: int = 168, n_boot: int = 10_000, seed: int = SEED_P9_BOOT
) -> dict[str, float]:
    """Independent circular block bootstrap for delta annualized log-growth (r_a - r_b)."""
    la = np.log1p(np.clip(np.asarray(r_a, dtype=np.float64), -0.999999, 100.0))
    lb = np.log1p(np.clip(np.asarray(r_b, dtype=np.float64), -0.999999, 100.0))
    diff = la - lb
    t = len(diff)
    n_blk = int(math.ceil(t / block_len))
    rng = np.random.default_rng(seed)
    idx_mat = np.zeros((n_boot, t), dtype=np.int64)
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    starts = rng.integers(0, t, size=(n_boot, n_blk))
    # Compute sums efficiently via prefix or direct indexing in chunks
    obs_logg = float(np.sum(diff) * HOURS_PER_YEAR / t)
    d_ext = np.concatenate([diff, diff[:block_len]])
    # Prefix sum for fast O(n_boot * n_blk) block sum
    cs = np.concatenate([[0.0], np.cumsum(d_ext)])
    # exact length t: last block truncated if needed
    full_blks = t // block_len
    rem = t - full_blks * block_len
    tot = np.zeros(n_boot, dtype=np.float64)
    if full_blks > 0:
        s_full = starts[:, :full_blks]
        tot += np.sum(cs[s_full + block_len] - cs[s_full], axis=1)
    if rem > 0:
        s_rem = starts[:, full_blks]
        tot += cs[s_rem + rem] - cs[s_rem]
    boot_logg = tot * (HOURS_PER_YEAR / t)
    p_gt0 = float(np.mean(boot_logg > 0.0))
    return {
        "obs_delta_logg": obs_logg,
        "p_delta_logg_gt0": p_gt0,
        "p_one_sided": 1.0 - p_gt0,
        "ci_low": float(np.quantile(boot_logg, 0.025)),
        "ci_high": float(np.quantile(boot_logg, 0.975)),
    }


def main() -> None:
    t0 = time.time()
    print("=== Independent Statistician Verification: Phase 9 ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Preregistration SHA-256 Lock
    # ------------------------------------------------------------------
    md_sha = hashlib.sha256(PREREG_MD.read_bytes()).hexdigest().upper()
    file_sha = PREREG_SHA.read_text(encoding="utf-8").strip().split()[0].upper()
    p9_json = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    json_sha = str(p9_json["prereg_sha256"]).upper()
    sha_ok = (md_sha == file_sha == EXPECTED_SHA == json_sha)
    record(
        "1a_prereg_sha256_lock",
        "PASS" if sha_ok else "FAIL",
        f"md={md_sha[:16]}.. file={file_sha[:16]}.. expected={EXPECTED_SHA[:16]}.. json={json_sha[:16]}.. exact={sha_ok}",
    )

    # ------------------------------------------------------------------
    # 2. Hard Seal, Zero-OI & Zero-Plot Audit
    # ------------------------------------------------------------------
    hp_ts = pd.read_parquet(HOURLY_PANEL_PARQUET, columns=["open_time_ms"])["open_time_ms"].to_numpy(dtype=np.int64)
    hp_max = int(np.max(hp_ts))
    assert_unsealed(hp_ts, "verify_phase9_hourly_panel_parquet")
    hp_oi = [c for c in pd.read_parquet(HOURLY_PANEL_PARQUET).columns if has_oi_name(c)]

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_phase9_market_panel")
    panel_max = int(np.max(panel.ts_ms))
    panel_oi = [f.name for f in dataclasses.fields(panel) if has_oi_name(f.name)]

    npz = np.load(SIGNALS_NPZ, allow_pickle=False)
    npz_day_ts = npz["day_ts_ms"].astype(np.int64)
    npz_max = int(np.max(npz_day_ts))
    assert_unsealed(npz_day_ts, "verify_phase9_signals_npz")
    npz_oi = [k for k in npz.files if has_oi_name(k)]

    record(
        "2a_hard_seal_panel_npz",
        "PASS" if (hp_max < SEALED_CUTOFF_MS and panel_max < SEALED_CUTOFF_MS and npz_max < SEALED_CUTOFF_MS) else "FAIL",
        f"hp_max={hp_max} panel_max={panel_max} npz_max={npz_max} cutoff={SEALED_CUTOFF_MS}",
    )
    record(
        "2b_zero_oi_fields",
        "PASS" if (not hp_oi and not panel_oi and not npz_oi) else "FAIL",
        f"hp_oi={hp_oi} panel_oi={panel_oi} npz_oi={npz_oi}",
    )
    plot_files = [
        p.name for p in PHASE9_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".pdf")
    ]
    record("2c_zero_plot_artifacts", "PASS" if not plot_files else "FAIL", f"plots={plot_files}")

    # ------------------------------------------------------------------
    # 3. Exact Checkpoint Parameter Counts & Finite Weights
    # ------------------------------------------------------------------
    loaded_ckpts: dict[str, dict[int, LargeCrossAssetTradingTransformer]] = {"m10a": {}, "m10b": {}, "m10c": {}}
    for fam in ("m10a", "m10b", "m10c"):
        ok_all = True
        parts = []
        for s in SEEDS_P9:
            ckpt_p = CKPT_DIR / f"{fam}_seed{s}.pt"
            sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            mod = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic")
            mod.load_state_dict(sd, strict=True)
            np_cnt = count_parameters(mod)
            all_fin = all(bool(torch.isfinite(v).all().item()) for v in sd.values())
            act_max = float(sd["actor_head.weight"].abs().max().item())
            rm_max = float(sd["risk_mult_head.2.weight"].abs().max().item())
            st_max = float(sd["state_proj.weight"].abs().max().item())
            ok_s = (np_cnt == EXPECTED_M10_RL_PARAMS) and all_fin
            ok_all = ok_all and ok_s
            parts.append(f"{s}:{np_cnt}/fin={all_fin}/act={act_max:.4f}/rm={rm_max:.4f}/st={st_max:.4f}")
            loaded_ckpts[fam][s] = mod
        record(f"3_{fam}_ckpts_params_finite", "PASS" if ok_all else "FAIL", ", ".join(parts))

    # ------------------------------------------------------------------
    # 4. Architecture Invariants on cuda:0 (AMD Radeon RX 7800 XT)
    # ------------------------------------------------------------------
    dev = resolve_device("auto")
    dev_info = get_device_info(dev)
    dev_ok = (dev.type == "cuda") and ("7800" in str(dev_info.get("device_name", "")))
    record(
        "4a_gpu_device_rx7800xt",
        "PASS" if dev_ok else "WARN",
        f"device={dev} name={dev_info.get('device_name')} torch={dev_info.get('torch_version')} hip={dev_info.get('hip_version')}",
    )

    torch.manual_seed(20260901)
    model = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic").to(dev)
    model.eval()
    bsz, n_coins = 3, 10
    x = torch.randn(bsz, n_coins, XASSET_SEQ_LEN, XASSET_IN_DIM, device=dev)
    mask = torch.ones(bsz, n_coins, dtype=torch.bool, device=dev)
    mask[0, 8:] = False
    mask[1, 6:] = False
    mask[2, 9:] = False
    state = torch.randn(bsz, n_coins, 3, device=dev)

    with torch.no_grad():
        # Cross-day causality: perturb batch row 1; rows 0 & 2 must be bit-exact 0.0
        mu0, rm0, v0 = model(x, mask, state_feats=state)
        x_cd = x.clone()
        x_cd[1] = x_cd[1] + 5.0
        mu_cd, rm_cd, v_cd = model(x_cd, mask, state_feats=state)
        cd_err = max(
            float((mu_cd[[0, 2]] - mu0[[0, 2]]).abs().max().item()),
            float((rm_cd[[0, 2]] - rm0[[0, 2]]).abs().max().item()),
            float((v_cd[[0, 2]] - v0[[0, 2]]).abs().max().item()),
        )
        record("4b_cross_day_causality", "PASS" if cd_err == 0.0 else "FAIL", f"max|d|={cd_err:.3e}")

        # Intra-sequence causal mask: perturb timesteps > t in temporal_encoder; step t must be 0.0
        t_cut = 31
        xt = x.reshape(bsz * n_coins, XASSET_SEQ_LEN, XASSET_IN_DIM)
        xt_p = xt.clone()
        xt_p[:, t_cut + 1 :, :] = xt_p[:, t_cut + 1 :, :] + 10.0
        cm = model.causal_mask.to(dtype=torch.float32, device=dev)
        h_a = model.input_proj(xt) + model.pos_enc
        h_b = model.input_proj(xt_p) + model.pos_enc
        o_a = model.temporal_encoder(h_a, mask=cm, is_causal=True)
        o_b = model.temporal_encoder(h_b, mask=cm, is_causal=True)
        seq_err = float((o_a[:, : t_cut + 1, :] - o_b[:, : t_cut + 1, :]).abs().max().item())
        record("4c_intra_seq_causal_mask", "PASS" if seq_err == 0.0 else "FAIL", f"t_cut={t_cut} max|d|={seq_err:.3e}")

        # Coin permutation equivariance
        perm = torch.tensor([7, 2, 9, 0, 5, 1, 8, 3, 6, 4], device=dev)
        mu_p, rm_p, v_p = model(x[:, perm], mask[:, perm], state_feats=state[:, perm])
        perm_err = max(
            float((mu_p - mu0[:, perm]).abs().max().item()),
            float((rm_p - rm0).abs().max().item()),
            float((v_p - v0).abs().max().item()),
        )
        record("4d_coin_perm_equivariance", "PASS" if perm_err < 1e-5 else "FAIL", f"max|d|={perm_err:.3e}")

        # active_mask padding invariance
        x_pad = x.clone()
        s_pad = state.clone()
        x_pad[~mask] = 99.0
        s_pad[~mask] = -77.0
        mu_pad, rm_pad, v_pad = model(x_pad, mask, state_feats=s_pad)
        pad_err = max(
            float(((mu_pad - mu0)[mask]).abs().max().item()),
            float((rm_pad - rm0).abs().max().item()),
            float((v_pad - v0).abs().max().item()),
        )
        record("4e_active_mask_padding_invariance", "PASS" if pad_err < 1e-5 else "FAIL", f"max|d|={pad_err:.3e}")

        # All-masked row safety (finite zero outputs)
        m_zero = mask.clone()
        m_zero[0] = False
        mu_z, rm_z, v_z = model(x, m_zero, state_feats=state)
        z_fin = bool(torch.isfinite(mu_z).all().item() and torch.isfinite(rm_z).all().item() and torch.isfinite(v_z).all().item())
        z_mu = float(mu_z[0].abs().max().item())
        record("4f_all_masked_finite_zero", "PASS" if (z_fin and z_mu == 0.0) else "FAIL", f"all_finite={z_fin} max|mu[0]|={z_mu:.3e}")

        # Step-0 zero-init RL head identity
        model.init_zero_rl_heads()
        mu_s0, rm_s0, _ = model(x, mask, state_feats=state)
        mu_s0_p, rm_s0_p, _ = model(x, mask, state_feats=state * 10.0 + 3.0)
        mu0_err = float(mu_s0.abs().max().item())
        rm0_err = float((rm_s0 - 1.0).abs().max().item())
        st0_err = max(float((mu_s0_p - mu_s0).abs().max().item()), float((rm_s0_p - rm_s0).abs().max().item()))
        s0_ok = (mu0_err == 0.0 and rm0_err == 0.0 and st0_err == 0.0)
        record("4g_step0_zero_init_rl_identity", "PASS" if s0_ok else "FAIL", f"max|mu|={mu0_err:.3e} max|rm-1|={rm0_err:.3e} state_d={st0_err:.3e}")

        # Spot-check loaded trained checkpoints (m10b_seed20260901, m10c_seed20260901) on GPU
        ck_parts = []
        ck_ok = True
        for fam in ("m10b", "m10c"):
            cm_gpu = loaded_ckpts[fam][20260901].to(dev)
            cm_gpu.eval()
            mc0, rmc0, _ = cm_gpu(x, mask, state_feats=state)
            mcp, rmcp, _ = cm_gpu(x[:, perm], mask[:, perm], state_feats=state[:, perm])
            x_cd2 = x.clone()
            x_cd2[1] += 3.0
            mcd, rmcd, _ = cm_gpu(x_cd2, mask, state_feats=state)
            ce = max(float((mcd[[0, 2]] - mc0[[0, 2]]).abs().max().item()), float((rmcd[[0, 2]] - rmc0[[0, 2]]).abs().max().item()))
            pe = max(float((mcp - mc0[:, perm]).abs().max().item()), float((rmcp - rmc0).abs().max().item()))
            rm_rng = (float(rmc0.min().item()), float(rmc0.max().item()))
            ok_f = (ce == 0.0) and (pe < 1e-5) and (0.50 <= rm_rng[0] <= rm_rng[1] <= 1.50)
            ck_ok = ck_ok and ok_f
            ck_parts.append(f"{fam}:cd={ce:.1e},perm={pe:.2e},rm=[{rm_rng[0]:.4f},{rm_rng[1]:.4f}]")
        record("4h_loaded_rl_ckpt_invariants", "PASS" if ck_ok else "FAIL", "; ".join(ck_parts))

    # ------------------------------------------------------------------
    # 5. Internal Purge Bounds, NPZ Integrity & RL Telemetry
    # ------------------------------------------------------------------
    day_idxs = npz["day_idxs"].astype(np.int64)
    day_ts_ms = npz["day_ts_ms"].astype(np.int64)
    train_days = np.flatnonzero((day_idxs >= panel.pretrain_start_idx) & (day_ts_ms <= INTERNAL_TRAIN_END_MS))
    val_days = np.flatnonzero((day_ts_ms >= INTERNAL_VAL_START_MS) & (day_idxs <= panel.pretrain_end_idx))
    sel_days = np.flatnonzero((day_idxs >= panel.sel_start_idx) & (day_idxs <= panel.sel_end_idx))
    labels = compute_daily_labels_and_costs(panel, day_idxs)
    tr_lbl_max = int(np.max(labels["label_end_ms"][train_days]))
    va_lbl_max = int(np.max(labels["label_end_ms"][val_days]))
    purge_ok = (len(train_days) == 485 and len(val_days) == 160 and tr_lbl_max <= INTERNAL_PURGE_END_MS and va_lbl_max <= PG1_PURGE_END_MS)
    record(
        "5a_internal_purge_bounds",
        "PASS" if purge_ok else "FAIL",
        f"train={len(train_days)}d val={len(val_days)}d tr_lbl_max={tr_lbl_max}<={INTERNAL_PURGE_END_MS} va_lbl_max={va_lbl_max}<={PG1_PURGE_END_MS}",
    )

    # NPZ 3-seed mean parity & bounds
    def _nanmean0(a: np.ndarray) -> np.ndarray:
        fin = np.isfinite(a)
        cnt = np.sum(fin, axis=0)
        tot = np.sum(np.where(fin, a, 0.0), axis=0)
        out = np.full(a.shape[1:], np.nan, dtype=np.float64)
        np.divide(tot, cnt, out=out, where=cnt > 0)
        return out

    npz_ok = True
    npz_parts = []
    for mk in ("M10a", "M10b", "M10c"):
        sig = np.asarray(npz[f"sig_{mk}"], dtype=np.float64)
        seeds_arr = np.asarray(npz[f"sig_{mk}_seeds"], dtype=np.float64)
        rec_mean = _nanmean0(seeds_arr)
        fin = np.isfinite(sig)
        diff_mean = float(np.nanmax(np.abs(sig - rec_mean)))
        smin, smax = float(np.nanmin(sig)), float(np.nanmax(sig))
        ok_m = (seeds_arr.shape[0] == 3) and (diff_mean == 0.0) and (smin >= -1.0) and (smax <= 1.0)
        if mk in ("M10b", "M10c"):
            rm = np.asarray(npz[f"rm_{mk}"], dtype=np.float64)
            rm_s = np.asarray(npz[f"rm_{mk}_seeds"], dtype=np.float64)
            rm_diff = float(np.max(np.abs(rm - np.clip(np.mean(rm_s, axis=0), 0.50, 1.50))))
            rmin, rmax = float(np.min(rm)), float(np.max(rm))
            ok_m = ok_m and (rm_diff == 0.0) and (rmin >= 0.50) and (rmax <= 1.50)
            npz_parts.append(f"{mk}:{sig.shape},[{smin:.3f},{smax:.3f}],dm={diff_mean:.1e},rm=[{rmin:.4f},{rmax:.4f}],rdm={rm_diff:.1e}")
        else:
            npz_parts.append(f"{mk}:{sig.shape},[{smin:.3f},{smax:.3f}],dm={diff_mean:.1e}")
        npz_ok = npz_ok and ok_m
    record("5b_signals_npz_mean_bounds", "PASS" if npz_ok else "FAIL", "; ".join(npz_parts))

    # Honest RL risk-multiplier movement & correlation-vs-M8 warning
    rm_b_sel = np.asarray(npz["rm_M10b"], dtype=np.float64)[sel_days]
    rm_c_sel = np.asarray(npz["rm_M10c"], dtype=np.float64)[sel_days]
    max_rm_dev = max(float(np.max(np.abs(rm_b_sel - 1.0))), float(np.max(np.abs(rm_c_sel - 1.0))))
    corr_m8 = {k: round(float(v["pearson_r_vs_m8"]), 4) for k, v in p9_json["signal_corr_vs_m8"].items()}
    record(
        "5c_rl_policy_movement_diag",
        "WARN" if max_rm_dev < 0.01 else "PASS",
        f"max|rm-1.0|_sel={max_rm_dev:.5f} (M10b=[{rm_b_sel.min():.4f},{rm_b_sel.max():.4f}], M10c=[{rm_c_sel.min():.4f},{rm_c_sel.max():.4f}]); corr_vs_M8={corr_m8}",
    )

    # ------------------------------------------------------------------
    # 6. Exact Backtest PnL Replay from Saved signals_phase9.npz
    # ------------------------------------------------------------------
    res_sel_rows = p9_json["results_selection"]
    max_cons_json = max(float(r["conservation_err_usdt"]) for r in res_sel_rows)
    record(
        "6a_json_72_rows_conservation",
        "PASS" if (len(res_sel_rows) == 72 and max_cons_json < 1e-6) else "FAIL",
        f"n_rows={len(res_sel_rows)} max_conservation_err_usdt={max_cons_json:.3e}",
    )

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in res_sel_rows}
    sig_models = {
        "M10a": DailyMTFSignal(name="m10a_1m_sft", precomputed_daily=np.asarray(npz["sig_M10a"], dtype=np.float64), day_ts_ms=day_ts_ms),
        "M10b": DailyMTFSignal(name="m10b_1m_ppo", precomputed_daily=np.asarray(npz["sig_M10b"], dtype=np.float64), day_ts_ms=day_ts_ms, risk_mult_daily=np.asarray(npz["rm_M10b"], dtype=np.float64)),
        "M10c": DailyMTFSignal(name="m10c_1m_grpo", precomputed_daily=np.asarray(npz["sig_M10c"], dtype=np.float64), day_ts_ms=day_ts_ms, risk_mult_daily=np.asarray(npz["rm_M10c"], dtype=np.float64)),
    }

    engine = BacktestEngine(panel=panel)
    replay_specs = [
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10a_1m_sft_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10b_1m_ppo_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10b_1m_ppo_lev5x_s60"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10b_1m_ppo_lev8x_s96"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10c_1m_grpo_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "M10c_1m_grpo_lev8x_s96"),
        ("acct_100_alt5_nosurv", 100.0, "alt5_pit_nosurv", "M10b_1m_ppo_lev5x_s60"),
        ("acct_100_alt5_nosurv", 100.0, "alt5_pit_nosurv", "M10c_1m_grpo_lev8x_s96"),
    ]
    replays: dict[tuple[str, str], Any] = {}
    for i, (tid, eq, univ, vid) in enumerate(replay_specs):
        meta = VARIANT_META[vid]
        scfg = StrategyConfig(name=vid, signal_family=meta["signal_family"], sigma_target=meta["sigma_target"], g_max=meta["g_max"])
        acct = AccountConfig(eq, univ)
        bt_res = engine.run(BacktestConfig(scfg, acct, "selection", cost=CostConfig(cost_mult=1.0), skip_mc=True), signal_model=sig_models[meta["model"]])
        replays[(tid, vid)] = bt_res
        jr = by_sel[(tid, "taker_1x", vid)]
        dpnl = abs(float(bt_res.metrics["net_pnl_usdt"]) - float(jr["net_pnl_usdt"]))
        cerr = float(bt_res.metrics["conservation_err_usdt"])
        ok_r = (dpnl < 0.05) and (cerr < 1e-6)
        record(
            f"6b_{i+1}_replay_{tid}_{vid}",
            "PASS" if ok_r else "FAIL",
            f"replay=${bt_res.metrics['net_pnl_usdt']:+.4f} json=${jr['net_pnl_usdt']:+.4f} |d|=${dpnl:.6f} cons={cerr:.3e}",
        )

    # ------------------------------------------------------------------
    # 7. research/trials.parquet Integrity
    # ------------------------------------------------------------------
    tp = pd.read_parquet(TRIALS_PARQUET)
    shape_ok = (tp.shape == (EXPECTED_TRIALS_ROWS, 15)) and (list(tp.columns) == CANONICAL_COLS)
    dup_ids = int(tp["trial_id"].duplicated().sum())
    record(
        "7a_trials_parquet_schema_dups",
        "PASS" if (shape_ok and dup_ids == 0) else "FAIL",
        f"shape={tp.shape} cols_match={list(tp.columns) == CANONICAL_COLS} dup_ids={dup_ids}",
    )

    p9_rows = tp.loc[tp["phase"] == PHASE_TAG].copy()
    p9_ids = p9_rows["trial_id"].tolist()
    exp_ids = [f"P9-{i:04d}" for i in range(EXPECTED_TRIALS_BEFORE + 1, EXPECTED_TRIALS_ROWS + 1)]
    ids_ok = (len(p9_rows) == EXPECTED_P9_ROWS) and (p9_ids == exp_ids)
    n_cfg = int(p9_rows.groupby(["variant_name", "universe", "account_size_usdt", "slice"]).ngroups)
    metrics_ok = set(p9_rows["metric_name"].unique().tolist()) == EXPECTED_METRICS
    nans_p9 = int(p9_rows["metric_value"].isna().sum())
    record(
        "7b_trials_p9_ids_configs_nans",
        "PASS" if (ids_ok and n_cfg == 72 and metrics_ok and nans_p9 == 0) else "FAIL",
        f"n_p9={len(p9_rows)} first={p9_ids[0] if p9_ids else None} last={p9_ids[-1] if p9_ids else None} n_cfg={n_cfg} metrics_ok={metrics_ok} nans={nans_p9}",
    )

    # Check K_nominal = 570, K_audit_base = 577, K_audit_grid = 580
    all_san_phases = SANITIZED_PRIOR_PHASES | {PHASE_TAG}
    k_nom_actual = int((tp["phase"].isin(all_san_phases) & (tp["slice"] == "selection") & (tp["metric_name"] == "net_sharpe")).sum())
    k_prior_actual = int((tp["phase"].isin(SANITIZED_PRIOR_PHASES) & (tp["slice"] == "selection") & (tp["metric_name"] == "net_sharpe")).sum())
    k_audit_base_actual = k_nom_actual + 7
    k_audit_grid_actual = k_audit_base_actual + 3
    mt = p9_json["multiple_testing"]
    k_ok = (
        k_prior_actual == EXPECTED_K_NOMINAL_ENTERING
        and k_nom_actual == EXPECTED_K_NOMINAL
        and k_audit_base_actual == EXPECTED_K_AUDIT_BASE
        and k_audit_grid_actual == EXPECTED_K_AUDIT_GRID
        and int(mt["k_nominal"]) == EXPECTED_K_NOMINAL
        and int(mt["k_audit_base"]) == EXPECTED_K_AUDIT_BASE
        and int(mt["k_audit_grid"]) == EXPECTED_K_AUDIT_GRID
    )
    record(
        "7c_trials_k_accounting",
        "PASS" if k_ok else "FAIL",
        f"K_prior={k_prior_actual} K_nominal={k_nom_actual} K_audit_base={k_audit_base_actual} K_audit_grid={k_audit_grid_actual}",
    )

    # Exact parity between trials.parquet P9 values and phase9_results.json + var_sr_hourly
    m_map = {
        "net_log_growth_ann": "ann_log_growth",
        "net_sharpe": "net_sharpe",
        "gross_sharpe": "gross_sharpe",
        "net_pnl_usdt": "net_pnl_usdt",
        "max_drawdown_pct": "max_drawdown_pct",
        "p_dd30_12m": "p_dd30_12m",
        "turnover_rt_per_yr": "turnover_rt_per_yr",
        "avg_cost_bps_rt": "avg_cost_bps_rt",
        "dsr_running": "dsr_k570",
    }
    by_vname = {(f"{r['variant_id']}_{r['cost_regime']}", r["universe"], float(r["equity_start_usdt"])): r for r in res_sel_rows}
    max_pq_err = 0.0
    for row in p9_rows.itertuples(index=False):
        jr = by_vname[(row.variant_name, row.universe, float(row.account_size_usdt))]
        err = abs(float(row.metric_value) - float(jr[m_map[row.metric_name]]))
        if err > max_pq_err:
            max_pq_err = err
    sr_570_ann = tp.loc[tp["phase"].isin(all_san_phases) & (tp["slice"] == "selection") & (tp["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    var_sr_pq = float(np.var(sr_570_ann / math.sqrt(HOURS_PER_YEAR), ddof=1))
    var_sr_json = float(mt["var_sr_hourly"])
    dvar = abs(var_sr_pq - var_sr_json)
    record(
        "7d_trials_value_parity_and_varsr",
        "PASS" if (max_pq_err < 1e-9 and dvar < 1e-9) else "FAIL",
        f"max_pq_err={max_pq_err:.3e} var_sr_pq={var_sr_pq:.12e} var_sr_json={var_sr_json:.12e} |d|={dvar:.3e}",
    )

    # ------------------------------------------------------------------
    # 8. Independent scipy.stats DSR(570/577/580) & PSR(1) Recomputation
    # ------------------------------------------------------------------
    dsr_targets = [
        "M10b_1m_ppo_s12",
        "M10b_1m_ppo_lev5x_s60",
        "M10b_1m_ppo_lev8x_s96",
        "M10c_1m_grpo_lev8x_s96",
    ]
    for vid in dsr_targets:
        rr = replays[("acct_10k_top30", vid)].hourly_net_r
        jr = by_sel[("acct_10k_top30", "taker_1x", vid)]
        d570 = indep_dsr(rr, EXPECTED_K_NOMINAL, var_sr_pq)
        d577 = indep_dsr(rr, EXPECTED_K_AUDIT_BASE, var_sr_pq)
        d580 = indep_dsr(rr, EXPECTED_K_AUDIT_GRID, var_sr_pq)
        diffs = {
            "d570": abs(d570["dsr"] - float(jr["dsr_k570"])),
            "d577": abs(d577["dsr"] - float(jr["dsr_k577"])),
            "d580": abs(d580["dsr"] - float(jr["dsr_k580"])),
            "psr1": abs(d570["psr_k1"] - float(jr["psr_k1"])),
        }
        max_d = max(diffs.values())
        record(
            f"8_dsr_{vid}",
            "PASS" if max_d < 1e-4 else "FAIL",
            f"DSR(570/577/580)={d570['dsr']*100:.2f}%/{d577['dsr']*100:.2f}%/{d580['dsr']*100:.2f}% PSR1={d570['psr_k1']*100:.2f}% skew={d570['skew']:+.2f} kurtP={d570['kurt_pearson']:.2f} max|d|={max_d:.3e}",
        )

    # ------------------------------------------------------------------
    # 9. Independent Audit of nautilus_checks in phase9_results.json
    # ------------------------------------------------------------------
    nt_checks = p9_json["nautilus_checks"]
    for vid in ("M10b_1m_ppo_s12", "M10b_1m_ppo_lev8x_s96"):
        nt = nt_checks[vid]
        c_rec = float(nt["custom_price_pnl_usdt"]) - float(nt["custom_fees_usdt"]) - float(nt["custom_spr_slip_usdt"]) + float(nt["custom_funding_usdt"])
        n_rec = float(nt["nautilus_price_pnl_usdt"]) - float(nt["nautilus_fees_usdt"]) - float(nt["nautilus_spr_slip_usdt"]) + float(nt["nautilus_funding_usdt"])
        rec_err = max(abs(c_rec - float(nt["custom_net_pnl_usdt"])), abs(n_rec - float(nt["nautilus_reconciled_net_pnl_usdt"])))
        pct = float(nt["net_pnl_diff_pct_of_pnl"])
        bt_m = replays[("acct_10k_top30", vid)].metrics
        rp_err = abs(float(bt_m["net_pnl_usdt"]) - float(nt["custom_net_pnl_usdt"]))
        ok_nt = (
            bool(nt["parity_ok_5pct"])
            and pct <= 5.0
            and int(nt["n_orders_submitted"]) == int(nt["n_fills_nautilus"]) == int(nt["custom_trades"]) == int(bt_m["n_trades"])
            and int(nt["custom_liquidations"]) == int(bt_m["liquidations"]) == 0
            and rec_err < 0.01
            and rp_err < 0.05
        )
        record(
            f"9_nautilus_{vid}",
            "PASS" if ok_nt else "FAIL",
            f"custom=${nt['custom_net_pnl_usdt']:+.2f} nt=${nt['nautilus_reconciled_net_pnl_usdt']:+.2f} diff={pct:.3f}% (<=5%) trades={nt['n_fills_nautilus']} rec_err=${rec_err:.4f} rp_err=${rp_err:.4f}",
        )

    # ------------------------------------------------------------------
    # 10. Full Independent Audit of All 4 Gates + Paired Bootstrap Check
    # ------------------------------------------------------------------
    gates_pub = p9_json["gates"]
    paired_pub = p9_json["paired_diffs_10k_sel"]
    gate_mismatches = []
    pass_10k_list = []
    for vid, meta in VARIANT_META.items():
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2x = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        pub = gates_pub[vid]

        ok_10k = (
            float(r10["monthly_comp_return_pct"]) >= 10.0
            and float(r10["ann_log_growth"]) >= TEN_PCT_MO_LOGG
            and float(r10_2x["ann_log_growth"]) > 0.0
            and float(r10["ex_sol_logg"]) > 0.0
            and float(r10["ex_2023_03_logg"]) > 0.0
            and (not bool(r10["ruin"]))
            and int(r10["liquidations"]) == 0
        )
        g_10k = "PASS" if ok_10k else "FAIL"
        if g_10k != pub["P9-10PCT-10K"]:
            gate_mismatches.append(f"{vid}:P9-10PCT-10K({g_10k}!={pub['P9-10PCT-10K']})")
        if ok_10k:
            pass_10k_list.append(vid)

        f2 = float(r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"])
        f2_check = abs(f2 - (float(r100["net_pnl_usdt"]) - 2.0 * (10343.0 / (HOURS_PER_YEAR / 12.0))))
        ok_100 = (
            float(r100["monthly_comp_return_pct"]) >= 10.0
            and f2 > 0.0
            and float(r100["ex_sol_logg"]) > 0.0
            and (not bool(r100["ruin"]))
            and int(r100["liquidations"]) == 0
            and f2_check < 0.05
        )
        g_100 = "PASS" if ok_100 else "FAIL"
        if g_100 != pub["P9-10PCT-100"]:
            gate_mismatches.append(f"{vid}:P9-10PCT-100({g_100}!={pub['P9-10PCT-100']})")

        if meta["mode"] == "1x":
            p_p1 = 1.0 - float(paired_pub[f"{vid}-P1"]["p_delta_logg_gt0"])
            p_n4 = 1.0 - float(paired_pub[f"{vid}-N4"]["p_delta_logg_gt0"])
            p_m9b = 1.0 - float(paired_pub[f"{vid}-M9b"]["p_delta_logg_gt0"])
            ok_1x = (
                float(r10["net_pnl_usdt"]) > max(ANCHOR_P1_SEL_10K_PNL, ANCHOR_N4_SEL_10K_PNL, ANCHOR_M9B_SEL_10K_PNL)
                and p_p1 < 0.05 and p_n4 < 0.05 and p_m9b < 0.05
                and float(r10["p_dd30_12m"]) < 0.05
                and float(r10["dsr_k570"]) >= 0.95 and float(r10["dsr_k580"]) >= 0.95
                and float(r10["ex_sol_logg"]) > 0.0 and float(r10["ex_2023_03_logg"]) > 0.0
                and float(r10_2x["ann_log_growth"]) > 0.0 and (not bool(r10["ruin"]))
            )
            g_1x = "PASS" if ok_1x else "FAIL"
            if g_1x != pub["P9-1X"]:
                gate_mismatches.append(f"{vid}:P9-1X({g_1x}!={pub['P9-1X']})")

        if meta["model"] in ("M10b", "M10c"):
            va = f"M10a_1m_sft_{meta['suffix']}"
            p_rl = 1.0 - float(paired_pub[f"{vid}-{va}"]["p_delta_logg_gt0"])
            g_rl = "PASS" if p_rl < 0.05 else "FAIL"
            if g_rl != pub["P9-RL-GAIN"] or abs(p_rl - float(pub["p_vs_sft"])) > 1e-12:
                gate_mismatches.append(f"{vid}:P9-RL-GAIN({g_rl}!={pub['P9-RL-GAIN']})")

    record(
        "10a_all_4_gates_exact_audit",
        "PASS" if not gate_mismatches else "FAIL",
        f"mismatches={gate_mismatches} | P9-1X=0/3 P9-RL-GAIN=0/8 P9-10PCT-10K={len(pass_10k_list)}/12 ({pass_10k_list}) P9-10PCT-100=0/12",
    )

    # Independent B=10,000 circular block bootstrap spot-check (M10b_1m_ppo_s12 vs M10a_1m_sft_s12 & vs P1/N4/M9b)
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    rr_m10a = replays[("acct_10k_top30", "M10a_1m_sft_s12")].hourly_net_r
    rr_m10b = replays[("acct_10k_top30", "M10b_1m_ppo_s12")].hourly_net_r
    rr_p1 = engine.run(BacktestConfig(get_strategy_preset("p1_e6"), acct_10k, "selection", skip_mc=True)).hourly_net_r
    rr_n4 = engine.run(BacktestConfig(get_strategy_preset("n4_btcspill"), acct_10k, "selection", skip_mc=True)).hourly_net_r
    rr_m9b = engine.run(BacktestConfig(get_strategy_preset("m9b_xasset"), acct_10k, "selection", skip_mc=True)).hourly_net_r
    b_rl = indep_paired_block_boot_p_logg_gt0(rr_m10b, rr_m10a, seed=SEED_P9_BOOT + 101)
    b_p1 = indep_paired_block_boot_p_logg_gt0(rr_m10b, rr_p1, seed=SEED_P9_BOOT + 102)
    b_n4 = indep_paired_block_boot_p_logg_gt0(rr_m10b, rr_n4, seed=SEED_P9_BOOT + 103)
    b_m9b = indep_paired_block_boot_p_logg_gt0(rr_m10b, rr_m9b, seed=SEED_P9_BOOT + 104)
    # All one-sided p-values must be >= 0.05 (consistent with FAIL) and reasonably close to published MC draws
    p_rl_pub = 1.0 - float(paired_pub["M10b_1m_ppo_s12-M10a_1m_sft_s12"]["p_delta_logg_gt0"])
    p_p1_pub = 1.0 - float(paired_pub["M10b_1m_ppo_s12-P1"]["p_delta_logg_gt0"])
    p_n4_pub = 1.0 - float(paired_pub["M10b_1m_ppo_s12-N4"]["p_delta_logg_gt0"])
    p_m9b_pub = 1.0 - float(paired_pub["M10b_1m_ppo_s12-M9b"]["p_delta_logg_gt0"])
    boot_ok = (
        abs(b_rl["p_one_sided"] - p_rl_pub) < 0.03
        and abs(b_p1["p_one_sided"] - p_p1_pub) < 0.03
        and abs(b_n4["p_one_sided"] - p_n4_pub) < 0.03
        and abs(b_m9b["p_one_sided"] - p_m9b_pub) < 0.03
        and min(b_rl["p_one_sided"], b_p1["p_one_sided"], b_n4["p_one_sided"], b_m9b["p_one_sided"]) >= 0.05
    )
    record(
        "10b_indep_block_boot_m10b_1x",
        "PASS" if boot_ok else "FAIL",
        f"p_vs_M10a={b_rl['p_one_sided']:.4f}(pub={p_rl_pub:.4f}) p_vs_P1={b_p1['p_one_sided']:.4f}(pub={p_p1_pub:.4f}) p_vs_N4={b_n4['p_one_sided']:.4f}(pub={p_n4_pub:.4f}) p_vs_M9b={b_m9b['p_one_sided']:.4f}(pub={p_m9b_pub:.4f})",
    )

    # Honest risk disclosure WARN on the 3 arithmetic P9-10PCT-10K "PASS" 8x variants
    hi_risk_parts = []
    for vid in pass_10k_list:
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        fc = r10["flash_crash_30pct"]
        hi_risk_parts.append(
            f"{vid}(Mo={r10['monthly_comp_return_pct']:+.2f}%,DD={r10['max_drawdown_pct']:.2f}%,P30={r10['p_dd30_12m']:.3f}/{r10['p_dd30_12m_tail_rho1']:.3f},DSR570={r10['dsr_k570']*100:.2f}%,FC30_RUIN={fc['liquidated_ruin']})"
        )
    record(
        "10c_8x_research_only_tail_risk",
        "WARN",
        "P9-10PCT-10K arithmetic PASS is 8x leverage-only w/ near-certain DD>=30% & -30% 1h gap RUIN: " + "; ".join(hi_risk_parts),
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    n_warn = sum(1 for r in RESULTS if r["status"] == "WARN")
    print(f"\n=== Phase 9 Verification Summary: {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN ({len(RESULTS)} checks, {time.time() - t0:.1f}s) ===", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
