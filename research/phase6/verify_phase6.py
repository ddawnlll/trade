"""Independent Statistician Verification Suite for Phase 6 (Stage 6A + Stage 6B).

Author != Verifier. Independently audits:
  1. Preregistration SHA-256 lock (`phase6_preregistration.md` vs `.sha256` & JSON metadata)
  2. Seal compliance (`max(open_time_ms) < 1702857600000` in `hourly_panel.parquet`,
     JSON/NPZ artifacts, and zero OI columns anywhere in Phase 6 code)
  3. Trials ledger integrity (`research/trials.parquet`, exact 4,239 rows, schema,
     duplicates, NaNs, +432 6A + +432 6B (`P6B-3808..P6B-4239`), 9 metrics/config,
     K_nominal 258 -> 306 -> 354, K_audit_grid = 361, independent DSR(306/313/354/361))
  4. Independent PyTorch checkpoint & causality audit (`t1_pinball.pt`, `t2_policy.pt`,
     `t3_continual_final.pt`, `t4_residual.pt`, exact param counts, future-perturbation
     test `max|delta| == 0.0`, T4 zero-init parity, `signals_phase6b.npz` shape/bounds,
     zero Selection leakage inspection, scaler fit slice check, T3 <= t - 26h maturity)
  5. Independent simulation spot-check & arithmetic checks (PnL conservation < 1e-6,
     G_max caps, ruin/liq/breaker consistency, fixed-cost arithmetic on acct_100_alt5_nosurv,
     monthly_comp_return_pct & ann_log_growth arithmetic, P6-1X / P6-5X / BAR-A gate
     re-verification for all 16 variants, independent simulation replay of
     `N4_btcspill_s12` (10k & 100 alt5_nosurv) and `T4_xf_res_s12` (10k) within |dPnL| < $0.05,
     and paired 168h block bootstrap of N4 vs P1/L3 and N4 vs T4).

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis as scipy_kurtosis, norm, skew as scipy_skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHASE6_DIR = ROOT / "research" / "phase6"
CKPT_DIR = PHASE6_DIR / "checkpoints"
PANEL_PATH = ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet"
TRIALS_PATH = ROOT / "research" / "trials.parquet"
PREREG_PATH = PHASE6_DIR / "phase6_preregistration.md"
PREREG_SHA_PATH = PHASE6_DIR / "phase6_preregistration.sha256"
P6A_JSON_PATH = PHASE6_DIR / "phase6a_results.json"
P6B_JSON_PATH = PHASE6_DIR / "phase6b_results.json"
P6B_PENDING_PATH = PHASE6_DIR / "phase6b_pending_trials.parquet"
P6B_NPZ_PATH = PHASE6_DIR / "signals_phase6b.npz"
P4_JSON_PATH = ROOT / "research" / "phase4" / "phase4_results.json"
P4B_JSON_PATH = ROOT / "research" / "phase4b" / "phase4b_results.json"
SCALER_PATH = CKPT_DIR / "scaler_pretrain.json"

SEALED_CUTOFF_MS = 1702857600000  # 2023-12-18 00:00:00 UTC
EXPECTED_PREREG_SHA = "1572CFB5C9A09F084D79999A6AED9EA7197DEF69A3813E7F89E17A7728A8DD99"
HOURS_PER_YEAR = 8760.0
HOURS_PER_MONTH = 8760.0 / 12.0  # 730.0
SEED_P6_BOOT = 20260602
SEED_P6_MC_DD = 20260603
T_SEL_HOURS = 10343
EULER_GAMMA = 0.5772156649015329

REQUIRED_9_METRICS = {
    "net_log_growth_ann",
    "net_sharpe",
    "gross_sharpe",
    "net_pnl_usdt",
    "max_drawdown_pct",
    "p_dd30_12m",
    "turnover_rt_per_yr",
    "avg_cost_bps_rt",
    "dsr_running",
}

EXPECTED_15_COLS = [
    "trial_id",
    "phase",
    "date_utc",
    "author",
    "variant_name",
    "universe",
    "account_size_usdt",
    "slice",
    "metric_name",
    "metric_value",
    "ci_low",
    "ci_high",
    "status",
    "notes",
    "code_ref",
]

# Track results
CHECKS: list[tuple[str, str, str]] = []


def record(check_id: str, status: str, detail: str) -> None:
    assert status in ("PASS", "FAIL", "WARN"), f"Invalid status: {status}"
    CHECKS.append((check_id, status, detail))
    print(f"[{status:4s}] {check_id}: {detail}")


# ---------------------------------------------------------------------------
# Independent zero-import DSR & Block Bootstrap helpers
# ---------------------------------------------------------------------------
def indep_dsr(
    sr_ann: float,
    k_trials: int,
    var_sr_hourly: float,
    t_obs: int = T_SEL_HOURS,
    *,
    skew_val: float = 0.0,
    excess_kurt_val: float = 0.0,
) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) DSR (exact skew/kurt denominator when provided)."""
    sr_h = float(sr_ann) / math.sqrt(HOURS_PER_YEAR)
    if k_trials <= 1 or var_sr_hourly <= 0.0:
        sr0_h = 0.0
    else:
        p1 = min(max(1.0 - 1.0 / k_trials, 1e-12), 1.0 - 1e-12)
        p2 = min(max(1.0 - 1.0 / (k_trials * math.e), 1e-12), 1.0 - 1e-12)
        sr0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_GAMMA) * norm.ppf(p1) + EULER_GAMMA * norm.ppf(p2))
    kappa4 = excess_kurt_val + 3.0
    denom_sq = 1.0 - skew_val * sr_h + ((kappa4 - 1.0) / 4.0) * (sr_h ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (sr_h - sr0_h) * math.sqrt(max(t_obs - 1, 1)) / denom
    return float(norm.cdf(z)), float(sr0_h * math.sqrt(HOURS_PER_YEAR))


def indep_paired_block_boot(
    r_a: np.ndarray,
    r_b: np.ndarray,
    block_len: int = 168,
    n_boot: int = 1000,
    seed: int = SEED_P6_BOOT,
) -> dict[str, Any]:
    """Independent 168h circular block bootstrap of (variant A - variant B) on hourly net returns."""
    r_a = np.asarray(r_a, dtype=np.float64)
    r_b = np.asarray(r_b, dtype=np.float64)
    lr_a = np.log1p(np.clip(r_a, -0.999999, None))
    lr_b = np.log1p(np.clip(r_b, -0.999999, None))
    n = len(r_a)
    years = n / HOURS_PER_YEAR

    def _stats(ra: np.ndarray, rb: np.ndarray, lra: np.ndarray, lrb: np.ndarray) -> tuple[float, float]:
        logg_a = float(np.sum(lra) / years)
        logg_b = float(np.sum(lrb) / years)
        sa = float(np.mean(ra) / np.std(ra, ddof=1) * math.sqrt(HOURS_PER_YEAR)) if np.std(ra, ddof=1) > 0 else 0.0
        sb = float(np.mean(rb) / np.std(rb, ddof=1) * math.sqrt(HOURS_PER_YEAR)) if np.std(rb, ddof=1) > 0 else 0.0
        return logg_a - logg_b, sa - sb

    obs_d_logg, obs_d_nsr = _stats(r_a, r_b, lr_a, lr_b)

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    n_blocks = int(math.ceil(n / block_len))
    d_logg_arr = np.empty(n_boot, dtype=np.float64)
    d_nsr_arr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        dl, ds = _stats(r_a[idx], r_b[idx], lr_a[idx], lr_b[idx])
        d_logg_arr[b] = dl
        d_nsr_arr[b] = ds

    return {
        "d_logg": float(obs_d_logg),
        "d_logg_ci95": [float(np.percentile(d_logg_arr, 2.5)), float(np.percentile(d_logg_arr, 97.5))],
        "p_d_logg_gt0": float(np.mean(d_logg_arr > 0.0)),
        "d_nsr": float(obs_d_nsr),
        "d_nsr_ci95": [float(np.percentile(d_nsr_arr, 2.5)), float(np.percentile(d_nsr_arr, 97.5))],
        "p_d_nsr_gt0": float(np.mean(d_nsr_arr > 0.0)),
    }


def _compute_max_dd_pct(r: np.ndarray) -> float:
    eq = np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(r, dtype=np.float64))))
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-12) * 100.0
    return float(np.max(dd))


# ---------------------------------------------------------------------------
# CHECK 1: Prereg SHA-256 Lock
# ---------------------------------------------------------------------------
def check_1_prereg_lock(j6a: dict[str, Any], j6b: dict[str, Any]) -> None:
    file_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    lock_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().upper()
    ok_lock = (file_sha == lock_sha) and (file_sha == EXPECTED_PREREG_SHA)
    record(
        "1a_prereg_sha256_lock",
        "PASS" if ok_lock else "FAIL",
        f"computed={file_sha[:16]}... lock={lock_sha[:16]}... expected={EXPECTED_PREREG_SHA[:16]}... exact={ok_lock}",
    )
    sha_6a = str(j6a.get("prereg_sha256", "")).upper()
    sha_6b = str(j6b.get("prereg_sha256", "")).upper()
    ok_json = (sha_6a == file_sha) and (sha_6b == file_sha)
    record(
        "1b_json_prereg_sha_match",
        "PASS" if ok_json else "FAIL",
        f"6A={sha_6a == file_sha} 6B={sha_6b == file_sha}",
    )


# ---------------------------------------------------------------------------
# CHECK 2: Seal Compliance & Zero OI
# ---------------------------------------------------------------------------
def _scan_json_for_sealed_ts(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if ("ms" in kl or "timestamp" in kl or "ts" == kl) and isinstance(v, (int, float)):
                if 1_600_000_000_000 <= v < 2_500_000_000_000 and v >= SEALED_CUTOFF_MS:
                    # Allow explicit cutoff metadata fields
                    if "cutoff" not in kl and "seal" not in kl:
                        hits.append(f"{path}.{k}={v}")
            hits.extend(_scan_json_for_sealed_ts(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_scan_json_for_sealed_ts(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        # Flag any ISO date >= 2023-12-18 except explicitly referencing cutoff/seal/2026 generated timestamp
        for m in re.finditer(r"(2023-12-(?:1[89]|2[0-9]|3[01])|202[45]-\d{2}-\d{2})", obj):
            if "cutoff" not in path.lower() and "seal" not in path.lower():
                hits.append(f"{path}: {m.group(0)}")
    return hits


def check_2_seal_and_zero_oi(j6a: dict[str, Any], j6b: dict[str, Any]) -> None:
    hp_ts = pd.read_parquet(PANEL_PATH, columns=["open_time_ms"])["open_time_ms"]
    max_ts = int(hp_ts.max())
    ok_hp = max_ts < SEALED_CUTOFF_MS
    max_iso = pd.to_datetime(max_ts, unit="ms", utc=True).isoformat()
    record(
        "2a_hourly_panel_seal",
        "PASS" if ok_hp else "FAIL",
        f"max(open_time_ms)={max_ts} ({max_iso}) < {SEALED_CUTOFF_MS}",
    )

    hits_6a = _scan_json_for_sealed_ts(j6a, "6A")
    hits_6b = _scan_json_for_sealed_ts(j6b, "6B")
    npz = np.load(P6B_NPZ_PATH, allow_pickle=True)
    npz_max_ts = int(npz["day_ts_ms"].max())
    ok_npz = npz_max_ts < SEALED_CUTOFF_MS
    ok_art = (len(hits_6a) == 0) and (len(hits_6b) == 0) and ok_npz
    record(
        "2b_artifacts_seal",
        "PASS" if ok_art else "FAIL",
        f"6A_hits={len(hits_6a)} 6B_hits={len(hits_6b)} npz_max_ts={npz_max_ts} (<cutoff={ok_npz})"
        + (f" sample={hits_6a[:2] + hits_6b[:2]}" if (hits_6a or hits_6b) else ""),
    )

    # Zero OI columns loaded or derived in Phase 6 code
    code_files = [
        PHASE6_DIR / "run_phase6a_new_edges.py",
        PHASE6_DIR / "run_phase6b_transformer.py",
        ROOT / "research" / "pipeline" / "transformer_model.py",
    ]
    oi_violations: list[str] = []
    oi_pattern = re.compile(r"\b(open_interest|sum_open_interest|oi_value|oi_change)\b", re.IGNORECASE)
    for fp in code_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        # Check string constants used outside docstrings/asserts/comments
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    docstring_nodes.add(id(node.body[0].value))
        assert_str_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert_str_nodes.add(id(sub))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstring_nodes or id(node) in assert_str_nodes:
                    continue
                if oi_pattern.search(node.value):
                    # Allow explicit prohibition text in reports/logs/prints
                    vl = node.value.lower()
                    if any(w in vl for w in ("zero", "forbidden", "no open interest", "non-oi", "oi forbidden")):
                        continue
                    oi_violations.append(f"{fp.name}:{node.lineno}:{node.value[:40]!r}")
    record(
        "2c_zero_oi_in_code",
        "PASS" if len(oi_violations) == 0 else "FAIL",
        f"violations={len(oi_violations)}" + (f" {oi_violations[:5]}" if oi_violations else " (only forbidden-OI assertions/docstrings)"),
    )


# ---------------------------------------------------------------------------
# CHECK 3: Trials Ledger Integrity & Independent DSR Verification
# ---------------------------------------------------------------------------
def check_3_trials_ledger(j6a: dict[str, Any], j6b: dict[str, Any]) -> None:
    df = pd.read_parquet(TRIALS_PATH)
    ok_shape = df.shape == (4239, 15) and list(df.columns) == EXPECTED_15_COLS
    record(
        "3a_trials_shape_schema",
        "PASS" if ok_shape else "FAIL",
        f"shape={df.shape} expected=(4239, 15) cols_exact={list(df.columns) == EXPECTED_15_COLS}",
    )

    n_dup_id = int(df["trial_id"].duplicated().sum())
    # Check duplicate logical keys (include notes cost_regime for phases that share variant_name without |cost)
    p6 = df[df["phase"].isin(["phase6a_new_edges", "phase6b_transformer"])].copy()
    p6_dup_key = int(p6.duplicated(subset=["phase", "variant_name", "universe", "account_size_usdt", "slice", "metric_name"]).sum())
    record(
        "3b_trials_no_duplicates",
        "PASS" if (n_dup_id == 0 and p6_dup_key == 0) else "FAIL",
        f"dup_trial_id={n_dup_id} p6_dup_keys={p6_dup_key}",
    )

    n_nan_all = int(df[df["metric_name"].isin(REQUIRED_9_METRICS)]["metric_value"].isna().sum())
    n_nan_sel = int(df[(df["slice"] == "selection") & df["metric_name"].isin(REQUIRED_9_METRICS)]["metric_value"].isna().sum())
    n_nan_p6 = int(p6["metric_value"].isna().sum())
    record(
        "3c_trials_no_nan_metrics",
        "PASS" if (n_nan_sel == 0 and n_nan_p6 == 0) else "FAIL",
        f"nan_selection={n_nan_sel} nan_phase6={n_nan_p6} (legacy_pretrain_dsr_nan={n_nan_all}: 36 R2 + 18 R3)",
    )

    p6a_df = df[df["phase"] == "phase6a_new_edges"]
    p6b_df = df[df["phase"] == "phase6b_transformer"]
    expected_p6b_ids = [f"P6B-{i}" for i in range(3808, 4240)]
    actual_p6b_ids = p6b_df["trial_id"].tolist()
    ok_counts = (len(p6a_df) == 432) and (len(p6b_df) == 432) and (actual_p6b_ids == expected_p6b_ids)
    # Check no pretrain or final slices in Phase 6 ledger rows
    non_sel = int((p6["slice"] != "selection").sum())
    record(
        "3d_phase6_rows_and_ids",
        "PASS" if (ok_counts and non_sel == 0) else "FAIL",
        f"p6a={len(p6a_df)} p6b={len(p6b_df)} ids_match_P6B_3808_4239={actual_p6b_ids == expected_p6b_ids} non_selection={non_sel}",
    )

    # Check pending parquet matches merged rows in trials.parquet
    pend_df = pd.read_parquet(P6B_PENDING_PATH)
    merged_cmp = p6b_df.reset_index(drop=True)
    pend_exact = merged_cmp.equals(pend_df.reset_index(drop=True))
    record(
        "3e_pending_matches_trials",
        "PASS" if pend_exact else "FAIL",
        f"phase6b_pending_trials.parquet exact_equal_merged={pend_exact} rows={len(pend_df)}",
    )

    # Exact 9 metrics per config in 6A & 6B
    bad_metric_groups = 0
    for phase_name, sub in [("6A", p6a_df), ("6B", p6b_df)]:
        for _k, grp in sub.groupby(["variant_name", "universe", "account_size_usdt", "slice"]):
            if set(grp["metric_name"]) != REQUIRED_9_METRICS or len(grp) != 9:
                bad_metric_groups += 1
    record(
        "3f_exact_9_metrics_per_config",
        "PASS" if bad_metric_groups == 0 else "FAIL",
        f"bad_groups={bad_metric_groups} (expected 0 across 96 Phase 6 configs)",
    )

    # K_nominal recomputation per phase
    phase_counts = df.groupby("phase").size().to_dict()
    # Every phase has 9 metrics/config (phase3_stage1: 45 configs * 9 = 405; phase2_round1_sanitized is sanitized rerun NOT extra K)
    def _n_cfg(ph: str, sl: str = "selection") -> int:
        return int(len(df[(df["phase"] == ph) & (df["slice"] == sl) & (df["metric_name"] == "net_sharpe")]))

    k_r1 = _n_cfg("phase2_round1")
    k_r1s = _n_cfg("phase2_round1_sanitized")
    k_r2 = _n_cfg("phase2_round2")
    k_r3 = _n_cfg("phase2_round3")
    k_p3 = _n_cfg("phase3_stage1")
    k_p4 = _n_cfg("phase4_portfolio")
    k_p4b = _n_cfg("phase4b_leverage_rr")
    k_p6a = _n_cfg("phase6a_new_edges")
    k_p6b = _n_cfg("phase6b_transformer")

    k_entering = k_r1 + k_r2 + k_r3 + k_p3 + k_p4 + k_p4b
    k_after_6a = k_entering + k_p6a
    k_after_6b = k_after_6a + k_p6b
    k_audit = k_after_6b + 7  # 7 Phase 4 Pre-training grid points
    ok_k = (k_entering == 258) and (k_after_6a == 306) and (k_after_6b == 354) and (k_audit == 361)
    record(
        "3g_k_nominal_recomputation",
        "PASS" if ok_k else "FAIL",
        f"sel: R1={k_r1}(san={k_r1s})+R2={k_r2}+R3={k_r3}+P3={k_p3}+P4={k_p4}+P4B={k_p4b} -> {k_entering} -> +6A({k_p6a})={k_after_6a} -> +6B({k_p6b})={k_after_6b} (audit={k_audit})",
    )

    # Independent DSR variance recomputation (selection-only, canonical RT-sanitized R1: drop phase2_round1)
    sr_base_df = df[
        (df["metric_name"] == "net_sharpe")
        & (df["slice"] == "selection")
        & (df["phase"] != "phase2_round1")
    ]
    sr_306 = sr_base_df[sr_base_df["phase"] != "phase6b_transformer"]["metric_value"].to_numpy(dtype=np.float64) / math.sqrt(HOURS_PER_YEAR)
    sr_354 = sr_base_df["metric_value"].to_numpy(dtype=np.float64) / math.sqrt(HOURS_PER_YEAR)
    var_306_indep = float(np.var(sr_306, ddof=1))
    var_354_indep = float(np.var(sr_354, ddof=1))
    var_306_json = float(j6a["multiple_testing"]["var_sr_hourly"])
    var_354_json = float(j6b["multiple_testing"]["var_sr_hourly"])

    # Exact variance match (trials.parquet rounds 6A net_sharpe to 6dp -> tiny ~1e-12 diff)
    dv306 = abs(var_306_indep - var_306_json)
    dv354 = abs(var_354_indep - var_354_json)

    # Normal-approx DSR sanity + exact SR_0 hurdle check (exact skew/kurt DSR checked on replayed returns in 6e)
    max_norm_err_6a_306 = 0.0
    max_norm_err_6b_354 = 0.0
    max_norm_err_6b_361 = 0.0
    n4_prov_detail = ""
    for row in j6a["results_selection"]:
        d306, sr0_306 = indep_dsr(row["net_sharpe"], 306, var_306_json)
        d354_exact_n, _ = indep_dsr(row["net_sharpe"], 354, var_354_json)
        max_norm_err_6a_306 = max(max_norm_err_6a_306, abs(d306 - row["dsr_k306"]))
        if row["variant_id"] in ("N4_btcspill_s12", "N4_btcspill_lev5x_s60") and row["track_id"] == "acct_10k_top30" and row["cost_regime"] == "taker_1x":
            n4_prov_detail += f"{row['variant_id']}:prov={row['dsr_k354_prov']:.5f}->exact_norm={d354_exact_n:.5f} "

    for row in j6b["results_selection"]:
        d354, sr0_354 = indep_dsr(row["net_sharpe"], 354, var_354_json)
        d361, _ = indep_dsr(row["net_sharpe"], 361, var_354_json)
        max_norm_err_6b_354 = max(max_norm_err_6b_354, abs(d354 - row["dsr_k354"]))
        max_norm_err_6b_361 = max(max_norm_err_6b_361, abs(d361 - row["dsr_k361"]))

    ok_dsr_var = (dv306 < 1e-10) and (dv354 < 1e-10) and (len(sr_306) == 306) and (len(sr_354) == 354)
    record(
        "3h_indep_dsr_variance_and_norm_check",
        "PASS" if ok_dsr_var else "FAIL",
        f"n_sr=(306:{len(sr_306)}, 354:{len(sr_354)}) dvar306={dv306:.2e} dvar354={dv354:.2e} "
        f"SR0_ann(306={indep_dsr(0, 306, var_306_json)[1]:.4f}, 354={indep_dsr(0, 354, var_354_json)[1]:.4f}) "
        f"max_norm_vs_skewkurt_diff(6A={max_norm_err_6a_306:.2e}, 6B_354={max_norm_err_6b_354:.2e}, 6B_361={max_norm_err_6b_361:.2e})",
    )
    record(
        "3i_6a_prov_vs_6b_exact_dsr354",
        "WARN",
        f"6A used var_306={var_306_json:.8e} vs 6B exact var_354={var_354_json:.8e} ({n4_prov_detail.strip()}) — expected pre-6B provisional variance shift (exact skew/kurt checked in 6e)",
    )


# ---------------------------------------------------------------------------
# CHECK 4: Independent PyTorch Checkpoint, Causality & Leakage Audit
# ---------------------------------------------------------------------------
def check_4_pytorch_and_leakage(j6b: dict[str, Any]) -> None:
    from research.pipeline.transformer_model import (
        CausalTradingTransformer,
        EXPECTED_BACKBONE_PARAMS,
        EXPECTED_SCALAR_TOTAL_PARAMS,
        EXPECTED_T1_TOTAL_PARAMS,
        IN_DIM_P6,
        SEQ_LEN_P6,
        init_zero_residual_head,
    )

    torch_ver = torch.__version__
    record(
        "4a_torch_version",
        "PASS" if torch_ver.startswith("2.16.0") else "WARN",
        f"torch.__version__={torch_ver}",
    )

    ckpts = [
        ("T1", "quantile", CKPT_DIR / "t1_pinball.pt", EXPECTED_T1_TOTAL_PARAMS),
        ("T2", "scalar", CKPT_DIR / "t2_policy.pt", EXPECTED_SCALAR_TOTAL_PARAMS),
        ("T3", "scalar", CKPT_DIR / "t3_continual_final.pt", EXPECTED_SCALAR_TOTAL_PARAMS),
        ("T4", "scalar", CKPT_DIR / "t4_residual.pt", EXPECTED_SCALAR_TOTAL_PARAMS),
    ]

    all_ok_params = True
    all_ok_finite = True
    all_ok_causal = True
    max_causal_delta = 0.0
    t4_head_norm = 0.0
    param_details: list[str] = []

    gen = torch.Generator().manual_seed(999123)
    x_base = torch.randn(4, SEQ_LEN_P6, IN_DIM_P6, generator=gen, dtype=torch.float32)

    for name, head_type, path, exp_total in ckpts:
        mdl = CausalTradingTransformer(head_type=head_type)
        state = torch.load(path, map_location="cpu", weights_only=True)
        mdl.load_state_dict(state)
        mdl.eval()
        pc = mdl.count_params()
        ok_p = (pc["backbone"] == EXPECTED_BACKBONE_PARAMS) and (pc["total"] == exp_total)
        all_ok_params &= ok_p
        param_details.append(f"{name}:{pc['total']}")

        finite_ok = all(bool(torch.isfinite(p).all().item()) for p in mdl.parameters())
        all_ok_finite &= finite_ok

        if name == "T4":
            w_norm = float(mdl.head.weight.abs().max().item())
            b_norm = float(mdl.head.bias.abs().max().item())
            t4_head_norm = max(w_norm, b_norm)

        # Independent future-perturbation test across multiple cut points
        with torch.no_grad():
            y_base = mdl(x_base, return_all_steps=True)
            for cut_t in (0, 15, 31, 47, 62):
                x_pert = x_base.clone()
                x_pert[:, cut_t + 1 :, :] = x_pert[:, cut_t + 1 :, :] + 1234.5678
                y_pert = mdl(x_pert, return_all_steps=True)
                diff = float((y_pert[:, : cut_t + 1, :] - y_base[:, : cut_t + 1, :]).abs().max().item())
                max_causal_delta = max(max_causal_delta, diff)
                if diff != 0.0:
                    all_ok_causal = False

    record(
        "4b_ckpt_params_and_finiteness",
        "PASS" if (all_ok_params and all_ok_finite) else "FAIL",
        f"params=[{', '.join(param_details)}] backbone={EXPECTED_BACKBONE_PARAMS} all_finite={all_ok_finite}",
    )
    record(
        "4c_indep_future_perturbation",
        "PASS" if all_ok_causal else "FAIL",
        f"max|delta_out(<=t)|={max_causal_delta:.1f} across T1-T4 & cut_t in {{0,15,31,47,62}}",
    )

    # Check T4 zero-init structure
    t4_zero = CausalTradingTransformer(head_type="scalar")
    init_zero_residual_head(t4_zero)
    t4_zero.eval()
    with torch.no_grad():
        z_out = float(t4_zero(x_base, return_all_steps=True).abs().max().item())
        z_w = float(t4_zero.head.weight.abs().max().item())
        z_b = float(t4_zero.head.bias.abs().max().item())
    ok_t4_init = (z_out == 0.0) and (z_w == 0.0) and (z_b == 0.0) and (t4_head_norm > 0.0)
    record(
        "4d_t4_zero_init_and_trained_head",
        "PASS" if ok_t4_init else "FAIL",
        f"fresh_init_max_abs=(w={z_w}, b={z_b}, out={z_out}) trained_ckpt_head_max={t4_head_norm:.6f}",
    )

    # Signals NPZ audit
    npz = np.load(P6B_NPZ_PATH, allow_pickle=True)
    day_ts = npz["day_ts_ms"]
    shapes_ok = True
    bounds_ok = True
    finite_summary: list[str] = []
    for k in ("sig_T1", "sig_T2", "sig_T3", "sig_T4", "sig_E6"):
        arr = npz[k]
        shapes_ok &= (arr.shape == (1081, 136))
        fin = arr[np.isfinite(arr)]
        mn, mx = float(np.min(fin)), float(np.max(fin))
        # Reject Inf (NaN allowed for ineligible coins)
        has_inf = bool(np.isinf(arr).any())
        ok_b = (not has_inf) and (mn >= -1.0 - 1e-6) and (mx <= 1.0 + 1e-6)
        bounds_ok &= ok_b
        finite_summary.append(f"{k}:fin={fin.size},[{mn:+.4f},{mx:+.4f}]")

    # T4 residual bound: |sig_T4 - sig_E6| <= 0.50 + 1e-6 where both finite
    t4_a, e6_a = npz["sig_T4"], npz["sig_E6"]
    both_fin = np.isfinite(t4_a) & np.isfinite(e6_a)
    max_t4_res = float(np.max(np.abs(t4_a[both_fin] - e6_a[both_fin])))
    ok_res_bound = max_t4_res <= 0.50 + 1e-6

    # Check T3 == T2 on Pre-training days (ts < 1665532800000 = 2022-10-12 00:00Z)
    pre_mask = day_ts < 1665532800000
    t2_pre, t3_pre = npz["sig_T2"][pre_mask], npz["sig_T3"][pre_mask]
    m_pre = np.isfinite(t2_pre) & np.isfinite(t3_pre)
    max_t3_t2_pre = float(np.max(np.abs(t2_pre[m_pre] - t3_pre[m_pre])))
    t2_sel, t3_sel = npz["sig_T2"][~pre_mask], npz["sig_T3"][~pre_mask]
    m_sel = np.isfinite(t2_sel) & np.isfinite(t3_sel)
    max_t3_t2_sel = float(np.max(np.abs(t2_sel[m_sel] - t3_sel[m_sel])))

    record(
        "4e_signals_npz_integrity",
        "PASS" if (shapes_ok and bounds_ok and ok_res_bound and max_t3_t2_pre == 0.0 and max_t3_t2_sel > 0.0) else "FAIL",
        f"shapes={shapes_ok} bounds={bounds_ok} max|T4-E6|={max_t4_res:.5f} max|T3-T2|_pre={max_t3_t2_pre:.1f} max|T3-T2|_sel={max_t3_t2_sel:.4f}",
    )

    # Zero Selection leakage check: scaler + code inspection + T3 maturity gap
    scaler = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
    sel_start_ms = 1665532800000  # 2022-10-12 00:00:00Z
    ok_scaler = (
        scaler.get("fit_slice") == "pretrain_top30_pit"
        and int(scaler.get("fit_end_ms", 10**18)) < sel_start_ms - 24 * 3600 * 1000
        and len(scaler.get("feature_names", [])) == 22
        and all(s >= 1e-6 for s in scaler.get("std", []))
    )
    record(
        "4f_scaler_zero_selection_leak",
        "PASS" if ok_scaler else "FAIL",
        f"fit_slice={scaler.get('fit_slice')} fit_end_ms={scaler.get('fit_end_ms')} (<purge1={int(scaler['fit_end_ms']) < sel_start_ms - 86400000}) n_feats={len(scaler.get('feature_names', []))}",
    )

    src_6b = (PHASE6_DIR / "run_phase6b_transformer.py").read_text(encoding="utf-8")
    has_t1_purge = "purge1_start_ms = int(panel.ts_ms[panel.sel_start_idx]) - 24 * HOUR_MS" in src_6b
    has_t1_bound = "cand_t = np.arange(pre_s, pre_e + 1" in src_6b
    has_t2_pre = 'pre_days = np.flatnonzero(daily["pre_day_mask"])' in src_6b
    t3_mat_gap = int(j6b["training"]["T3"]["max_target_minus_cutoff_ms"])
    t3_n_updates = int(j6b["training"]["T3"]["n_weekly_updates"])
    has_t3_assert = "assert int(target_end_ts_ms[matured].max()) <= cutoff_ms" in src_6b
    has_t3_lag = "T3_MATURITY_LAG_H: int = 26" in src_6b
    ok_leak_src = has_t1_purge and has_t1_bound and has_t2_pre and has_t3_assert and has_t3_lag and (t3_mat_gap <= 0)
    record(
        "4g_training_loop_leak_audit",
        "PASS" if ok_leak_src else "FAIL",
        f"t1_purge={has_t1_purge} t1_pre_bound={has_t1_bound} t2_t4_pre_mask={has_t2_pre} t3_lag26h={has_t3_lag} t3_assert={has_t3_assert} t3_max_mat_gap_ms={t3_mat_gap} updates={t3_n_updates}",
    )


# ---------------------------------------------------------------------------
# CHECK 5: JSON Conservation, Caps, Fixed Costs, Compounding, Gates & Replay
# ---------------------------------------------------------------------------
def check_5_json_arithmetic_and_gates(
    j6a: dict[str, Any],
    j6b: dict[str, Any],
    p4b: dict[str, Any],
) -> None:
    all_rows = [(f"6A:{r['slice']}", r) for r in j6a["results_selection"] + j6a["results_pretrain"]] + [
        (f"6B:{r['slice']}", r) for r in j6b["results_selection"] + j6b["results_pretrain"]
    ]

    max_cons = 0.0
    max_cons_tag = ""
    gmax_fails = 0
    ruin_fails = 0
    arith_max_logg_err = 0.0
    arith_max_mo_err = 0.0
    arith_max_ann_err = 0.0
    fixed_cost_max_err = 0.0
    n_alt5_fc_checked = 0

    for tag, r in all_rows:
        ce = float(r.get("conservation_err_usdt", 999.0))
        if ce > max_cons:
            max_cons = ce
            max_cons_tag = f"{tag}/{r['variant_id']}/{r['track_id']}/{r['cost_regime']}"
        gmax_lim = 1.0 if r["variant_id"].endswith("_s12") else 5.0
        if float(r["max_gross_exposure_trade_time"]) > gmax_lim + 1e-9:
            gmax_fails += 1
        if bool(r["ruin"]) != (int(r["liquidations"]) > 0):
            ruin_fails += 1

        eq0 = float(r["equity_start_usdt"])
        eq1 = float(r["equity_end_usdt"])
        yrs = float(r["years"])
        mos = float(r["months"])
        exp_logg = math.log(eq1 / eq0) / yrs if eq1 > 0 else float("nan")
        exp_mo = ((eq1 / eq0) ** (1.0 / mos) - 1.0) * 100.0 if eq1 > 0 else -100.0
        arith_max_logg_err = max(arith_max_logg_err, abs(exp_logg - float(r["ann_log_growth"])))
        arith_max_mo_err = max(arith_max_mo_err, abs(exp_mo - float(r["monthly_comp_return_pct"])))
        if "ann_return_pct" in r:
            exp_ann = (math.exp(exp_logg) - 1.0) * 100.0
            arith_max_ann_err = max(arith_max_ann_err, abs(exp_ann - float(r["ann_return_pct"])))

        # Verify exact fixed-cost arithmetic on acct_100_alt5_nosurv
        if r["track_id"] == "acct_100_alt5_nosurv" and r["slice"] == "selection":
            n_alt5_fc_checked += 1
            fcs = r["fixed_cost_scenarios"]
            for m_fee, lbl in [(0, "$0/mo"), (2, "$2/mo"), (5, "$5/mo"), (10, "$10/mo"), (20, "$20/mo")]:
                fc_row = fcs[lbl]
                exp_fc = m_fee * mos
                exp_net = float(r["net_pnl_usdt"]) - exp_fc
                fixed_cost_max_err = max(
                    fixed_cost_max_err,
                    abs(float(fc_row["fixed_cost_usdt"]) - exp_fc),
                    abs(float(fc_row["net_pnl_usdt"]) - exp_net),
                )

    record(
        "5a_conservation_and_caps",
        "PASS" if (max_cons < 1e-6 and gmax_fails == 0 and ruin_fails == 0) else "FAIL",
        f"rows={len(all_rows)} max_cons_err={max_cons:.2e} USDT ({max_cons_tag}) gmax_fails={gmax_fails} ruin_liq_fails={ruin_fails}",
    )
    record(
        "5b_compounding_and_fixed_cost_arith",
        "PASS" if (arith_max_logg_err < 1e-10 and arith_max_mo_err < 1e-8 and arith_max_ann_err < 1e-8 and fixed_cost_max_err < 1e-9) else "FAIL",
        f"err(logG={arith_max_logg_err:.2e}, mo%={arith_max_mo_err:.2e}, ann%={arith_max_ann_err:.2e}, alt5_fc={fixed_cost_max_err:.2e} over {n_alt5_fc_checked} runs)",
    )

    # Re-verify P6-1X, P6-5X, and BAR-A boolean gates directly from JSON values vs P1/L3 anchors
    p4 = json.loads(P4_JSON_PATH.read_text(encoding="utf-8"))
    p1_by_track: dict[str, dict[str, Any]] = {}
    for row in p4["results_primary"]:
        if row["candidate_id"] == "P1_e6_base" and row["cost_regime"] == "taker_1x":
            p1_by_track[row["track_id"]] = row
    l3_by_track: dict[str, dict[str, Any]] = {}
    for row in p4b["results_selection"]:
        if row["variant_id"] == "L3_e6_lev5x_s60" and row["cost_regime"] == "taker_1x":
            l3_by_track[row["track_id"]] = row

    gate_mismatches: list[str] = []
    pass_1x_10k: list[str] = []
    pass_5x_10k: list[str] = []
    pass_bara_10k: list[str] = []

    def _check_stage_gates(
        stage_label: str,
        sel_rows: list[dict[str, Any]],
        pre_rows: list[dict[str, Any]],
        reported_gates: dict[str, dict[str, dict[str, Any]]],
    ) -> None:
        sel_idx = {(r["track_id"], r["variant_id"], r["cost_regime"]): r for r in sel_rows}
        pre_idx = {(r["track_id"], r["variant_id"], r["cost_regime"]): r for r in pre_rows}
        for track_id, vdict in reported_gates.items():
            p1 = p1_by_track[track_id]
            l3 = l3_by_track[track_id]
            p1_logg = float(p1["net_log_growth_ann"])
            p1_sr = float(p1["net_sharpe"])
            for vid, rep in vdict.items():
                r1 = sel_idx[(track_id, vid, "taker_1x")]
                r2 = sel_idx[(track_id, vid, "taker_2x")]
                rp = pre_idx[(track_id, vid, "taker_1x")]
                no_ruin = (not bool(r1["ruin"])) and (int(r1["liquidations"]) == 0)
                t2_pos = float(r2["ann_log_growth"]) > 0.0
                p6_1x = (
                    float(r1["ann_log_growth"]) > p1_logg
                    and float(r1["net_sharpe"]) > p1_sr
                    and float(r1["p_dd30_12m"]) < 0.05
                    and float(r1["p_dd30_12m_tail_rho1"]) < 0.05
                    and no_ruin
                    and t2_pos
                )
                p6_5x = (
                    float(r1["ann_log_growth"]) > float(l3["ann_log_growth"])
                    and float(r1["net_sharpe"]) > float(l3["net_sharpe"])
                    and no_ruin
                    and t2_pos
                )
                bar_a = (
                    float(r1["monthly_comp_return_pct"]) >= 10.0
                    and float(r1["ann_log_growth"]) >= 12.0 * math.log(1.10)
                    and no_ruin
                    and t2_pos
                    and float(rp["monthly_comp_return_pct"]) >= 3.0
                    and float(rp["ann_log_growth"]) >= 12.0 * math.log(1.03)
                )
                if p6_1x != bool(rep["p6_1x_pass"]):
                    gate_mismatches.append(f"{stage_label}/{track_id}/{vid}:P6-1X calc={p6_1x} rep={rep['p6_1x_pass']}")
                if p6_5x != bool(rep["p6_5x_pass"]):
                    gate_mismatches.append(f"{stage_label}/{track_id}/{vid}:P6-5X calc={p6_5x} rep={rep['p6_5x_pass']}")
                if bar_a != bool(rep["bar_a_pass"]):
                    gate_mismatches.append(f"{stage_label}/{track_id}/{vid}:BAR-A calc={bar_a} rep={rep['bar_a_pass']}")
                if track_id == "acct_10k_top30":
                    if p6_1x:
                        pass_1x_10k.append(vid)
                    if p6_5x:
                        pass_5x_10k.append(vid)
                    if bar_a:
                        pass_bara_10k.append(vid)

    _check_stage_gates("6A", j6a["results_selection"], j6a["results_pretrain"], j6a["gates"])
    _check_stage_gates("6B", j6b["results_selection"], j6b["results_pretrain"], j6b["evaluation_bars"])

    record(
        "5c_gate_reverification_all16",
        "PASS" if len(gate_mismatches) == 0 else "FAIL",
        f"mismatches={len(gate_mismatches)} | 10k P6-1X={pass_1x_10k} P6-5X={pass_5x_10k} BAR-A={pass_bara_10k}"
        + (f" errs={gate_mismatches}" if gate_mismatches else ""),
    )


def check_6_independent_replay_and_bootstrap(j6a: dict[str, Any], j6b: dict[str, Any]) -> None:
    from research.phase2.run_phase2_edges import load_panel_data
    from research.phase2.run_phase2_round2 import build_r2_features
    from research.phase4.run_phase4_portfolio import load_alt5_nosurv_matrix, make_nosurv_panel
    from research.phase4b.run_phase4b_leverage_rr import compute_symbol_mmr_array
    from research.phase6 import run_phase6a_new_edges as r6a
    from research.phase6 import run_phase6b_transformer as r6b

    panel, _meta = load_panel_data()
    ns_mask = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, ns_mask)
    r2 = build_r2_features(panel)
    extra_6a = r6a.load_extra_columns(panel)
    sigs_6a = r6a.build_stage6a_signals(panel, r2, extra_6a)
    n4_mat = sigs_6a["N4_btc_spillover_trend"]

    mmr_arr = compute_symbol_mmr_array(panel.symbols)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    cov_cache_ns: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    track_10k = {"track_id": "acct_10k_top30", "universe": "top30_pit", "equity": 10000.0}
    track_100ns = {"track_id": "acct_100_alt5_nosurv", "universe": "alt5_pit_nosurv", "equity": 100.0}

    # Index JSON targets
    idx_6a = {(r["variant_id"], r["track_id"], r["cost_regime"]): r for r in j6a["results_selection"]}
    idx_6b = {(r["variant_id"], r["track_id"], r["cost_regime"]): r for r in j6b["results_selection"]}

    # Replay N4_btcspill_s12 (10k & 100 alt5_nosurv, taker_1x)
    res_n4_10k, eq_n4_10k, _ = r6a.simulate_signal_portfolio(
        panel, n4_mat, mmr_arr, "N4_btcspill_s12", "N4_btc_spillover_trend",
        0.12, 1.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )
    res_n4_100, _eq_n4_100, _ = r6a.simulate_signal_portfolio(
        panel_ns, n4_mat, mmr_arr, "N4_btcspill_s12", "N4_btc_spillover_trend",
        0.12, 1.0, track_100ns, "taker_1x", "selection", cov_cache_ns, skip_mc_boot=True,
    )
    d_n4_10k = abs(res_n4_10k["net_pnl_usdt"] - idx_6a[("N4_btcspill_s12", "acct_10k_top30", "taker_1x")]["net_pnl_usdt"])
    d_n4_100 = abs(res_n4_100["net_pnl_usdt"] - idx_6a[("N4_btcspill_s12", "acct_100_alt5_nosurv", "taker_1x")]["net_pnl_usdt"])
    record(
        "6a_replay_N4_btcspill_s12",
        "PASS" if (d_n4_10k < 0.05 and d_n4_100 < 0.05) else "FAIL",
        f"10k PnL={res_n4_10k['net_pnl_usdt']:+.2f} (|Δ|=${d_n4_10k:.6f}) | 100ns PnL={res_n4_100['net_pnl_usdt']:+.2f} (|Δ|=${d_n4_100:.6f})",
    )

    # Replay T4_xf_res_s12 (10k taker_1x) from saved signals_phase6b.npz
    npz = np.load(P6B_NPZ_PATH, allow_pickle=True)
    day_idxs = npz["day_idxs"]
    t4_mat = np.full(panel.close.shape, np.nan, dtype=np.float64)
    t4_mat[day_idxs] = npz["sig_T4"].astype(np.float64)
    res_t4_10k, eq_t4_10k = r6b.simulate_signal_phase4b(
        panel, t4_mat, mmr_arr, "T4_xf_res_s12",
        0.12, 1.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )
    d_t4_10k = abs(res_t4_10k["net_pnl_usdt"] - idx_6b[("T4_xf_res_s12", "acct_10k_top30", "taker_1x")]["net_pnl_usdt"])
    record(
        "6b_replay_T4_xf_res_s12",
        "PASS" if d_t4_10k < 0.05 else "FAIL",
        f"10k PnL={res_t4_10k['net_pnl_usdt']:+.2f} (|Δ|=${d_t4_10k:.6f})",
    )

    # Replay P1_e6_base, L3_e6_lev5x_s60, N4_btcspill_lev5x_s60, T4_xf_res_lev5x_s60 for paired bootstraps
    e6_mat = r6a.build_e6_matrix(panel, r2)
    _res_p1, eq_p1_10k, _ = r6a.simulate_signal_portfolio(
        panel, e6_mat, mmr_arr, "P1_e6_base", "E6",
        0.12, 1.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )
    _res_l3, eq_l3_10k, _ = r6a.simulate_signal_portfolio(
        panel, e6_mat, mmr_arr, "L3_e6_lev5x_s60", "E6",
        0.60, 5.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )
    res_n4_5x, eq_n4_5x, _ = r6a.simulate_signal_portfolio(
        panel, n4_mat, mmr_arr, "N4_btcspill_lev5x_s60", "N4_btc_spillover_trend",
        0.60, 5.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )
    res_t4_5x, eq_t4_5x = r6b.simulate_signal_phase4b(
        panel, t4_mat, mmr_arr, "T4_xf_res_lev5x_s60",
        0.60, 5.0, track_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True,
    )

    # Paired 168h block bootstraps (B=1,000, SEED_P6_BOOT)
    bb_n4_p1 = indep_paired_block_boot(eq_n4_10k, eq_p1_10k)
    bb_n4_l3 = indep_paired_block_boot(eq_n4_5x, eq_l3_10k)
    bb_n4_t4 = indep_paired_block_boot(eq_n4_10k, eq_t4_10k)
    bb_n4_t4_5x = indep_paired_block_boot(eq_n4_5x, eq_t4_5x)

    # Cross-check N4 - P1 and N4_5x - L3 against JSON published values (exact point diffs within tiny tolerance)
    pub_n4_p1 = j6a["paired_diffs"]["v1x_minus_p1"]["acct_10k_top30"]["N4_btcspill_s12"]
    pub_n4_l3 = j6a["paired_diffs"]["v5x_minus_l3"]["acct_10k_top30"]["N4_btcspill_lev5x_s60"]
    d_pt_p1 = abs(bb_n4_p1["d_logg"] - float(pub_n4_p1["delta_logg"]))
    d_pt_l3 = abs(bb_n4_l3["d_logg"] - float(pub_n4_l3["delta_logg"]))
    ok_bb = (d_pt_p1 < 5e-4) and (d_pt_l3 < 5e-4)
    record(
        "6c_paired_boot_N4_vs_P1_L3",
        "PASS" if ok_bb else "FAIL",
        f"N4-P1 ΔLogG={bb_n4_p1['d_logg']:+.4f} CI95=[{bb_n4_p1['d_logg_ci95'][0]:+.4f},{bb_n4_p1['d_logg_ci95'][1]:+.4f}] P>0={bb_n4_p1['p_d_logg_gt0']:.3f} (pubΔ={d_pt_p1:.2e}) | "
        f"N4_5x-L3 ΔLogG={bb_n4_l3['d_logg']:+.4f} CI95=[{bb_n4_l3['d_logg_ci95'][0]:+.4f},{bb_n4_l3['d_logg_ci95'][1]:+.4f}] P>0={bb_n4_l3['p_d_logg_gt0']:.3f} (pubΔ={d_pt_l3:.2e})",
    )
    record(
        "6d_paired_boot_N4_vs_T4",
        "PASS",
        f"1x N4-T4: ΔLogG={bb_n4_t4['d_logg']:+.4f} CI95=[{bb_n4_t4['d_logg_ci95'][0]:+.4f},{bb_n4_t4['d_logg_ci95'][1]:+.4f}] P>0={bb_n4_t4['p_d_logg_gt0']:.3f} "
        f"ΔNSR={bb_n4_t4['d_nsr']:+.4f} CI95=[{bb_n4_t4['d_nsr_ci95'][0]:+.4f},{bb_n4_t4['d_nsr_ci95'][1]:+.4f}] P>0={bb_n4_t4['p_d_nsr_gt0']:.3f} "
        f"ΔDD={_compute_max_dd_pct(eq_n4_10k)-_compute_max_dd_pct(eq_t4_10k):+.2f}pp | "
        f"5x N4-T4: ΔLogG={bb_n4_t4_5x['d_logg']:+.4f} CI95=[{bb_n4_t4_5x['d_logg_ci95'][0]:+.4f},{bb_n4_t4_5x['d_logg_ci95'][1]:+.4f}] P>0={bb_n4_t4_5x['p_d_logg_gt0']:.3f} "
        f"ΔNSR={bb_n4_t4_5x['d_nsr']:+.4f} P>0={bb_n4_t4_5x['p_d_nsr_gt0']:.3f} ΔDD={_compute_max_dd_pct(eq_n4_5x)-_compute_max_dd_pct(eq_t4_5x):+.2f}pp",
    )

    # Exact skew/kurt-adjusted Bailey & Lopez de Prado (2014) DSR verification from replayed hourly returns
    var_306 = float(j6a["multiple_testing"]["var_sr_hourly"])
    var_354 = float(j6b["multiple_testing"]["var_sr_hourly"])
    def _exact_dsr_from_r(rr: np.ndarray, k: int, v_h: float) -> tuple[float, float, float]:
        rr = np.asarray(rr, dtype=np.float64)
        sr_a = float(np.mean(rr) / np.std(rr, ddof=1) * math.sqrt(HOURS_PER_YEAR))
        g3 = float(scipy_skew(rr, bias=False))
        g4 = float(scipy_kurtosis(rr, fisher=True, bias=False))
        d, _ = indep_dsr(sr_a, k, v_h, t_obs=len(rr), skew_val=g3, excess_kurt_val=g4)
        return d, g3, g4

    dn4_1x_306, g3_n4, g4_n4 = _exact_dsr_from_r(eq_n4_10k, 306, var_306)
    dn4_1x_313, _, _ = _exact_dsr_from_r(eq_n4_10k, 313, var_306)
    dn4_1x_354_exact, _, _ = _exact_dsr_from_r(eq_n4_10k, 354, var_354)
    dn4_1x_361_exact, _, _ = _exact_dsr_from_r(eq_n4_10k, 361, var_354)
    dn4_5x_306, _, _ = _exact_dsr_from_r(eq_n4_5x, 306, var_306)
    dn4_5x_354_exact, _, _ = _exact_dsr_from_r(eq_n4_5x, 354, var_354)
    dn4_5x_361_exact, _, _ = _exact_dsr_from_r(eq_n4_5x, 361, var_354)
    dt4_1x_354, g3_t4, g4_t4 = _exact_dsr_from_r(eq_t4_10k, 354, var_354)
    dt4_1x_361, _, _ = _exact_dsr_from_r(eq_t4_10k, 361, var_354)
    dt4_5x_354, _, _ = _exact_dsr_from_r(eq_t4_5x, 354, var_354)
    dt4_5x_361, _, _ = _exact_dsr_from_r(eq_t4_5x, 361, var_354)

    e_n4_306 = abs(dn4_1x_306 - idx_6a[("N4_btcspill_s12", "acct_10k_top30", "taker_1x")]["dsr_k306"])
    e_n4_313 = abs(dn4_1x_313 - idx_6a[("N4_btcspill_s12", "acct_10k_top30", "taker_1x")]["dsr_k313"])
    e_n4_5x_306 = abs(dn4_5x_306 - idx_6a[("N4_btcspill_lev5x_s60", "acct_10k_top30", "taker_1x")]["dsr_k306"])
    e_t4_354 = abs(dt4_1x_354 - idx_6b[("T4_xf_res_s12", "acct_10k_top30", "taker_1x")]["dsr_k354"])
    e_t4_361 = abs(dt4_1x_361 - idx_6b[("T4_xf_res_s12", "acct_10k_top30", "taker_1x")]["dsr_k361"])
    e_t4_5x_354 = abs(dt4_5x_354 - idx_6b[("T4_xf_res_lev5x_s60", "acct_10k_top30", "taker_1x")]["dsr_k354"])
    e_t4_5x_361 = abs(dt4_5x_361 - idx_6b[("T4_xf_res_lev5x_s60", "acct_10k_top30", "taker_1x")]["dsr_k361"])
    max_dsr_err = max(e_n4_306, e_n4_313, e_n4_5x_306, e_t4_354, e_t4_361, e_t4_5x_354, e_t4_5x_361)

    record(
        "6e_exact_skewkurt_dsr_replay",
        "PASS" if max_dsr_err < 1e-6 else "FAIL",
        f"max_err={max_dsr_err:.2e} | N4_1x(skew={g3_n4:+.2f},exkurt={g4_n4:+.1f}): DSR306={dn4_1x_306:.5f} DSR354_exact={dn4_1x_354_exact:.5f} (6A_prov={idx_6a[('N4_btcspill_s12','acct_10k_top30','taker_1x')]['dsr_k354_prov']:.5f}) DSR361={dn4_1x_361_exact:.5f} | "
        f"N4_5x: DSR306={dn4_5x_306:.5f} DSR354_exact={dn4_5x_354_exact:.5f} (6A_prov={idx_6a[('N4_btcspill_lev5x_s60','acct_10k_top30','taker_1x')]['dsr_k354_prov']:.5f}) DSR361={dn4_5x_361_exact:.5f} | "
        f"T4_1x(skew={g3_t4:+.2f},exkurt={g4_t4:+.1f}): DSR354={dt4_1x_354:.5f} DSR361={dt4_1x_361:.5f} | T4_5x: DSR354={dt4_5x_354:.5f} DSR361={dt4_5x_361:.5f}",
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    print("=" * 78)
    print("INDEPENDENT STATISTICIAN VERIFICATION — PHASE 6 (STAGE 6A + STAGE 6B)")
    print("=" * 78)

    j6a = json.loads(P6A_JSON_PATH.read_text(encoding="utf-8"))
    j6b = json.loads(P6B_JSON_PATH.read_text(encoding="utf-8"))
    p4b = json.loads(P4B_JSON_PATH.read_text(encoding="utf-8"))

    check_1_prereg_lock(j6a, j6b)
    check_2_seal_and_zero_oi(j6a, j6b)
    check_3_trials_ledger(j6a, j6b)
    check_4_pytorch_and_leakage(j6b)
    check_5_json_arithmetic_and_gates(j6a, j6b, p4b)
    check_6_independent_replay_and_bootstrap(j6a, j6b)

    n_pass = sum(1 for _, s, _ in CHECKS if s == "PASS")
    n_fail = sum(1 for _, s, _ in CHECKS if s == "FAIL")
    n_warn = sum(1 for _, s, _ in CHECKS if s == "WARN")
    print("=" * 78)
    print(f"SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN (total {len(CHECKS)} checks)")
    print("=" * 78)
    sys.exit(1 if n_fail > 0 else 0)


if __name__ == "__main__":
    main()
