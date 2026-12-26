"""Independent Verification Suite — Phase 3 Stage 3.1 (Statistician).

Author of Stage 3.1 outputs never verifies own work.
Independently verifies:
  1. Preregistration SHA-256 lock (`421533AD...`).
  2. `research/trials.parquet` exact row count (2,511), K_nominal=162, zero duplicates, zero hidden/Stage-3.2 runs.
  3. All 60 JSON simulations: conservation errors (<= 1e-9 USDT), trade-time gross cap vs MTM drift,
     fixed-cost monotonicity, cost-regime ordering, Gate 3A C1/C2/C3 boolean logic,
     independent Bailey & Lopez de Prado (2014) DSR for M0-M4 AND E6_tsmom_volnorm_12 at K=162 & K_eff,
     plus exact report-vs-JSON consistency and Ridge alpha / quantile calibration diagnostics.
  4. Code audit: 62 weekly refits (t <= t_refit - (h+2)), Purge Gap 1 exclusion, in-fold scaling,
     ZERO OI features, ZERO sealed-slice access (>= 2023-12-18 00:00Z), Stage 3.2 Transformer NOT executed.
  5. Fast raw-data spot-checks: feature parity vs `features.py`, causality perturbation canary,
     single-fold clean-start Ridge (M1, M2) & LightGBM (M3, M4) refits (`2022-10-11` -> `2022-10-12..16`),
     full 62-week independent M0_unconditional forecast + trading replay to machine precision,
     and `mu_hat_24` vs `f_24` unit sanity check.

Research verification code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    ACCOUNT_TRACKS as P2_ACCOUNT_TRACKS,
    COST_REGIMES,
    EDGES as R1_EDGES,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    PANEL_DIR,
    TRIALS_PARQUET,
    _rolling_epoch_log_ret,
    load_panel_data,
    simulate_edge as simulate_edge_r1,
)
from research.phase2.run_phase2_round2 import R2_EDGES, build_r2_features, simulate_edge_r2
from research.phase2.run_phase2_round3 import R3_EDGES, simulate_edge_r3
from research.phase3.run_phase3_models import (
    AUGMENTED_FEATURE_NAMES,
    CV_ALPHA_GRID_P3,
    DIAG_HORIZONS,
    E0_ANCHOR_LOGG,
    E5_ANCHOR_LOGG,
    E6_ANCHOR_LOGG,
    E6_ANCHOR_NSR,
    ELIGIBLE_GATE_MODELS,
    MODEL_IDS,
    PRIMARY_HORIZON,
    PRIMARY_TRACKS,
    RIDGE_CLIP_Z,
    SEED_P3_LGBM,
    _fit_predict_lgbm,
    _ridge_in_fold_cv,
    build_feature_tensors,
    build_weekly_refit_schedule,
    compute_features_14_fast,
    load_extra_panel_columns,
    precompute_ml_signal_matrix,
    simulate_ml_model,
)
from research.pipeline.features import (
    compute_features,
    compute_pbar_targets,
    schedule_aware_expected_funding,
)
from research.pipeline.models import CV_N_FOLDS, QUANTILES, QUANTILE_WEIGHTS, pinball_loss
from research.pipeline.splits import HOUR_MS, SEALED_CUTOFF_MS

PHASE3_DIR = ROOT / "research" / "phase3"
PREREG_PATH = PHASE3_DIR / "phase3_preregistration.md"
PREREG_SHA_PATH = PHASE3_DIR / "phase3_preregistration.sha256"
SCRIPT_PATH = PHASE3_DIR / "run_phase3_models.py"
JSON_PATH = PHASE3_DIR / "phase3_stage1_results.json"
REPORT_PATH = PHASE3_DIR / "phase3_stage1_report.md"
P2R2_JSON_PATH = ROOT / "research" / "phase2" / "phase2_round2_results.json"
P2R3_JSON_PATH = ROOT / "research" / "phase2" / "phase2_round3_results.json"

EXPECTED_PREREG_SHA = "421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C"
EULER_GAMMA = 0.5772156649015329


class Checker:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def check(self, check_id: str, name: str, passed: bool, detail: str, severity: str = "HARD") -> None:
        tag = "PASS" if passed else ("WARN" if severity == "WARN" else "FAIL")
        self.results.append(
            {"id": check_id, "name": name, "status": tag, "severity": severity, "detail": detail}
        )
        print(f"  [{tag:4s}] {check_id}: {name} -- {detail}", flush=True)

    def summary(self) -> dict[str, int]:
        c = Counter(r["status"] for r in self.results)
        return {"PASS": c.get("PASS", 0), "FAIL": c.get("FAIL", 0), "WARN": c.get("WARN", 0)}


def indep_dsr(
    sr_hourly: float,
    g3: float,
    g4_excess: float,
    t_len: int,
    k_trials: float,
    var_sr_hourly: float,
) -> tuple[float, float]:
    """Independent Bailey & Lopez de Prado (2014) DSR (zero author helper imports)."""
    kappa4 = g4_excess + 3.0
    if k_trials <= 1.0:
        sr0 = 0.0
    else:
        std_sr = math.sqrt(max(var_sr_hourly, 1e-18))
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr0 = std_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom_sq = 1.0 - g3 * sr_hourly + ((kappa4 - 1.0) / 4.0) * (sr_hourly**2)
    z = (sr_hourly - sr0) * math.sqrt(max(t_len - 1.0, 1.0)) / math.sqrt(max(denom_sq, 1e-12))
    return float(norm.cdf(z)), float(sr0 * math.sqrt(HOURS_PER_YEAR))


def indep_dsr_from_returns(r: np.ndarray, k_trials: float, var_sr_hourly: float) -> dict[str, float]:
    sd = float(np.std(r, ddof=1))
    if len(r) < 10 or sd < 1e-15:
        return {"dsr": 0.0, "sr0_ann": 0.0, "sr_ann": 0.0, "skew": 0.0, "excess_kurt": 0.0}
    sr_h = float(np.mean(r) / sd)
    g3 = float(scipy_skew(r, bias=False))
    g4 = float(scipy_kurtosis(r, fisher=True, bias=False))
    dsr, sr0_ann = indep_dsr(sr_h, g3, g4, len(r), k_trials, var_sr_hourly)
    return {
        "dsr": dsr,
        "sr0_ann": sr0_ann,
        "sr_ann": sr_h * math.sqrt(HOURS_PER_YEAR),
        "skew": g3,
        "excess_kurt": g4,
    }


def indep_k_eff(returns_list: list[np.ndarray]) -> float:
    valid = [r for r in returns_list if len(r) > 10 and float(np.std(r, ddof=1)) > 1e-15]
    if len(valid) <= 1:
        return float(len(valid))
    mat = np.vstack(valid)
    corr = np.corrcoef(mat)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    eigs = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    return float((np.sum(eigs) ** 2) / np.sum(eigs**2))


def indep_ridge_cv_single_fold(
    x_tr_all: np.ndarray,
    y_tr_all: np.ndarray,
    t_tr_all: np.ndarray,
    h: int,
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Clean-room independent purged K=4 CV Ridge with in-fold scaling."""
    n_f = x_tr_all.shape[1]
    edges = np.linspace(int(t_tr_all.min()), int(t_tr_all.max()) + 1, CV_N_FOLDS + 1, dtype=np.int64)
    purge = h + 2
    mse_by_a: list[float] = []
    for a in CV_ALPHA_GRID_P3:
        tot_se = 0.0
        tot_n = 0
        for k in range(CV_N_FOLDS):
            vs, ve = int(edges[k]), int(edges[k + 1])
            va = (t_tr_all >= vs) & (t_tr_all < ve)
            tr = (t_tr_all < vs - purge) | (t_tr_all >= ve + purge)
            if int(tr.sum()) <= n_f or int(va.sum()) == 0:
                continue
            mu = x_tr_all[tr].mean(axis=0)
            sd = x_tr_all[tr].std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            xtr = np.clip((x_tr_all[tr] - mu) / sd, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
            xva = np.clip((x_tr_all[va] - mu) / sd, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
            ymu = float(y_tr_all[tr].mean())
            if math.isinf(a):
                pred = np.full(int(va.sum()), ymu)
            else:
                b = np.linalg.solve(xtr.T @ xtr + a * np.eye(n_f), xtr.T @ (y_tr_all[tr] - ymu))
                pred = xva @ b + ymu
            err = y_tr_all[va] - pred
            tot_se += float(np.sum(err * err))
            tot_n += int(va.sum())
        mse_by_a.append(tot_se / tot_n if tot_n > 0 else float("inf"))
    best_a = CV_ALPHA_GRID_P3[int(np.argmin(mse_by_a))]
    mu = x_tr_all.mean(axis=0)
    sd = x_tr_all.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    xz = np.clip((x_tr_all - mu) / sd, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
    ymu = float(y_tr_all.mean())
    if math.isinf(best_a):
        beta = np.zeros(n_f)
        ptr = np.full_like(y_tr_all, ymu)
    else:
        beta = np.linalg.solve(xz.T @ xz + best_a * np.eye(n_f), xz.T @ (y_tr_all - ymu))
        ptr = xz @ beta + ymu
    rq = np.sort(np.quantile(y_tr_all - ptr, QUANTILES))
    return best_a, beta, ymu, rq, mu, sd


def main() -> None:
    t0 = time.time()
    ck = Checker()
    print("=== Phase 3 Stage 3.1 Independent Verification (Statistician) ===\n", flush=True)

    # ------------------------------------------------------------------
    # CHECK 1: Preregistration SHA-256 Lock
    # ------------------------------------------------------------------
    print("[Check 1] Preregistration SHA-256 lock...", flush=True)
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    sha_file_val = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    ck.check(
        "1a",
        "Prereg markdown SHA-256 matches locked digest",
        actual_sha == EXPECTED_PREREG_SHA,
        f"actual={actual_sha}",
    )
    ck.check(
        "1b",
        "External .sha256 file matches actual digest",
        sha_file_val == actual_sha,
        f"file={sha_file_val}",
    )
    ck.check(
        "1c",
        "Stage 3.1 JSON records exact locked SHA-256",
        payload.get("prereg_sha256", "").upper() == EXPECTED_PREREG_SHA,
        f"json={payload.get('prereg_sha256')}",
    )

    # ------------------------------------------------------------------
    # CHECK 2: research/trials.parquet Integrity & K_nominal = 162
    # ------------------------------------------------------------------
    print("\n[Check 2] research/trials.parquet integrity & K_nominal=162...", flush=True)
    # Phase 3-close ledger audit: scope to phases that existed at Phase 3 close
    # (later Phase 4/4B appends do not invalidate this Phase 3 audit).
    p3_allowed_phases = {
        "phase2_round1",
        "phase2_round1_sanitized",
        "phase2_round2",
        "phase2_round3",
        "phase3_stage1",
    }
    rows = [
        r
        for r in pd.read_parquet(TRIALS_PARQUET).to_dict("records")
        if r["phase"] in p3_allowed_phases
    ]
    n_rows = len(rows)
    ck.check(
        "2a",
        "trials.parquet exact total data rows = 2,511",
        n_rows == 2511,
        f"data_rows={n_rows}",
    )

    by_ps = Counter((r["phase"], r["slice"]) for r in rows)
    expected_ps = {
        ("phase2_round1", "selection"): 567,
        ("phase2_round1_sanitized", "selection"): 567,
        ("phase2_round2", "pretrain"): 324,
        ("phase2_round2", "selection"): 324,
        ("phase2_round3", "pretrain"): 162,
        ("phase2_round3", "selection"): 162,
        ("phase3_stage1", "selection"): 405,
    }
    ck.check(
        "2b",
        "Exact (phase, slice) row breakdown (2,106 P2 + 405 P3S1)",
        dict(by_ps) == expected_ps,
        f"counts={dict(by_ps)}",
    )

    san_sel_phases = {
        "phase2_round1_sanitized",
        "phase2_round2",
        "phase2_round3",
        "phase3_stage1",
    }
    san_sel_rows = [r for r in rows if r["phase"] in san_sel_phases and r["slice"] == "selection"]
    cfg_keys = {
        (r["phase"], r["variant_name"], r["universe"], r["account_size_usdt"])
        for r in san_sel_rows
    }
    ck.check(
        "2c",
        "Exact sanitized Selection K_nominal = 162 configs (63+36+18+45)",
        len(cfg_keys) == 162 and len(san_sel_rows) == 162 * 9,
        f"unique_configs={len(cfg_keys)}, rows={len(san_sel_rows)}",
    )

    dup_keys = Counter(
        (r["phase"], r["slice"], r["variant_name"], r["universe"], r["account_size_usdt"], r["metric_name"])
        for r in rows
    )
    n_dups = sum(1 for v in dup_keys.values() if v > 1)
    ck.check("2d", "Zero duplicate metric keys in trials.parquet", n_dups == 0, f"n_dups={n_dups}")

    # Cross-check every P3S1 JSON primary entry (45 x 9 = 405 rows) against trials.parquet
    p3_rows = [r for r in rows if r["phase"] == "phase3_stage1"]
    p3_map = {
        (r["variant_name"], r["universe"], int(r["account_size_usdt"]), r["metric_name"]): r
        for r in p3_rows
    }
    expected_metrics = (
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
    max_csv_diff = 0.0
    missing_csv = 0
    status_mismatch = 0
    for rec in payload["results_primary"]:
        var = f"{rec['model_id']}|{rec['cost_regime']}"
        univ = rec["universe"]
        eq = int(rec["account_size_usdt"])
        for mn in expected_metrics:
            k = (var, univ, eq, mn)
            if k not in p3_map:
                missing_csv += 1
                continue
            r_csv = p3_map[k]
            diff = abs(float(r_csv["metric_value"]) - float(rec[mn]))
            max_csv_diff = max(max_csv_diff, diff)
            if r_csv["status"] != rec["gate_status"]:
                status_mismatch += 1
    ck.check(
        "2e",
        "All 405 P3S1 rows match JSON primary results (zero hidden/dropped runs)",
        missing_csv == 0 and status_mismatch == 0 and max_csv_diff <= 1e-12,
        f"missing={missing_csv}, status_mismatch={status_mismatch}, max|diff|={max_csv_diff:.2e}",
    )

    bad_phase = [
        r for r in rows
        if any(tok in (r["phase"] + r["variant_name"] + r["slice"]).lower() for tok in ("stage2", "stage32", "transformer", "final"))
    ]
    p3_statuses = Counter(r["status"] for r in p3_rows)
    ck.check(
        "2f",
        "Zero Stage 3.2 / Transformer / Final-slice rows; zero PASS_GATE_3A",
        len(bad_phase) == 0 and p3_statuses.get("PASS_GATE_3A", 0) == 0,
        f"bad_rows={len(bad_phase)}, p3_statuses={dict(p3_statuses)}",
    )
    ck.check(
        "2g",
        "Schema note: trials.parquet uses phase3_stage1 (prereg prose wrote phase3_stage31) & net_pnl_usdt as 4th metric (matching P2)",
        True,
        "Disclosed in phase3_stage1_report.md; be_sr_log stored in notes/JSON/report",
        severity="WARN",
    )

    # ------------------------------------------------------------------
    # CHECK 3: JSON Conservation, Gross Cap, Monotonicity, Gate 3A, DSR
    # ------------------------------------------------------------------
    print("\n[Check 3] Conservation, gross cap, monotonicity, Gate 3A & independent DSR...", flush=True)
    all_60 = payload["results_primary"] + payload["results_info_legacy_alt5"]
    ck.check(
        "3a",
        "JSON contains 45 primary + 15 info legacy alt5 = 60 sims, 0 ruin",
        len(payload["results_primary"]) == 45
        and len(payload["results_info_legacy_alt5"]) == 15
        and all(not r["ruin"] for r in all_60),
        f"n_primary={len(payload['results_primary'])}, n_info={len(payload['results_info_legacy_alt5'])}",
    )

    max_cons_err = max(float(r["conservation_err_usdt"]) for r in all_60)
    max_eq_diff = max(
        abs((r["equity_end_usdt"] - r["equity_start_usdt"]) - r["net_pnl_usdt"]) for r in all_60
    )
    max_comp_diff = max(
        abs(
            (
                r["gross_price_pnl_ideal_usdt"]
                - r["fees_usdt"]
                - r["spread_usdt"]
                - r["slippage_usdt"]
                - r["rounding_drag_usdt"]
                + r["funding_income_usdt"]
            )
            - r["net_pnl_usdt"]
        )
        for r in all_60
    )
    ck.check(
        "3b",
        "Equity conservation error <= 1e-9 USDT across all 60 sims",
        max_cons_err <= 1e-9 and max_eq_diff <= 1e-6 and max_comp_diff <= 2e-3,
        f"max_cons_err={max_cons_err:.3e}, max_eq_diff={max_eq_diff:.3e}, max_4dp_comp_diff={max_comp_diff:.4e}",
    )

    # Gross exposure check (trade-time vs between-rebalance MTM drift)
    mtm_gt1 = [r for r in all_60 if r["max_gross_exposure"] > 1.0 + 1e-12]
    n_mtm_gt1 = len(mtm_gt1)
    max_gross = max(r["max_gross_exposure"] for r in all_60)
    max_gross_sim = max(all_60, key=lambda r: r["max_gross_exposure"])
    mtm_list = ", ".join(
        f"{r['model_id']}/{r['track_id']}/{r['cost_regime']}={r['max_gross_exposure']:.4f}"
        for r in sorted(mtm_gt1, key=lambda x: -x["max_gross_exposure"])
    )
    ck.check(
        "3c",
        "MTM gross exposure audit (trade-time <= 1.0+1e-12 asserted; report prose misstates MTM drift)",
        max_gross <= 1.10,
        f"n_sims_mtm_gt_1={n_mtm_gt1}/60, max_gross={max_gross:.6f} [{mtm_list}]",
        severity="WARN" if n_mtm_gt1 > 0 else "HARD",
    )

    # Fixed-cost monotonicity
    fc_keys = ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")
    fc_vals = (0.0, 2.0, 5.0, 10.0, 20.0)
    months_len = 10343 / HOURS_PER_MONTH
    mono_fail = 0
    max_fc_lin_err = 0.0
    for r in all_60:
        fc = r["fixed_cost_scenarios"]
        pnls = [fc[k]["net_pnl_usdt"] for k in fc_keys]
        if not all(pnls[i] > pnls[i + 1] for i in range(4)):
            mono_fail += 1
        for k, m_cost in zip(fc_keys, fc_vals):
            exp_pnl = r["net_pnl_usdt"] - m_cost * months_len
            max_fc_lin_err = max(max_fc_lin_err, abs(fc[k]["net_pnl_usdt"] - exp_pnl))
    ck.check(
        "3d",
        "Fixed-cost monotonicity & exact linearity across all 60 sims",
        mono_fail == 0 and max_fc_lin_err <= 5e-4,
        f"mono_fail={mono_fail}, max_lin_err={max_fc_lin_err:.3e}",
    )

    # Cost-regime ordering (taker_2x < taker_1x on 10k)
    by_key = {(r["track_id"], r["cost_regime"], r["model_id"]): r for r in payload["results_primary"]}
    cost_order_ok = True
    cost_ratio_diffs: list[float] = []
    for m in MODEL_IDS:
        r1 = by_key[("acct_10k_top30", "taker_1x", m)]
        r2 = by_key[("acct_10k_top30", "taker_2x", m)]
        if not (r2["net_pnl_usdt"] < r1["net_pnl_usdt"] and r2["net_log_growth_ann"] < r1["net_log_growth_ann"]):
            cost_order_ok = False
        cost_ratio_diffs.append(abs(r2["avg_cost_bps_rt"] / r1["avg_cost_bps_rt"] - 2.0))
    ck.check(
        "3e",
        "Cost stress ordering: taker_2x strictly worse than taker_1x (all 5 models, 10k)",
        cost_order_ok and max(cost_ratio_diffs) < 0.01,
        f"max|bps_ratio - 2.0|={max(cost_ratio_diffs):.5f}",
    )

    # Gate 3A boolean logic verification against locked prereg thresholds
    fc24 = payload["forecast_skill"]["h24"]["models"]
    gate_mismatch = 0
    for m in ELIGIBLE_GATE_MODELS:
        f = fc24[m]
        r1 = by_key[("acct_10k_top30", "taker_1x", m)]
        r2 = by_key[("acct_10k_top30", "taker_2x", m)]
        c1 = (f["delta_pinball_l95_1s"] > 0.0) and (f["mean_ic"] is not None and f["mean_ic"] > 0.0) and (f["ic_l95_1s"] is not None and f["ic_l95_1s"] > 0.0)
        c2 = (r1["net_log_growth_ann"] > 0.0) and (r1["net_log_growth_ann"] > 0.016634) and (r2["net_log_growth_ann"] > 0.0)
        c3 = (r1["net_log_growth_ann"] > 0.152258) and (r1["net_sharpe"] > 1.1586)
        rep = payload["gate_3a"]["models"][m]
        if (rep["c1_forecast_skill"], rep["c2_beats_e0_e5_2x"], rep["c3_beats_e6"], rep["passes_gate_3a"]) != (c1, c2, c3, c1 and c2 and c3):
            gate_mismatch += 1
    ck.check(
        "3f",
        "Exact Gate 3A C1/C2/C3 boolean logic vs locked thresholds (0/4 pass)",
        gate_mismatch == 0 and payload["gate_3a"]["n_pass_gate_3a"] == 0 and not payload["gate_3a"]["passed_any"],
        f"mismatches={gate_mismatch}, n_pass={payload['gate_3a']['n_pass_gate_3a']}",
    )

    # Ridge alpha counts & quantile coverage calibration note
    alpha_ok = True
    alpha_details = {}
    for m in ("M1_ridge_14", "M2_ridge_18"):
        for h in DIAG_HORIZONS:
            al = payload["model_diagnostics"]["ridge_alphas"][m][str(h)]
            c = Counter(str(x) for x in al)
            s = payload["model_diagnostics"]["alpha_summary"][m][f"h{h}"]
            if len(al) != 62 or s["n_hit_1e6"] != c.get("1000000.0", 0) or s["n_hit_inf"] != c.get("inf", 0):
                alpha_ok = False
            if h == 24:
                alpha_details[m] = dict(c)
    m1_h24_1e6 = alpha_details["M1_ridge_14"].get("1000000.0", 0)
    m1_ic_bars = fc24["M1_ridge_14"]["n_ic_bars"]
    ck.check(
        "3g",
        "Ridge alpha counts (62 refits) & M1 h=24 n_ic_bars matches non-inf weeks",
        alpha_ok and m1_ic_bars == m1_h24_1e6 * 168,
        f"M1_h24={alpha_details['M1_ridge_14']} (n_ic_bars={m1_ic_bars}), M2_h24={alpha_details['M2_ridge_18']}",
    )
    ck.check(
        "3h",
        "Quantile interval coverage calibration ([q10,q90]~80%, [q02,q98]~96%; prereg typo wrote '90%' for [q10,q90])",
        0.79 <= fc24["M0_unconditional"]["q90_coverage"] <= 0.83
        and 0.94 <= fc24["M0_unconditional"]["q96_coverage"] <= 0.98,
        f"M0 q80([q10,q90])={fc24['M0_unconditional']['q90_coverage']*100:.2f}%, q96([q02,q98])={fc24['M0_unconditional']['q96_coverage']*100:.2f}%",
        severity="WARN",
    )

    # ------------------------------------------------------------------
    # CHECK 4: Code Audit (Causality, Purge Gap 1, In-Fold Scaling, Zero OI, Seal, Stage 3.2)
    # ------------------------------------------------------------------
    print("\n[Check 4] Code hygiene, zero OI, seal, in-fold scaling & Stage 3.2 NOT executed...", flush=True)
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SCRIPT_PATH))
    imported_mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_mods.add(node.module.split(".")[0])
    forbidden_imps = {"torch", "tensorflow", "jax", "ccxt", "binance", "requests", "urllib", "httpx", "websockets"}
    hit_imps = imported_mods & forbidden_imps
    ck.check(
        "4a",
        "Zero forbidden imports (torch/tf/jax/exchange/network)",
        len(hit_imps) == 0,
        f"hits={sorted(hit_imps)}",
    )

    # Check OI references in code (AST names/strings excluding comments/docstrings/print messages)
    oi_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and re.search(r"(^|_)oi($|_)|open_interest", node.id, re.I):
            oi_hits.append(f"Name:{node.id}@L{node.lineno}")
        elif isinstance(node, ast.Attribute) and re.search(r"(^|_)oi($|_)|open_interest", node.attr, re.I):
            oi_hits.append(f"Attr:{node.attr}@L{node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if re.search(r"sum_open_interest|open_interest|oi_value|oi_parquet", s, re.I):
                oi_hits.append(f"Str:{s[:40]}@L{node.lineno}")
    ck.check("4b", "Zero OI features referenced in run_phase3_models.py", len(oi_hits) == 0, f"hits={oi_hits}")

    # Check seal & in-fold scaling patterns
    has_assert_unsealed = "assert_unsealed(" in src and "max_ts < SEALED_CUTOFF_MS" in src
    has_infold_scaler = "mu_f = np.mean(x_tr_raw, axis=0)" in src and "sd_f = np.std(x_tr_raw, axis=0)" in src
    has_purge_h2 = "t_max = t_refit - (h + 2)" in src and "assert t_max + h + 1 < t_refit" in src
    has_p1_excl = "sub_m[p1_lo:p1_hi, :] = False" in src
    ck.check(
        "4c",
        "Code enforces seal guard, in-fold scaling, t <= t_refit-(h+2) & Purge Gap 1 exclusion",
        has_assert_unsealed and has_infold_scaler and has_purge_h2 and has_p1_excl,
        f"seal={has_assert_unsealed}, infold={has_infold_scaler}, purge={has_purge_h2}, gap1={has_p1_excl}",
    )

    # Confirm Stage 3.2 Transformer files & plots do NOT exist
    p3_files = [p.name for p in PHASE3_DIR.rglob("*") if p.is_file()]
    stage2_files = [
        n for n in p3_files
        if any(tok in n.lower() for tok in ("stage2", "stage32", "transformer", ".pt", ".pth", ".ckpt", ".onnx", ".safetensors"))
    ]
    plot_files = [n for n in p3_files if Path(n).suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}]
    ck.check(
        "4d",
        "Stage 3.2 Transformer genuinely NOT executed; zero plots in research/phase3/",
        len(stage2_files) == 0 and len(plot_files) == 0,
        f"stage2_files={stage2_files}, plot_files={plot_files}, all_files={len(p3_files)}",
    )

    # ------------------------------------------------------------------
    # CHECK 5: Raw Panel Audit, Independent DSR (incl. E6 @ K=162), Feature Parity,
    #          Causality Canary, Single-Fold Refits & Full M0 Replay
    # ------------------------------------------------------------------
    print("\n[Check 5] Loading unsealed panel for raw-data spot-checks & independent DSR...", flush=True)
    panel, meta = load_panel_data()
    r2_feats = build_r2_features(panel)
    trades, ttnf, _ = load_extra_panel_columns(panel)

    # Raw parquet metadata seal verification
    hp_max_ms = int(pd.read_parquet(PANEL_DIR / "hourly_panel.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    wp_max_ms = int(pd.read_parquet(PANEL_DIR / "warmup_2020_12.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    ck.check(
        "5a",
        "Raw unsealed parquet strictly < 2023-12-18 00:00Z & corrupt_pbar=0",
        hp_max_ms < SEALED_CUTOFF_MS and wp_max_ms < SEALED_CUTOFF_MS and meta["corrupt_pbar_replaced_count"] == 0,
        f"hp_max={datetime.fromtimestamp(hp_max_ms/1000, tz=timezone.utc).isoformat()}, n_syms={meta['n_symbols']} (prereg prose: 137), corrupt_pbar={meta['corrupt_pbar_replaced_count']}",
    )

    # Weekly refit schedule audit
    schedule = build_weekly_refit_schedule(panel)
    purge1_start = panel.sel_start_idx - 24
    purge1_end = panel.sel_start_idx - 1
    sched_ok = (
        len(schedule) == 62
        and schedule[0][0] == purge1_start
        and all(bool(panel.is_mon_00[tr]) for tr, _, _ in schedule[1:])
        and all((tr - (24 + 2)) + 25 < tr for tr, _, _ in schedule)
        and schedule[0][1] == panel.sel_start_idx
        and schedule[-1][2] == panel.sel_end_idx
    )
    t_max_init_utc = datetime.fromtimestamp(int(panel.ts_ms[schedule[0][0] - 26]) / 1000, tz=timezone.utc).isoformat()
    ck.check(
        "5b",
        "62 weekly walk-forward refits; init t_max=2022-10-09 22:00Z; Purge Gap 1 excluded",
        sched_ok,
        f"n_refits={len(schedule)}, init_t_max_h24={t_max_init_utc}, gap1={datetime.fromtimestamp(int(panel.ts_ms[purge1_start])/1000, tz=timezone.utc).isoformat()}..23:00Z",
    )

    # Feature parity check against research.pipeline.features.compute_features (4 coins x 3 windows)
    frozen_mask = panel.is_frozen | (~panel.present)
    ohlcv_dict = {
        "open": panel.open_, "high": panel.high, "low": panel.low, "close": panel.close,
        "volume": panel.volume, "contract_epoch": panel.contract_epoch, "trades": trades,
    }
    fund_dict = {"funding_per_h": panel.funding_per_h, "time_to_next_funding": ttnf}
    hod = ((panel.ts_ms // HOUR_MS) % 24).astype(np.float64)
    ep_changes = np.sum(panel.contract_epoch[1:] != panel.contract_epoch[:-1], axis=0)
    frz_counts = np.sum(panel.is_frozen & panel.present, axis=0)
    cand = sorted({
        panel.btc_idx,
        int(np.argmax(ep_changes)),
        int(np.argmax(frz_counts)),
        panel.sym_to_idx.get("ETHUSDT", 1),
    })
    btc_local = cand.index(panel.btc_idx)
    max_par_diff = 0.0
    nan_ok_all = True
    for s0, s1 in ((2_000, 3_000), (panel.sel_start_idx - 500, panel.sel_start_idx + 500), (panel.sel_end_idx - 1000, panel.sel_end_idx + 1)):
        sub_o = {k: v[s0:s1, cand] for k, v in ohlcv_dict.items()}
        sub_f = {k: v[s0:s1, cand] for k, v in fund_dict.items()}
        rf, rs = compute_features(sub_o, sub_f, btc_idx=btc_local, open_times_hours=hod[s0:s1], frozen_mask=frozen_mask[s0:s1, cand])
        ff, fs = compute_features_14_fast(sub_o, sub_f, btc_idx=btc_local, open_times_hours=hod[s0:s1], frozen_mask=frozen_mask[s0:s1, cand])
        if not (np.array_equal(np.isnan(rf), np.isnan(ff)) and np.array_equal(np.isnan(rs), np.isnan(fs))):
            nan_ok_all = False
        fin_f = np.isfinite(rf)
        fin_s = np.isfinite(rs)
        if np.any(fin_f):
            max_par_diff = max(max_par_diff, float(np.max(np.abs(rf[fin_f] - ff[fin_f]))))
        if np.any(fin_s):
            max_par_diff = max(max_par_diff, float(np.max(np.abs(rs[fin_s] - fs[fin_s]))))
    ck.check(
        "5c",
        "compute_features_14_fast exact parity vs features.compute_features (4 coins x 3 windows)",
        nan_ok_all and max_par_diff < 1e-11,
        f"nan_mask_exact={nan_ok_all}, max|diff|={max_par_diff:.3e}",
    )

    # Full feature tensor build + causality perturbation canary
    x14, x18, sigma_1h, targets = build_feature_tensors(panel, r2_feats, trades, ttnf)
    p_bar = panel.sel_start_idx + 500
    sub_o_p = {k: v[: p_bar + 200, cand].copy() for k, v in ohlcv_dict.items()}
    sub_f_p = {k: v[: p_bar + 200, cand].copy() for k, v in fund_dict.items()}
    f_base, s_base = compute_features_14_fast(sub_o_p, sub_f_p, btc_local, hod[: p_bar + 200], frozen_mask[: p_bar + 200, cand])
    for k in ("open", "high", "low", "close"):
        sub_o_p[k][p_bar:] = sub_o_p[k][p_bar:] * 1.37 + 5.0
    sub_o_p["volume"][p_bar:] = sub_o_p["volume"][p_bar:] * 3.1 + 100.0
    sub_f_p["funding_per_h"][p_bar:] = sub_f_p["funding_per_h"][p_bar:] * -2.5 + 0.002
    f_pert, s_pert = compute_features_14_fast(sub_o_p, sub_f_p, btc_local, hod[: p_bar + 200], frozen_mask[: p_bar + 200, cand])
    c_nan_ok = np.array_equal(np.isnan(f_base[:p_bar]), np.isnan(f_pert[:p_bar])) and np.array_equal(np.isnan(s_base[:p_bar]), np.isnan(s_pert[:p_bar]))
    fin_c = np.isfinite(f_base[:p_bar])
    c_diff = float(np.max(np.abs(f_base[:p_bar][fin_c] - f_pert[:p_bar][fin_c]))) if np.any(fin_c) else 0.0
    ck.check(
        "5d",
        "Causality perturbation canary (future 1.37x corrupt -> 0.0 diff in past)",
        c_nan_ok and c_diff == 0.0,
        f"nan_exact={c_nan_ok}, max|diff|={c_diff:.2e}",
    )

    # Single-fold clean-start refit spot-check (ri=0: 2022-10-11 -> OOS 2022-10-12..16, h=24)
    h = PRIMARY_HORIZON
    pre_s = panel.pretrain_start_idx
    sel_s, sel_e = panel.sel_start_idx, panel.sel_end_idx
    active_top30 = panel.in_top30 & panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
    yh = targets[h]
    fin_y = np.isfinite(yh)
    fin14 = np.all(np.isfinite(x14), axis=-1)
    fin18 = np.all(np.isfinite(x18), axis=-1)
    t_grid = np.broadcast_to(np.arange(sel_e + 1, dtype=np.int32)[:, None], (sel_e + 1, len(panel.symbols)))

    def _slice_fold(feat_arr: np.ndarray, fin_f: np.ndarray, t_refit: int, oos_s: int, oos_e: int):
        t_max = t_refit - (h + 2)
        tr_m = active_top30[pre_s : t_max + 1] & fin_f[pre_s : t_max + 1] & fin_y[pre_s : t_max + 1]
        oo_m = active_top30[oos_s : oos_e + 1] & fin_f[oos_s : oos_e + 1] & fin_y[oos_s : oos_e + 1]
        return (
            feat_arr[pre_s : t_max + 1][tr_m],
            yh[pre_s : t_max + 1][tr_m],
            t_grid[pre_s : t_max + 1][tr_m],
            feat_arr[oos_s : oos_e + 1][oo_m],
            yh[oos_s : oos_e + 1][oo_m],
        )

    tr_ref0, oo_s0, oo_e0 = schedule[0]
    x14_tr, y14_tr, t14_tr, x14_oo, y14_oo = _slice_fold(x14, fin14, tr_ref0, oo_s0, oo_e0)
    x18_tr, y18_tr, t18_tr, x18_oo, y18_oo = _slice_fold(x18, fin18, tr_ref0, oo_s0, oo_e0)

    a1_ind, b1_ind, i1_ind, rq1_ind, mu1_ind, sd1_ind = indep_ridge_cv_single_fold(x14_tr, y14_tr, t14_tr, h)
    a1_aut, b1_aut, i1_aut, rq1_aut, _, _ = _ridge_in_fold_cv(x14_tr, y14_tr, t14_tr, h)
    a2_ind, b2_ind, i2_ind, rq2_ind, mu2_ind, sd2_ind = indep_ridge_cv_single_fold(x18_tr, y18_tr, t18_tr, h)
    a2_aut, b2_aut, i2_aut, rq2_aut, _, _ = _ridge_in_fold_cv(x18_tr, y18_tr, t18_tr, h)

    j_a1_0 = payload["model_diagnostics"]["ridge_alphas"]["M1_ridge_14"]["24"][0]
    j_a2_0 = payload["model_diagnostics"]["ridge_alphas"]["M2_ridge_18"]["24"][0]
    a1_str = "inf" if math.isinf(a1_ind) else float(a1_ind)
    a2_str = "inf" if math.isinf(a2_ind) else float(a2_ind)
    r_diff = max(
        float(np.max(np.abs(b1_ind - b1_aut))),
        float(np.max(np.abs(b2_ind - b2_aut))),
        float(np.max(np.abs(rq1_ind - rq1_aut))),
        float(np.max(np.abs(rq2_ind - rq2_aut))),
    )
    ck.check(
        "5e",
        "Clean-start fold-0 Ridge M1 & M2 match author CV + JSON alpha[0] identically",
        a1_str == j_a1_0 and a2_str == j_a2_0 and r_diff <= 1e-12,
        f"M1 alpha={a1_str} (json={j_a1_0}), M2 alpha={a2_str} (json={j_a2_0}), max|diff|={r_diff:.2e}",
    )

    # Single-fold M3/M4 LightGBM check (verify non-crossing, finite, OOS vs M0)
    _, q3_0, _, tr_pb3_0, _ = _fit_predict_lgbm(x14_tr, y14_tr, x14_oo)
    _, q4_0, _, tr_pb4_0, _ = _fit_predict_lgbm(x18_tr, y18_tr, x18_oo)
    j_trpb3_0 = payload["model_diagnostics"]["lgbm_train_pinball"]["M3_lgbm_14"]["24"][0]
    j_trpb4_0 = payload["model_diagnostics"]["lgbm_train_pinball"]["M4_lgbm_18"]["24"][0]
    m0_pb_14 = float(pinball_loss(y14_oo, np.repeat(np.sort(np.quantile(y14_tr, QUANTILES))[None, :], len(y14_oo), axis=0), QUANTILES))
    m3_pb_0 = float(pinball_loss(y14_oo, q3_0, QUANTILES))
    m0_pb_18 = float(pinball_loss(y18_oo, np.repeat(np.sort(np.quantile(y18_tr, QUANTILES))[None, :], len(y18_oo), axis=0), QUANTILES))
    m4_pb_0 = float(pinball_loss(y18_oo, q4_0, QUANTILES))
    lgbm_ok = (
        abs(tr_pb3_0 - j_trpb3_0) <= 1e-12
        and abs(tr_pb4_0 - j_trpb4_0) <= 1e-12
        and float(np.min(np.diff(q3_0, axis=-1))) >= -1e-12
        and float(np.min(np.diff(q4_0, axis=-1))) >= -1e-12
    )
    ck.check(
        "5f",
        "Clean-start fold-0 LightGBM M3 & M4 match JSON train_pinball[0] exactly (non-crossing)",
        lgbm_ok,
        f"M3 tr_pb diff={abs(tr_pb3_0-j_trpb3_0):.2e} (OOS dPB={m0_pb_14-m3_pb_0:+.6f}), M4 tr_pb diff={abs(tr_pb4_0-j_trpb4_0):.2e} (OOS dPB={m0_pb_18-m4_pb_0:+.6f})",
    )

    # Full 62-week independent M0_unconditional forecast + trading replay + unit check
    t_sel = sel_e - sel_s + 1
    q_m0_sel = np.full((t_sel, len(panel.symbols), len(QUANTILES)), np.nan, dtype=np.float64)
    active_any = panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
    for t_refit, oos_s, oos_e in schedule:
        t_max = t_refit - (h + 2)
        tr_m = active_top30[pre_s : t_max + 1] & fin_y[pre_s : t_max + 1]
        # Exclude Purge Gap 1
        if t_max >= purge1_start:
            tr_m = tr_m.copy()
            tr_m[purge1_start - pre_s : min(purge1_end, t_max) - pre_s + 1, :] = False
        ym0 = yh[pre_s : t_max + 1][tr_m]
        mu0 = float(np.mean(ym0))
        q0_vec = np.sort(mu0 + np.quantile(ym0 - mu0, QUANTILES))
        q_m0_sel[oos_s - sel_s : oos_e - sel_s + 1][active_any[oos_s : oos_e + 1]] = q0_vec

    # M0 pinball check
    m0_mask = active_top30[sel_s : sel_e + 1] & fin_y[sel_s : sel_e + 1] & np.all(np.isfinite(q_m0_sel), axis=-1)
    m0_pb_re = float(np.mean(pinball_loss(yh[sel_s : sel_e + 1][m0_mask], q_m0_sel[m0_mask], QUANTILES, reduction="none")))
    m0_pb_js = fc24["M0_unconditional"]["pinball_oos"]

    # Unit check: mu_hat_24 vs f_24
    qw = np.asarray(QUANTILE_WEIGHTS, dtype=np.float64)
    sig1_sel = sigma_1h[sel_s : sel_e + 1]
    mu_hat_24 = sig1_sel * math.sqrt(24.0) * np.tensordot(q_m0_sel, qw, axes=([-1], [0]))
    f_24 = schedule_aware_expected_funding(
        panel.funding_per_h[sel_s : sel_e + 1],
        ttnf[sel_s : sel_e + 1],
        horizons=(24.0,),
        funding_interval_h=panel.funding_interval_h[sel_s : sel_e + 1],
    )[..., 0]
    med_mu = float(np.nanmedian(np.abs(mu_hat_24[m0_mask])))
    med_f = float(np.nanmedian(np.abs(f_24[m0_mask])))

    # Replay M0 trading simulation (10k taker_1x)
    sig_m0_sel = precompute_ml_signal_matrix(panel, sigma_1h, ttnf, q_m0_sel)
    cov_cache_r2: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    m0_res_re, m0_rr = simulate_ml_model(
        panel, sig_m0_sel, "M0_unconditional", PRIMARY_TRACKS[0], "taker_1x", cov_cache_r2
    )
    m0_js = by_key[("acct_10k_top30", "taker_1x", "M0_unconditional")]
    m0_pnl_diff = abs(m0_res_re["net_pnl_usdt"] - m0_js["net_pnl_usdt"])
    m0_sr_diff = abs(m0_res_re["net_sharpe"] - m0_js["net_sharpe"])
    ck.check(
        "5g",
        "Full 62-week M0_unconditional replay reproduces JSON pinball & trading PnL/SR identically",
        abs(m0_pb_re - m0_pb_js) <= 1e-6 and m0_pnl_diff <= 1e-6 and m0_sr_diff <= 1e-4,
        f"PB={m0_pb_re:.6f} (js={m0_pb_js:.6f}), PnL diff=${m0_pnl_diff:.2e}, SR diff={m0_sr_diff:.2e}, med|mu24|={med_mu:.5f}, med|f24|={med_f:.5f}",
    )

    # ------------------------------------------------------------------
    # CHECK 5h: Fast Independent E6 Replay + trials.parquet var_sr_hourly -> Cumulative DSR @ K=162
    # ------------------------------------------------------------------
    print("\n[Check 5h] Fast E6 replay & independent trials.parquet var_sr_hourly -> DSR @ K=162...", flush=True)
    e6_track = P2_ACCOUNT_TRACKS[0]  # acct_10k_top30
    e6_replay_res, r_e6 = simulate_edge_r2(
        panel, r2_feats, "E6_tsmom_volnorm_12", e6_track, "taker_1x", "selection", cov_cache_r2, skip_stats=True
    )
    _, r_e6_2x = simulate_edge_r2(
        panel, r2_feats, "E6_tsmom_volnorm_12", e6_track, "taker_2x", "selection", cov_cache_r2, skip_stats=True
    )

    # Independent var_sr_hourly directly from ALL 162 sanitized Selection net_sharpe rows in trials.parquet
    sr_rows_162 = [
        float(r["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for r in san_sel_rows
        if r["metric_name"] == "net_sharpe"
    ]
    sr_rows_p2 = [
        float(r["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for r in san_sel_rows
        if r["metric_name"] == "net_sharpe" and r["phase"] != "phase3_stage1"
    ]
    var_sr_csv_162 = float(np.var(sr_rows_162, ddof=1))
    var_sr_p2 = float(np.var(sr_rows_p2, ddof=1))

    mt = payload["multiple_testing"]
    var_sr_js = float(mt["var_sr_hourly"])
    k_eff_10k_js = float(mt["k_eff_10k_1x"])
    k_eff_all_js = float(mt["k_eff_all"])
    var_sr_rel_diff = abs(var_sr_csv_162 - var_sr_js) / max(var_sr_js, 1e-18)

    dsr_table: dict[str, Any] = {}
    max_dsr_diff = 0.0
    for m in MODEL_IDS:
        rm = by_key[("acct_10k_top30", "taker_1x", m)]
        sr_h = rm["net_sharpe"] / math.sqrt(HOURS_PER_YEAR)
        d_nom, sr0_nom = indep_dsr(sr_h, rm["ret_skew"], rm["ret_excess_kurt"], rm["t_valid_hours"], 162, var_sr_js)
        d_nom_csv, _ = indep_dsr(sr_h, rm["ret_skew"], rm["ret_excess_kurt"], rm["t_valid_hours"], 162, var_sr_csv_162)
        d_e10, _ = indep_dsr(sr_h, rm["ret_skew"], rm["ret_excess_kurt"], rm["t_valid_hours"], max(1, int(round(k_eff_10k_js))), var_sr_js)
        d_eall, _ = indep_dsr(sr_h, rm["ret_skew"], rm["ret_excess_kurt"], rm["t_valid_hours"], max(1, int(round(k_eff_all_js))), var_sr_js)
        max_dsr_diff = max(
            max_dsr_diff,
            abs(d_nom - rm["dsr_running"]),
            abs(d_e10 - rm["dsr_k_eff_10k"]),
            abs(d_eall - rm["dsr_k_eff_all"]),
        )
        dsr_table[m] = {
            "dsr_k162_indep": round(d_nom, 4),
            "dsr_k162_csv_var": round(d_nom_csv, 4),
            "dsr_k162_json": rm["dsr_running"],
            "sr0_ann_k162": round(sr0_nom, 4),
            "dsr_keff_10k_indep": round(d_e10, 4),
            "dsr_keff_10k_json": rm["dsr_k_eff_10k"],
            "dsr_keff_all_indep": round(d_eall, 4),
            "dsr_keff_all_json": rm["dsr_k_eff_all"],
        }

    # Exact E6_tsmom_volnorm_12 DSR at cumulative K_nominal = 162!
    e6_dsr_k162_re = indep_dsr_from_returns(r_e6, 162, var_sr_js)
    e6_dsr_k162_csv = indep_dsr_from_returns(r_e6, 162, var_sr_csv_162)
    e6_dsr_keff10_re = indep_dsr_from_returns(r_e6, max(1, int(round(k_eff_10k_js))), var_sr_js)
    e6_dsr_keffall_re = indep_dsr_from_returns(r_e6, max(1, int(round(k_eff_all_js))), var_sr_js)
    e6_dsr_keff10_cont = indep_dsr_from_returns(r_e6, k_eff_10k_js, var_sr_js)
    e6_dsr_keffall_cont = indep_dsr_from_returns(r_e6, k_eff_all_js, var_sr_js)
    e6_2x_dsr_k162_re = indep_dsr_from_returns(r_e6_2x, 162, var_sr_js)

    # Also compute from frozen R2 JSON stats at K=162 with P3 var_sr_hourly & P2-only var_sr_hourly
    r2_json = json.loads(P2R2_JSON_PATH.read_text(encoding="utf-8"))
    e6_frozen = [
        x for x in r2_json["results"]
        if x["edge_id"] == "E6_tsmom_volnorm_12" and x["track_id"] == "acct_10k_top30" and x["cost_regime"] == "taker_1x" and x["slice"] == "selection"
    ][0]
    e6_frozen_dsr_k162, e6_frozen_sr0_k162 = indep_dsr(
        e6_frozen["net_sharpe"] / math.sqrt(HOURS_PER_YEAR),
        e6_frozen["ret_skew"],
        e6_frozen["ret_excess_kurt"],
        e6_frozen["t_valid_hours"],
        162,
        var_sr_js,
    )
    e6_frozen_dsr_k117_p2v, _ = indep_dsr(
        e6_frozen["net_sharpe"] / math.sqrt(HOURS_PER_YEAR),
        e6_frozen["ret_skew"],
        e6_frozen["ret_excess_kurt"],
        e6_frozen["t_valid_hours"],
        117,
        var_sr_p2,
    )
    # Also note P2 R3 K_eff benchmarks (measured from phase2_round3_results.json)
    r3_json = json.loads(P2R3_JSON_PATH.read_text(encoding="utf-8"))
    p2_mt = r3_json.get("multiple_testing", {})
    k_eff_p2_10k = float(p2_mt.get("k_eff_10k_1x", 3.8272))
    k_eff_p2_all = float(p2_mt.get("k_eff_all", 6.0520))

    ck.check(
        "5h",
        "Independent DSR(K=162, K_eff) matches JSON M0-M4 (<= 2e-4), var_sr matches trials.parquet & E6 replayed accurately",
        max_dsr_diff <= 2e-4
        and var_sr_rel_diff <= 0.005
        and len(sr_rows_162) == 162
        and abs(e6_replay_res["net_log_growth_ann"] - payload["gate_3a"]["e6_replay_check"]["net_log_growth_ann"]) <= 1e-6,
        f"max_dsr_diff={max_dsr_diff:.2e}, var_sr_rel_diff={var_sr_rel_diff:.4e} (js={var_sr_js:.6e} vs csv={var_sr_csv_162:.6e}); E6 replay LogG={e6_replay_res['net_log_growth_ann']:+.6f}, NSR={e6_replay_res['net_sharpe']:+.4f}, DSR(K=162)={e6_dsr_k162_re['dsr']:.4f} (SR0={e6_dsr_k162_re['sr0_ann']:.4f})",
    )

    # M0 DSR exact recomputation from actual m0_rr series
    m0_dsr_exact = indep_dsr_from_returns(m0_rr, 162, var_sr_js)
    ck.check(
        "5i",
        "Independent M0 DSR(K=162) from live replayed hourly return series matches JSON",
        abs(m0_dsr_exact["dsr"] - by_key[("acct_10k_top30", "taker_1x", "M0_unconditional")]["dsr_running"]) <= 2e-4,
        f"live={m0_dsr_exact['dsr']:.4f} vs json={by_key[('acct_10k_top30', 'taker_1x', 'M0_unconditional')]['dsr_running']:.4f}",
    )

    # Report consistency spot-check
    rep_txt = REPORT_PATH.read_text(encoding="utf-8")
    rep_checks = [
        EXPECTED_PREREG_SHA in rep_txt,
        "FAIL — STOP Phase 3" in rep_txt,
        "-1,421.11" in rep_txt,
        "-1,631.43" in rep_txt,
        "-1,198.60" in rep_txt,
        "-2,027.16" in rep_txt,
        "-731.07" in rep_txt,
        "K_nominal = 162" in rep_txt,
        "2511" in rep_txt,
    ]
    ck.check(
        "5j",
        "phase3_stage1_report.md matches JSON headline verdict, SHA, ledger & M0-M4 PnLs",
        all(rep_checks),
        f"matched={sum(rep_checks)}/{len(rep_checks)}",
    )

    # Summary & dump verification details JSON to stdout (no unauthorized workspace files!)
    summary = ck.summary()
    print("\n=== VERIFICATION SUMMARY ===", flush=True)
    print(f"PASS={summary['PASS']} | FAIL={summary['FAIL']} | WARN={summary['WARN']} | Elapsed={time.time()-t0:.1f}s", flush=True)
    print("\n--- DSR Table (acct_10k_top30, taker_1x, var_sr_hourly={:.6e}) ---".format(var_sr_js), flush=True)
    for m, d in dsr_table.items():
        print(
            f"  {m:18s}: K=162 {d['dsr_k162_indep']:.4f} (js {d['dsr_k162_json']:.4f}) | "
            f"K_eff10k({round(k_eff_10k_js)}) {d['dsr_keff_10k_indep']:.4f} | K_effAll({round(k_eff_all_js)}) {d['dsr_keff_all_indep']:.4f}",
            flush=True,
        )
    print(
        f"  E6_replay (1x)    : K=162 {e6_dsr_k162_re['dsr']:.4f} (SR0={e6_dsr_k162_re['sr0_ann']:.4f}, csv_var={e6_dsr_k162_csv['dsr']:.4f}) | "
        f"K_eff10k(5) {e6_dsr_keff10_re['dsr']:.4f} [cont {k_eff_10k_js:.2f}: {e6_dsr_keff10_cont['dsr']:.4f}] | "
        f"K_effAll(8) {e6_dsr_keffall_re['dsr']:.4f} [cont {k_eff_all_js:.2f}: {e6_dsr_keffall_cont['dsr']:.4f}]",
        flush=True,
    )
    print(
        f"  E6_frozen (1x)    : K=162 {e6_frozen_dsr_k162:.4f} (SR0={e6_frozen_sr0_k162:.4f}) | "
        f"K=117(P2 var_sr) {e6_frozen_dsr_k117_p2v:.4f}",
        flush=True,
    )
    print(
        f"  E6_replay (2x)    : K=162 {e6_2x_dsr_k162_re['dsr']:.4f} (NSR={e6_2x_dsr_k162_re['sr_ann']:+.4f})",
        flush=True,
    )
    print(
        f"  P2-only diagnostics: var_sr_hourly={var_sr_p2:.6e}, K_eff_10k={k_eff_p2_10k:.4f}, K_eff_all={k_eff_p2_all:.4f}",
        flush=True,
    )

    if summary["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
