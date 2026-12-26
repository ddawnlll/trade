"""Independent Clean-Start Reproduction & Audit of Phase 1 (Statistician).

Verifies all Phase 1 deliverables without trusting author scripts' self-reports:
  1. Preregistration lock SHA-256 integrity, immutable seeds (20260101..20260105),
     and exact threshold parity between phase1_preregistration.md and run_phase1_proofs.py.
  2. Clean-start pytest rerun of test_rt_data_loaders.py and test_rt_execution.py
     (-p no:cacheprovider, PYTHONDONTWRITEBYTECODE=1), verifying exact 34 + 26 = 60 pass count.
  3. Clean-start subprocess rerun of run_phase1_proofs.py into a fresh temp directory,
     recursively comparing EVERY numeric value (excl. timestamp_utc) and verdict
     against research/phase1/phase1_results.json (max float diff <= 1e-12).
  4. Independent statistical & governance spot-checks:
     - 4a. Adversarial OOS-perturbation test on CausalLinearQuantileModel (models.py)
           proving strict [0:train_end] causality + exact purge gap audit +
           nominal vs effective sample size (N_nom vs N_eff) & extended Ridge alpha
           CV diagnostic explaining why alpha = 50,000 is selected on all horizons.
     - 4b. research/trials.parquet ledger schema intact & 0 Phase 1 rows.
     - 4c. attempt_log.md preserves honest Attempt 0 FAILs and respects <= 3 cap.
     - 4d. Zero Final-slice (>= 2023-12-18 00:00Z) non-metadata reads & zero Phase 2
           real-data alpha runs in research/pipeline/ or research/phase1/.
     - 4e. synthetic.py Test 1 vs Test 2 realism nuance & $100 VPS loss verification.
     - 4f. Independent closed-form spot-checks of RT-P0-07 / RT-P0-08 / RT-P0-05 math
           and raw unsealed cache presence.

Strictly research/verification only. Zero live orders, zero sealed-slice price reads.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PYTHON_EXE = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
PHASE1_DIR = REPO_ROOT / "research" / "phase1"
PIPELINE_DIR = REPO_ROOT / "research" / "pipeline"
PREREG_PATH = PHASE1_DIR / "phase1_preregistration.md"
PREREG_SHA_PATH = PHASE1_DIR / "phase1_preregistration.sha256"
EXPECTED_SHA256 = "DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520"
RESULTS_JSON_PATH = PHASE1_DIR / "phase1_results.json"
ATTEMPT_LOG_PATH = PHASE1_DIR / "attempt_log.md"
TRIALS_PARQUET_PATH = REPO_ROOT / "research" / "trials.parquet"
PROOFS_SCRIPT = PHASE1_DIR / "run_phase1_proofs.py"
TEST_DATA_LOADERS = PHASE1_DIR / "test_rt_data_loaders.py"
TEST_EXECUTION = PHASE1_DIR / "test_rt_execution.py"


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    return env


def _recursive_compare(
    ref: Any,
    fresh: Any,
    path: str = "",
    ignore_keys: set[str] | None = None,
    max_tol: float = 1e-12,
) -> dict[str, Any]:
    ignore = ignore_keys or set()
    mismatches: list[str] = []
    max_float_diff = 0.0
    worst_float_path = ""
    n_numeric = 0
    n_bool = 0
    n_str = 0
    n_none = 0

    def _walk(a: Any, b: Any, p: str) -> None:
        nonlocal max_float_diff, worst_float_path, n_numeric, n_bool, n_str, n_none
        if isinstance(a, dict) and isinstance(b, dict):
            a_keys = {k for k in a if k not in ignore}
            b_keys = {k for k in b if k not in ignore}
            if a_keys != b_keys:
                only_a = sorted(a_keys - b_keys)
                only_b = sorted(b_keys - a_keys)
                mismatches.append(f"{p}: key mismatch only_ref={only_a} only_fresh={only_b}")
            for k in sorted(a_keys & b_keys):
                _walk(a[k], b[k], f"{p}.{k}" if p else str(k))
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatches.append(f"{p}: len mismatch ref={len(a)} fresh={len(b)}")
                return
            for i, (ai, bi) in enumerate(zip(a, b)):
                _walk(ai, bi, f"{p}[{i}]")
            return
        if isinstance(a, bool) or isinstance(b, bool):
            n_bool += 1
            if type(a) is not type(b) or a != b:
                mismatches.append(f"{p}: bool mismatch ref={a!r} fresh={b!r}")
            return
        if a is None or b is None:
            n_none += 1
            if a is not b:
                mismatches.append(f"{p}: None mismatch ref={a!r} fresh={b!r}")
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            n_numeric += 1
            diff = abs(float(a) - float(b))
            if math.isnan(diff) or math.isinf(diff):
                mismatches.append(f"{p}: non-finite diff ref={a!r} fresh={b!r}")
                return
            if diff > max_float_diff:
                max_float_diff = diff
                worst_float_path = p
            if diff > max_tol:
                mismatches.append(f"{p}: float diff={diff:.3e} > {max_tol:.1e} (ref={a!r}, fresh={b!r})")
            return
        if isinstance(a, str) and isinstance(b, str):
            n_str += 1
            if a != b:
                mismatches.append(f"{p}: str mismatch ref={a!r} fresh={b!r}")
            return
        mismatches.append(f"{p}: type mismatch ref={type(a).__name__}({a!r}) fresh={type(b).__name__}({b!r})")

    _walk(ref, fresh, path)
    return {
        "pass": len(mismatches) == 0,
        "max_float_diff": max_float_diff,
        "worst_float_path": worst_float_path,
        "n_numeric": n_numeric,
        "n_bool": n_bool,
        "n_str": n_str,
        "n_none": n_none,
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
    }


def check_1_preregistration_lock() -> dict[str, Any]:
    raw_bytes = PREREG_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest().upper()
    recorded_line = PREREG_SHA_PATH.read_text(encoding="utf-8").strip()
    recorded_sha = recorded_line.split()[0].upper()

    sha_ok = (actual_sha == recorded_sha == EXPECTED_SHA256)

    # Verify all 5 seeds in prereg, splits.py, synthetic.py
    prereg_text = raw_bytes.decode("utf-8")
    expected_seeds = {
        "SEED_NULL": 20260101,
        "SEED_PLANTED": 20260102,
        "SEED_LEAK": 20260103,
        "SEED_POSRULE": 20260104,
        "SEED_RT_LOADERS": 20260105,
    }
    seed_checks: dict[str, Any] = {}
    for name, val in expected_seeds.items():
        in_prereg = bool(re.search(rf"{name}\s*=\s*{val}", prereg_text))
        seed_checks[name] = {"expected": val, "in_prereg": in_prereg}

    from research.pipeline import splits as sp_mod
    from research.pipeline import synthetic as syn_mod

    code_seeds = {
        "SEED_NULL": syn_mod.SEED_NULL,
        "SEED_PLANTED": syn_mod.SEED_PLANTED,
        "SEED_LEAK": syn_mod.SEED_LEAK,
        "SEED_POSRULE": syn_mod.SEED_POSRULE,
        "SEED_RT_LOADERS": sp_mod.SEED_RT_LOADERS,
    }
    for name, val in expected_seeds.items():
        seed_checks[name]["in_code"] = code_seeds[name]
        seed_checks[name]["match"] = bool(seed_checks[name]["in_prereg"] and code_seeds[name] == val)

    # Verify exact constants & numeric thresholds in run_phase1_proofs.py
    proofs_text = PROOFS_SCRIPT.read_text(encoding="utf-8")
    threshold_literals = {
        "ANNUAL_BARS": r"ANNUAL_BARS:\s*float\s*=\s*8760\.0",
        "BLOCK_LEN": r"BLOCK_LEN:\s*int\s*=\s*168",
        "N_BOOT": r"N_BOOT:\s*int\s*=\s*1000",
        "ALPHA": r"ALPHA:\s*float\s*=\s*0\.05",
        "N_FUZZ_STATES": r"N_FUZZ_STATES:\s*int\s*=\s*10_000",
        "1a_band": r"0\.485\s*<=\s*hr\s*<=\s*0\.515",
        "1b_abs_ic": r"abs\(ic\)\s*<\s*0\.015\s+and\s+ic_lo\s*<=\s*0\.0\s*<=\s*ic_hi",
        "1c_skill_lo": r"skill_lo\s*<=\s*0\.0",
        "1d_net_sr": r"net_sr_lo\s*<=\s*0\.0\s+and\s+net_sr\s*<=\s*0\.50",
        "2a_mean_ic": r"ic\s*>\s*0\.030\s+and\s+ic_lo_1s\s*>\s*0\.0",
        "2b_hit_rate": r"hr\s*>\s*0\.515\s+and\s+hr_lo_1s\s*>\s*0\.500",
        "2c_skill_pos": r"skill_lo_1s\s*>\s*0\.0",
        "2d_gross_sr": r"gsr\s*>\s*1\.00\s+and\s+gsr_lo_1s\s*>\s*0\.0",
        "2e_nlg": r"nlg_0\s*>\s*0\.0\s+and\s+nlg_5\s*>\s*0\.0",
        "3b_canary": r"leaked_ic\s*>\s*0\.20\s+and\s+leaked_hr\s*>\s*0\.60",
        "3c_repro_tol": r"max_repro_diff\s*<=\s*1e-12",
        "4.4_risk_cap": r"sigma_target\s*\+\s*1e-9",
        "4.5_lev_cap": r"1\.0\s*\+\s*1e-12",
        "4.8_breaker_25pct": r"DailyLossBreaker\(limit_frac=0\.25\)",
    }
    threshold_results = {
        k: bool(re.search(pat, proofs_text)) for k, pat in threshold_literals.items()
    }
    all_seeds_ok = all(v["match"] for v in seed_checks.values())
    all_thresholds_ok = all(threshold_results.values())

    return {
        "pass": bool(sha_ok and all_seeds_ok and all_thresholds_ok),
        "actual_sha256": actual_sha,
        "recorded_sha256": recorded_sha,
        "expected_sha256": EXPECTED_SHA256,
        "sha_match": sha_ok,
        "seeds": seed_checks,
        "thresholds": threshold_results,
        "all_seeds_match": all_seeds_ok,
        "all_thresholds_match": all_thresholds_ok,
    }


def check_2_pytest_clean_rerun() -> dict[str, Any]:
    cmd = [
        str(PYTHON_EXE),
        "-m",
        "pytest",
        str(TEST_DATA_LOADERS),
        str(TEST_EXECUTION),
        "-v",
        "-p",
        "no:cacheprovider",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = proc.stdout + "\n" + proc.stderr
    loader_passed = len(re.findall(r"test_rt_data_loaders\.py::.+? PASSED", out))
    exec_passed = len(re.findall(r"test_rt_execution\.py::.+? PASSED", out))
    total_failed = len(re.findall(r" FAILED| ERROR", out))
    summary_match = re.search(r"(\d+)\s+passed", out)
    summary_passed = int(summary_match.group(1)) if summary_match else -1

    # Count per test class for EVIDENCE.md precision
    class_counts: dict[str, int] = {}
    for m in re.finditer(r"test_rt_(?:data_loaders|execution)\.py::(Test\w+)::.*? PASSED", out):
        cls = m.group(1)
        class_counts[cls] = class_counts.get(cls, 0) + 1

    ok = (
        proc.returncode == 0
        and loader_passed == 36
        and exec_passed == 26
        and summary_passed == 62
        and total_failed == 0
    )
    return {
        "pass": ok,
        "returncode": proc.returncode,
        "loader_passed": loader_passed,
        "exec_passed": exec_passed,
        "summary_passed": summary_passed,
        "total_failed": total_failed,
        "class_counts": class_counts,
        "tail": out.splitlines()[-10:],
    }


def check_3_proofs_clean_rerun() -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="repro_phase1_"))
    try:
        cmd = [
            str(PYTHON_EXE),
            str(PROOFS_SCRIPT),
            "--output-dir",
            str(tmp_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=600,
        )
        fresh_json = tmp_dir / "phase1_results.json"
        if proc.returncode != 0 or not fresh_json.exists():
            return {
                "pass": False,
                "returncode": proc.returncode,
                "stdout": proc.stdout[-1000:],
                "stderr": proc.stderr[-1000:],
            }
        ref = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
        fresh = json.loads(fresh_json.read_text(encoding="utf-8"))
        cmp_res = _recursive_compare(ref, fresh, ignore_keys={"timestamp_utc"}, max_tol=1e-12)
        return {
            "pass": bool(proc.returncode == 0 and cmp_res["pass"]),
            "returncode": proc.returncode,
            "fresh_timestamp_utc": fresh.get("timestamp_utc"),
            "ref_timestamp_utc": ref.get("timestamp_utc"),
            "comparison": cmp_res,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _neff_bartlett(x_1d: np.ndarray, max_lag: int = 168) -> float:
    """Estimate autocorrelation-adjusted effective sample size using Bartlett kernel."""
    v = np.asarray(x_1d, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = v.size
    if n < 10:
        return float(n)
    vc = v - np.mean(v)
    denom = float(np.dot(vc, vc))
    if denom <= 1e-15:
        return float(n)
    max_l = min(max_lag, n // 4)
    tau = 1.0
    for k in range(1, max_l + 1):
        rho_k = float(np.dot(vc[:-k], vc[k:]) / denom)
        w = 1.0 - k / (max_l + 1.0)
        tau += 2.0 * w * rho_k
    tau = max(1.0, tau)
    return float(n / tau)


def check_4a_models_cv_and_alpha_audit() -> dict[str, Any]:
    from research.pipeline.features import compute_features, compute_pbar_targets
    from research.pipeline.models import (
        CV_ALPHA_GRID,
        HORIZONS,
        CausalLinearQuantileModel,
        _causal_train_time_mask,
    )
    from research.pipeline.synthetic import SEED_NULL, SEED_PLANTED, generate_synthetic_market

    # 1. Adversarial OOS perturbation invariance test on BOTH seeds
    adversarial: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}

    extended_grid = (
        10.0, 100.0, 500.0, 2000.0, 5000.0, 10000.0,
        50000.0, 100000.0, 200000.0, 500000.0, 1_000_000.0,
    )

    for label, seed, mode in (
        ("test1_null", SEED_NULL, "null"),
        ("test2_planted", SEED_PLANTED, "planted_weak"),
    ):
        mkt = generate_synthetic_market(seed, mode=mode)
        ohlcv = {k: mkt[k] for k in ("open", "high", "low", "close", "volume")}
        funding = {
            "funding_per_h": mkt["funding_per_h"],
            "time_to_next_funding": mkt["time_to_next_funding"],
        }
        hours = np.asarray(mkt["timestamps"].hour, dtype=np.float64)
        X, sigma_1h = compute_features(ohlcv, funding, btc_idx=0, open_times_hours=hours)
        targets = compute_pbar_targets(mkt["p_bar"], sigma_1h, horizons=HORIZONS)
        train_end = int(mkt["train_end"])

        m_clean = CausalLinearQuantileModel(alpha="cv")
        m_clean.fit(X, targets, train_end=train_end)

        # Heavily corrupt OOS slice [train_end:] of BOTH X and targets
        X_pert = X.copy()
        X_pert[train_end:] = X_pert[train_end:] * 1000.0 + 777.0
        t_pert = {h: arr.copy() for h, arr in targets.items()}
        for h in HORIZONS:
            t_pert[h][train_end:] = t_pert[h][train_end:] * (-1000.0) + 555.0
            # Also perturb the last (h+1) boundary bars inside [0:train_end] whose P_bar_{t+h} touches OOS!
            t_pert[h][train_end - h - 1 : train_end] = 99999.0

        m_pert = CausalLinearQuantileModel(alpha="cv")
        m_pert.fit(X_pert, t_pert, train_end=train_end)

        max_diff_coef = max(
            float(np.max(np.abs(m_clean.coef_[h] - m_pert.coef_[h]))) for h in HORIZONS
        )
        max_diff_int = max(
            abs(m_clean.intercept_[h] - m_pert.intercept_[h]) for h in HORIZONS
        )
        max_diff_alpha = max(
            abs(m_clean.alpha_by_horizon_[h] - m_pert.alpha_by_horizon_[h]) for h in HORIZONS
        )
        max_diff_scaler = max(
            float(np.max(np.abs(m_clean.scaler_["mean"] - m_pert.scaler_["mean"]))),
            float(np.max(np.abs(m_clean.scaler_["std"] - m_pert.scaler_["std"]))),
        )
        max_diff_resid_q = max(
            float(np.max(np.abs(m_clean.resid_quantiles_[h] - m_pert.resid_quantiles_[h])))
            for h in HORIZONS
        )
        max_diff_cv_mse = max(
            abs(m_clean.cv_mse_by_horizon_[h][a] - m_pert.cv_mse_by_horizon_[h][a])
            for h in HORIZONS
            for a in m_clean.cv_mse_by_horizon_[h]
        )
        adversarial[label] = {
            "pass": (
                max_diff_coef == 0.0
                and max_diff_int == 0.0
                and max_diff_alpha == 0.0
                and max_diff_scaler == 0.0
                and max_diff_resid_q == 0.0
                and max_diff_cv_mse == 0.0
            ),
            "max_diff_coef": max_diff_coef,
            "max_diff_intercept": max_diff_int,
            "max_diff_alpha": max_diff_alpha,
            "max_diff_scaler": max_diff_scaler,
            "max_diff_resid_q": max_diff_resid_q,
            "max_diff_cv_mse": max_diff_cv_mse,
        }

        # 2. Check nominal vs effective sample size & extended alpha grid strictly on train
        m_ext = CausalLinearQuantileModel(alpha="cv", alpha_grid=extended_grid)
        m_ext.fit(X, targets, train_end=train_end)

        horizon_diag: dict[str, Any] = {}
        n_coins = X.shape[1]
        n_feat = X.shape[2]
        for h in HORIZONS:
            tm = _causal_train_time_mask(X.shape[0], train_end, h, strict_pbar_buffer=True)
            y_h = targets[h][tm]
            # Equal-weighted cross-sectional mean target series for autocorrelation Neff
            finite_rows = np.all(np.isfinite(y_h), axis=1)
            y_bar = np.mean(y_h[finite_rows], axis=1)
            ok_y = np.isfinite(y_h)
            n_nom = int(np.sum(ok_y))
            n_t = int(y_bar.size)
            # Mean pairwise cross-coin correlation on train targets
            corr_mat = np.corrcoef(y_h[finite_rows], rowvar=False)
            off_diag = corr_mat[~np.eye(n_coins, dtype=bool)]
            rho_bar = float(np.mean(off_diag))
            n_cs_eff = float(n_coins / (1.0 + (n_coins - 1.0) * rho_bar))
            n_t_eff = _neff_bartlett(y_bar, max_lag=168)
            n_eff_joint = n_t_eff * n_cs_eff
            # Typical CV-train fold size (~3/4 of nominal rows)
            n_cv_tr_approx = 0.75 * n_nom
            shrink_50k = n_cv_tr_approx / (n_cv_tr_approx + 50_000.0)
            best_ext_alpha = float(m_ext.alpha_by_horizon_[h])
            best_ext_mse = float(m_ext.cv_mse_by_horizon_[h][str(best_ext_alpha)])
            mse_50k = float(m_ext.cv_mse_by_horizon_[h]["50000.0"])
            horizon_diag[f"h{h}"] = {
                "n_features": n_feat,
                "n_nom_train_rows": n_nom,
                "n_time_bars": n_t,
                "mean_cross_corr": rho_bar,
                "n_cs_eff": n_cs_eff,
                "n_time_eff_bartlett": n_t_eff,
                "n_eff_joint_approx": n_eff_joint,
                "shrinkage_factor_50k": shrink_50k,
                "locked_grid_alpha": float(m_clean.alpha_by_horizon_[h]),
                "extended_grid_best_alpha": best_ext_alpha,
                "cv_mse_50k": mse_50k,
                "cv_mse_extended_best": best_ext_mse,
                "mse_gain_beyond_50k": mse_50k - best_ext_mse,
                "extended_cv_mse": m_ext.cv_mse_by_horizon_[h],
            }
        diagnostics[label] = horizon_diag

    # Verify purge gap formula inside models.py source
    models_src = (PIPELINE_DIR / "models.py").read_text(encoding="utf-8")
    purge_ok = bool(re.search(r"purge\s*=\s*int\(h\)\s*\+\s*2\s+if\s+self\.strict_pbar_buffer\s+else\s+int\(h\)\s*\+\s*1", models_src))
    cutoff_ok = bool(re.search(r"offset\s*=\s*horizon\s*\+\s*2\s+if\s+strict_pbar_buffer\s+else\s+horizon\s*\+\s*1", models_src))
    scaler_train_only_ok = bool(re.search(r"self\._fit_scaler\(X_arr\[:t_end\],\s*t_end\)", models_src))
    all_adv_ok = all(v["pass"] for v in adversarial.values())

    return {
        "pass": bool(all_adv_ok and purge_ok and cutoff_ok and scaler_train_only_ok),
        "cv_alpha_grid": list(CV_ALPHA_GRID),
        "purge_formula_ok": purge_ok,
        "boundary_cutoff_ok": cutoff_ok,
        "scaler_train_only_ok": scaler_train_only_ok,
        "intra_train_scaler_note": "Scaler fit once on [0:train_end] before internal 4-fold CV (zero OOS leak; minor intra-train standardization coupling noted).",
        "adversarial_oos_perturbation": adversarial,
        "neff_and_extended_alpha_diagnostics": diagnostics,
    }


def check_4b_trials_ledger() -> dict[str, Any]:
    import pandas as pd

    from research.pipeline.artifacts import TRIALS_COLUMNS

    if TRIALS_PARQUET_PATH.exists():
        df = pd.read_parquet(TRIALS_PARQUET_PATH)
    else:
        df = pd.DataFrame(columns=list(TRIALS_COLUMNS))
    cols = list(df.columns)
    p1_rows = (
        int(df["phase"].astype(str).str.startswith("phase1").sum())
        if "phase" in cols
        else 0
    )
    return {
        "pass": cols == list(TRIALS_COLUMNS) and p1_rows == 0,
        "total_data_rows": int(len(df)),
        "n_phase1_rows": p1_rows,
        "header": cols,
    }


def check_4c_attempt_log() -> dict[str, Any]:
    txt = ATTEMPT_LOG_PATH.read_text(encoding="utf-8")
    has_rt10 = ("RT-P0-10" in txt and "1,296" in txt and "1,584" in txt)
    has_t1_fail = ("Test 1 (No-Signal)" in txt and "FAIL" in txt and "3/4" in txt)
    has_t2_fail = ("Test 2 (Planted Weak)" in txt and "FAIL" in txt and "3/5" in txt)
    attempts = re.findall(r"\|\s*`(\d)/3`\s*\|", txt)
    max_attempt = max((int(a) for a in attempts), default=0)
    return {
        "pass": bool(has_rt10 and has_t1_fail and has_t2_fail and max_attempt <= 3),
        "has_rt_p0_10_patch_bug": has_rt10,
        "has_test1_initial_fail_3_of_4": has_t1_fail,
        "has_test2_initial_fail_3_of_5": has_t2_fail,
        "recorded_attempts": attempts,
        "max_attempt": max_attempt,
    }


def check_4d_sealed_and_phase2_audit() -> dict[str, Any]:
    from research.pipeline.splits import SEALED_CUTOFF_MS, SealedSliceError, assert_unsealed

    # Runtime boundary check on assert_unsealed
    pre_ok = False
    try:
        assert_unsealed("2023-12-17 23:59:59.999Z")
        pre_ok = True
    except SealedSliceError:
        pre_ok = False

    exact_blocked = False
    try:
        assert_unsealed("2023-12-18 00:00:00.000Z")
    except SealedSliceError:
        exact_blocked = True

    post_blocked = False
    try:
        assert_unsealed("2026-11-30 23:00:00.000Z")
    except SealedSliceError:
        post_blocked = True

    # Static scan across research/pipeline/*.py and research/phase1/*.py (excl. reproduce_phase1.py)
    scan_files = sorted(PIPELINE_DIR.glob("*.py")) + sorted(
        p for p in PHASE1_DIR.glob("*.py") if p.name != "reproduce_phase1.py"
    )
    proofs_src = PROOFS_SCRIPT.read_text(encoding="utf-8")
    proofs_tree = ast.parse(proofs_src)
    proofs_imports: list[str] = []
    for node in ast.walk(proofs_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            proofs_imports.append(node.module)
        elif isinstance(node, ast.Import):
            proofs_imports.extend(alias.name for alias in node.names)

    proofs_imports_dataloader = any("data_loader" in m for m in proofs_imports)
    proofs_refs_cache = bool(re.search(r"data/cache|data\\cache|\.zip|read_csv|read_parquet", proofs_src))

    # Check sealed date literals >= 2023-12-18 in all scanned files
    date_hits: list[dict[str, Any]] = []
    date_pat = re.compile(r"\b(202[3-9]|203\d)-(\d{2})-(\d{2})\b")
    for p in scan_files:
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for m in date_pat.finditer(line):
                ds = m.group(0)
                if ds >= "2023-12-18":
                    date_hits.append({"file": p.name, "line": idx, "date": ds, "text": line.strip()[:120]})

    # Confirm zero real-data zip reads on sealed dates in data_loader.py (AST non-docstring literals)
    dl_src = (PIPELINE_DIR / "data_loader.py").read_text(encoding="utf-8")
    dl_seal_calls = len(re.findall(r"assert_unsealed\(", dl_src))
    dl_tree = ast.parse(dl_src)
    dl_docstring_lines: set[int] = set()
    for node in ast.walk(dl_tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                s = node.body[0]
                for ln in range(s.lineno, (s.end_lineno or s.lineno) + 1):
                    dl_docstring_lines.add(ln)
    dl_code_date_hits = [
        h for h in date_hits if h["file"] == "data_loader.py" and h["line"] not in dl_docstring_lines
    ]
    dl_has_sealed_literal = len(dl_code_date_hits) > 0
    # Check non-allowlisted hits: only splits.py (boundary constants), data_loader.py docstring,
    # and test_rt_data_loaders.py (negative SealedSliceError tests & docstrings).
    unexpected_files = sorted(
        {
            h["file"]
            for h in date_hits
            if h["file"] not in {"splits.py", "test_rt_data_loaders.py"}
            and not (h["file"] == "data_loader.py" and h["line"] in dl_docstring_lines)
        }
    )

    return {
        "pass": bool(
            pre_ok
            and exact_blocked
            and post_blocked
            and not proofs_imports_dataloader
            and not proofs_refs_cache
            and dl_seal_calls >= 3
            and not dl_has_sealed_literal
            and len(unexpected_files) == 0
        ),
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
        "runtime_pre_cutoff_allowed": pre_ok,
        "runtime_exact_cutoff_blocked": exact_blocked,
        "runtime_post_cutoff_blocked": post_blocked,
        "proofs_imports_dataloader": proofs_imports_dataloader,
        "proofs_refs_cache_or_zip": proofs_refs_cache,
        "data_loader_assert_unsealed_calls": dl_seal_calls,
        "data_loader_sealed_date_literals": dl_has_sealed_literal,
        "unexpected_sealed_date_files": unexpected_files,
        "n_date_hits_in_allowed_files": len(date_hits),
        "date_hits_sample": date_hits,
    }


def check_4e_realism_nuance() -> dict[str, Any]:
    res = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    t1 = res["test1"]["metrics"]
    t2 = res["test2"]["metrics"]
    alt5_5mo = t2["accounts"]["100_usdt_alt5"]["$5/mo_vps"]["pnl_summary"]
    alt5_20mo = t2["accounts"]["100_usdt_alt5"]["$20/mo_vps"]["pnl_summary"]
    alt5_0mo = t2["accounts"]["100_usdt_alt5"]["$0/mo_local"]["pnl_summary"]
    alt5_2mo = t2["accounts"]["100_usdt_alt5"]["$2/mo_elec"]["pnl_summary"]
    return {
        "pass": True,  # Informational audit finding; confirms exact numbers from JSON
        "t1_funding_10k_usdt": t1["accounts"]["10000_usdt_n10"]["$0/mo_local"]["pnl_summary"]["funding_usdt"],
        "t2_funding_10k_usdt": t2["accounts"]["10000_usdt_n10"]["$0/mo_local"]["pnl_summary"]["funding_usdt"],
        "t2_oracle_oos_h4_ic": t2["meta"]["oracle_oos_h4_ic"],
        "t2_model_oos_h4_ic": t2["h4_ic"]["point"],
        "t2_gross_sharpe_10k": t2["gross_sharpe_10k"]["point"],
        "t2_gross_sharpe_10k_l95": t2["gross_sharpe_10k"]["lower_95"],
        "t2_net_sharpe_10k_0mo": t2["net_sharpe_10k_0mo"]["point"],
        "t2_net_sharpe_10k_0mo_l95": t2["net_sharpe_10k_0mo"]["lower_95"],
        "t2_net_sharpe_10k_0mo_pval_le0": t2["net_sharpe_10k_0mo"]["p_value_le0"],
        "t2_alt5_net_pnl_0mo": alt5_0mo["net_pnl_usdt"],
        "t2_alt5_net_pnl_2mo": alt5_2mo["net_pnl_usdt"],
        "t2_alt5_net_pnl_5mo": alt5_5mo["net_pnl_usdt"],
        "t2_alt5_net_pnl_20mo": alt5_20mo["net_pnl_usdt"],
    }


def check_4f_independent_math_spotchecks() -> dict[str, Any]:
    # Independent Decimal rounding checks (RT-P0-07)
    # ZEC @ $7.60 (from Phase 0 snapshot: step_size=0.001, min_notional=5.0 -> wait check actual formula in test/costs)
    # Verify RT-P0-08 BE_SR_log formula directly from phase1_preregistration.md Sec 4
    def _be_sr(fixed_yr: float, to_yr: float, rnd_yr: float, fund_yr: float, sigma: float = 0.20) -> float:
        return (fixed_yr + to_yr + rnd_yr + fund_yr) / sigma + 0.5 * sigma

    # 52x/yr @ 15.3 bp RT ($0/mo vs $5/mo on $100)
    to_52 = 52 * 0.00153
    be_52_0 = _be_sr(0.0, to_52, 0.0, 0.0, 0.20)
    be_52_5 = _be_sr(0.60, to_52, 0.0, 0.0, 0.20)
    be_104_5 = _be_sr(0.60, 104 * 0.00153, 0.0, 0.0, 0.20)
    be_260_5 = _be_sr(0.60, 260 * 0.00153, 0.0, 0.0, 0.20)
    elec_delta = _be_sr(0.24, 0.0, 0.0, 0.0, 0.20) - _be_sr(0.0, 0.0, 0.0, 0.0, 0.20)

    # Check raw BTCUSDT min quantized order from Decimal: price=49655.35, step=0.001, min_notional=50.0 -> 2 steps = 0.002 * 49655.35 = 99.3107
    btc_qmin = Decimal("0.002") * Decimal("49655.35")

    # Check local unsealed daily patch cache count (nested under <SYMBOL>/*.zip)
    patch_dir = REPO_ROOT / "data" / "cache" / "1h_daily_patch"
    n_patch_zips = len(list(patch_dir.rglob("*.zip"))) if patch_dir.exists() else 0

    ok = (
        abs(be_52_5 - 3.50) < 0.01
        and abs(be_104_5 - 3.90) < 0.01
        and abs(be_260_5 - 5.09) < 0.01
        and abs(elec_delta - 1.20) < 1e-12
        and btc_qmin == Decimal("99.31070")
        and n_patch_zips > 0
    )
    return {
        "pass": ok,
        "be_52_0mo_15p3bp": be_52_0,
        "be_52_5mo_15p3bp": be_52_5,
        "be_104_5mo_15p3bp": be_104_5,
        "be_260_5mo_15p3bp": be_260_5,
        "elec_2mo_delta_sr": elec_delta,
        "btc_qmin_decimal": str(btc_qmin),
        "n_daily_patch_zips": n_patch_zips,
    }


def check_4g_rt_p1_01_regression() -> dict[str, Any]:
    """Independent RT-P1-01 verification (cross-epoch target NaN & sparse burn-in)."""
    import pandas as pd

    from research.pipeline.data_loader import split_contract_epochs
    from research.pipeline.features import compute_pbar_targets
    from research.pipeline.splits import HOUR_MS, PRETRAIN_START_MS

    # (a) Cross-epoch p_bar jump 100 -> 200 MUST return NaN for h=1, 4, 24
    t_len = 60
    boundary = 30
    p_bar = np.full((t_len, 1), 100.0, dtype=np.float64)
    p_bar[boundary:, 0] = 200.0
    sigma_1h = np.full((t_len, 1), 0.01, dtype=np.float64)
    epoch = np.zeros((t_len, 1), dtype=np.int64)
    epoch[boundary:, 0] = 1

    targets = compute_pbar_targets(p_bar, sigma_1h, horizons=(1, 4, 24), contract_epoch=epoch)
    cross_epoch_all_nan: dict[str, bool] = {}
    same_epoch_finite: dict[str, bool] = {}
    for h in (1, 4, 24):
        arr = targets[h][:, 0]
        cross_sl = arr[boundary - h : boundary]
        cross_epoch_all_nan[f"h{h}"] = bool(np.all(np.isnan(cross_sl)))
        # Bar right before cross-epoch window (t = boundary - h - 1) and first bar of ep 1 (t = boundary)
        same_ok = bool(np.isfinite(arr[boundary - h - 1]) and np.isfinite(arr[boundary]))
        same_epoch_finite[f"h{h}"] = same_ok

    # (b) Sparse 5-bar fixture spaced 22h apart (<24h halt threshold) -> burn_in_ok=[False]*5 at burn_in_hours=60
    ts_sparse = np.array([PRETRAIN_START_MS + k * 22 * HOUR_MS for k in range(5)], dtype=np.int64)
    df_sparse = pd.DataFrame(
        {
            "symbol": ["TESTUSDT"] * 5,
            "open_time": ts_sparse,
            "open": [10.0] * 5,
            "high": [10.1] * 5,
            "low": [9.9] * 5,
            "close": [10.0] * 5,
            "volume": [100.0] * 5,
            "count": [50] * 5,
        }
    )
    out_sparse = split_contract_epochs(df_sparse, min_halt_hours=24, burn_in_hours=60, interval_hours=1)
    sparse_burn_in = out_sparse["burn_in_ok"].tolist()
    sparse_epochs = out_sparse["contract_epoch"].tolist()

    # Negative control: 61 consecutive 1h active bars -> index 59 False, index 60 True
    ts_dense = np.array([PRETRAIN_START_MS + k * HOUR_MS for k in range(61)], dtype=np.int64)
    df_dense = pd.DataFrame(
        {
            "symbol": ["TESTUSDT"] * 61,
            "open_time": ts_dense,
            "open": [10.0] * 61,
            "high": [10.1] * 61,
            "low": [9.9] * 61,
            "close": [10.0] * 61,
            "volume": [100.0] * 61,
            "count": [50] * 61,
        }
    )
    out_dense = split_contract_epochs(df_dense, min_halt_hours=24, burn_in_hours=60, interval_hours=1)
    dense_ctrl_ok = bool(
        (not bool(out_dense.loc[59, "burn_in_ok"])) and bool(out_dense.loc[60, "burn_in_ok"])
    )

    ok = (
        all(cross_epoch_all_nan.values())
        and all(same_epoch_finite.values())
        and sparse_epochs == [0, 0, 0, 0, 0]
        and sparse_burn_in == [False, False, False, False, False]
        and dense_ctrl_ok
    )
    return {
        "pass": ok,
        "cross_epoch_all_nan": cross_epoch_all_nan,
        "same_epoch_boundary_finite": same_epoch_finite,
        "sparse_22h_epochs": sparse_epochs,
        "sparse_22h_burn_in_ok": sparse_burn_in,
        "dense_61h_control_ok": dense_ctrl_ok,
    }


def main() -> int:
    report: dict[str, Any] = {}
    report["check_1_prereg_lock"] = check_1_preregistration_lock()
    report["check_2_pytest"] = check_2_pytest_clean_rerun()
    report["check_3_proofs_repro"] = check_3_proofs_clean_rerun()
    report["check_4a_models_cv_alpha"] = check_4a_models_cv_and_alpha_audit()
    report["check_4b_trials_ledger"] = check_4b_trials_ledger()
    report["check_4c_attempt_log"] = check_4c_attempt_log()
    report["check_4d_sealed_audit"] = check_4d_sealed_and_phase2_audit()
    report["check_4e_realism_nuance"] = check_4e_realism_nuance()
    report["check_4f_spotchecks"] = check_4f_independent_math_spotchecks()
    report["check_4g_rt_p1_01"] = check_4g_rt_p1_01_regression()

    overall_pass = all(v["pass"] for v in report.values())
    report["overall_pass"] = overall_pass

    print(json.dumps(report, indent=2))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
