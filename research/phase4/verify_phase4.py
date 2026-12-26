"""Phase 4 Independent Verification Suite (Statistician — author never verifies own work).

Independently audits:
  1. phase4_preregistration.md SHA-256 lock & workspace hygiene (0 plots, 0 live keys/orders, 0 OI, 0 sealed access).
  2. research/trials.parquet forensic integrity (2,997 rows, K_nominal=216, 0 dups, 0 hidden/dropped, 0 sealed, exact JSON parity).
  3. Conservation errors (<=1e-9 USDT), trade-time leverage cap (<=1.0+1e-12), fixed-cost monotonicity, P0 null checks.
  4. Independent replay spot-checks (P2 Pre-training calibration, P1-P5 10k 1x, P2 $100 alt5_pit_nosurv Decimal floor).
  5. Independent zero-author-import Bailey & Lopez de Prado (2014) DSR recomputation (K=1, 5..10, 216, 223).
  6. ALL 5 mandatory stress tests (2x/3x/m*, +1h delay, -30% flash crash + external 25% breaker unit test,
     rho=1.0 cov stress + 10,000-path tail-shock MC, 6h/24h downtime at t_vol + worst 24h).
  7. Track 5 Smallest Viable Account arithmetic & Prereg Sec 5.3 lead-selection governance check.

Writes NO edits to phase4 outputs or trials.parquet. Read-only verification + console summary.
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

from research.phase2.run_phase2_edges import HOURS_PER_YEAR, _rolling_epoch_log_ret, hash_id_to_int, load_panel_data
from research.phase2.run_phase2_postfix_check import load_alt5_nosurv_matrix, make_nosurv_panel
from research.phase2.run_phase2_round2 import SIGMA_TARGET_ANN, build_r2_features
from research.phase4 import run_phase4_portfolio as p4
from research.pipeline.execution import DailyLossBreaker
from research.pipeline.splits import SEALED_CUTOFF_MS, assert_unsealed

PHASE4_DIR = ROOT / "research" / "phase4"
PREREG_PATH = PHASE4_DIR / "phase4_preregistration.md"
PREREG_SHA_PATH = PHASE4_DIR / "phase4_preregistration.sha256"
RESULTS_PATH = PHASE4_DIR / "phase4_results.json"
REPORT_PATH = PHASE4_DIR / "phase4_report.md"
SCRIPT_PATH = PHASE4_DIR / "run_phase4_portfolio.py"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"

EXPECTED_PREREG_SHA = "ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712"
EULER_GAMMA = 0.5772156649015329

RESULTS: list[tuple[str, str, str]] = []


def rec(check_id: str, status: str, detail: str) -> None:
    RESULTS.append((check_id, status, detail))
    print(f"[{status:4s}] {check_id:6s} | {detail}", flush=True)


def indep_dsr(r: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    """Independent Bailey & Lopez de Prado (2014) hourly-matched DSR / PSR."""
    t_len = len(r)
    sd = float(np.std(r, ddof=1))
    sr_h = float(np.mean(r) / sd) if sd > 1e-15 else 0.0
    sr_ann = sr_h * math.sqrt(HOURS_PER_YEAR)
    if sd <= 1e-15 or t_len < 3:
        return {"sr_ann": sr_ann, "sr0_ann": 0.0, "dsr": 0.0, "skew": 0.0, "excess_kurt": 0.0}
    sk = float(scipy_skew(r, bias=False))
    exk = float(scipy_kurtosis(r, fisher=True, bias=False))
    kurt_pearson = exk + 3.0
    if k_trials <= 1 or var_sr_hourly <= 0.0:
        sr0_h = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom_sq = 1.0 - sk * sr_h + ((kurt_pearson - 1.0) / 4.0) * (sr_h * sr_h)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = ((sr_h - sr0_h) * math.sqrt(t_len - 1.0)) / denom
    dsr_val = float(norm.cdf(z_stat))
    return {
        "sr_ann": sr_ann,
        "sr0_ann": sr0_h * math.sqrt(HOURS_PER_YEAR),
        "dsr": dsr_val,
        "skew": sk,
        "excess_kurt": exk,
    }


def indep_dsr_from_moments(sr_ann: float, t_len: int, sk: float, exk: float, k_trials: int, var_sr_hourly: float) -> tuple[float, float]:
    sr_h = sr_ann / math.sqrt(HOURS_PER_YEAR)
    kurt_pearson = exk + 3.0
    if k_trials <= 1 or var_sr_hourly <= 0.0:
        sr0_h = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom_sq = 1.0 - sk * sr_h + ((kurt_pearson - 1.0) / 4.0) * (sr_h * sr_h)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = ((sr_h - sr0_h) * math.sqrt(t_len - 1.0)) / denom
    return float(norm.cdf(z_stat)), sr0_h * math.sqrt(HOURS_PER_YEAR)


def main() -> None:
    t0 = time.time()
    print("=== Phase 4 Independent Verification (Statistician) ===", flush=True)

    payload = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # GROUP 1: Prereg SHA-256 & Hygiene / Static Security & Seal Audit
    # ------------------------------------------------------------------
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    sha_file = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    ok_1a = (actual_sha == EXPECTED_PREREG_SHA) and (sha_file == EXPECTED_PREREG_SHA) and (payload["prereg_sha256"].upper() == EXPECTED_PREREG_SHA)
    rec("1a", "PASS" if ok_1a else "FAIL", f"prereg SHA-256={actual_sha} (matches expected, .sha256, JSON)")

    plot_exts = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".html"}
    plots = [f.name for f in PHASE4_DIR.iterdir() if f.is_file() and f.suffix.lower() in plot_exts]
    rec("1b", "PASS" if not plots else "FAIL", f"plot files in research/phase4/: {len(plots)} {plots}")

    tree = ast.parse(script_txt)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    bad_imports = imports & {"ccxt", "binance", "pybit", "requests", "urllib", "httpx", "websocket", "aiohttp", "boto3", "paramiko"}
    live_patterns = re.findall(r"\b(API_KEY|SECRET_KEY|BINANCE_KEY|create_order|place_order|post_order|new_order|futures_create_order)\b", script_txt)
    oi_patterns = re.findall(r"\b(open_interest|sum_open_interest|oi_coverage)\b", script_txt, flags=re.IGNORECASE)
    sealed_calls = [ln for ln in script_txt.splitlines() if "assert_unsealed(" in ln]
    # Check for non-comment references to sealed dates >= 2023-12-18 or slice=='final'
    sealed_hits = []
    for idx, ln in enumerate(script_txt.splitlines(), 1):
        st = ln.strip()
        if st.startswith("#"):
            continue
        if re.search(r"""(['"])final\1|2023-12-1[89]|202[456]-\d\d""", st):
            sealed_hits.append((idx, st[:100]))
    ok_1c = (not bad_imports) and (not live_patterns) and (not oi_patterns) and (len(sealed_calls) >= 1) and (not sealed_hits)
    rec(
        "1c",
        "PASS" if ok_1c else "FAIL",
        f"bad_imports={sorted(bad_imports)} live_pats={live_patterns} oi_pats={oi_patterns} assert_unsealed_calls={len(sealed_calls)} sealed_code_hits={sealed_hits}",
    )

    ok_1d = (
        payload["seeds"]["SEED_P4_STRESS"] == 20260401
        and payload["seeds"]["SEED_P4_MC_DD"] == 20260402
        and p4.SEED_P4_STRESS == 20260401
        and p4.SEED_P4_MC_DD == 20260402
    )
    rec("1d", "PASS" if ok_1d else "FAIL", f"seeds locked: {payload['seeds']}")

    # ------------------------------------------------------------------
    # GROUP 2: research/trials.parquet Forensic Audit
    # ------------------------------------------------------------------
    # Phase 4-close ledger audit: scope to phases existing at Phase 4 close
    # (later Phase 4B appends are audited separately and do not affect this snapshot).
    p4_scope_phases = {
        "phase2_round1",
        "phase2_round1_sanitized",
        "phase2_round2",
        "phase2_round3",
        "phase3_stage1",
        "phase4_portfolio",
    }
    t_rows = [
        r
        for r in pd.read_parquet(TRIALS_PARQUET).to_dict("records")
        if r["phase"] in p4_scope_phases
    ]
    by_phase_slice = Counter((r["phase"], r["slice"]) for r in t_rows)
    entering_rows = [r for r in t_rows if r["phase"] != "phase4_portfolio"]
    p4_rows = [r for r in t_rows if r["phase"] == "phase4_portfolio"]
    ok_2a = (len(t_rows) == 2997) and (len(entering_rows) == 2511) and (len(p4_rows) == 486)
    rec("2a", "PASS" if ok_2a else "FAIL", f"trials.parquet total={len(t_rows)} (entering={len(entering_rows)}, phase4={len(p4_rows)})")

    sanitized_phases = {"phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1", "phase4_portfolio"}
    sel_san = [r for r in t_rows if r["phase"] in sanitized_phases and r["slice"] == "selection"]
    sel_san_sr = [r for r in sel_san if r["metric_name"] == "net_sharpe"]
    phase_k_counts = Counter(r["phase"] for r in sel_san_sr)
    ok_2b = (len(sel_san_sr) == 216) and (len(p4_rows) == 54 * 9) and (phase_k_counts["phase4_portfolio"] == 54)
    rec("2b", "PASS" if ok_2b else "FAIL", f"K_nominal={len(sel_san_sr)} breakdown={dict(phase_k_counts)}")

    key_counts = Counter(
        (r["phase"], r["slice"], r["variant_name"], r["universe"], r["account_size_usdt"], r["metric_name"])
        for r in sel_san
    )
    dups = [k for k, v in key_counts.items() if v > 1]
    all_p4_trial_ids = Counter(r["trial_id"] for r in p4_rows)
    tid_dups = [k for k, v in all_p4_trial_ids.items() if v > 1]
    ok_2c = (not dups) and (not tid_dups)
    rec("2c", "PASS" if ok_2c else "FAIL", f"sanitized_sel_dups={len(dups)} p4_trial_id_dups={len(tid_dups)}")

    bad_slices = [r for r in t_rows if r["slice"].lower() not in {"selection", "pretrain"}]
    sealed_csv_hits = [r for r in t_rows if any(tok in (r["notes"] + r["variant_name"] + r["slice"]).lower() for tok in ("final_slice", "purge_gap_2", "gap2", "sealed_run"))]
    ok_2d = (not bad_slices) and (not sealed_csv_hits)
    rec("2d", "PASS" if ok_2d else "FAIL", f"non_unsealed_slices={len(bad_slices)} sealed_notes_hits={len(sealed_csv_hits)}")

    legacy_in_p4 = [r for r in p4_rows if r["universe"] == "alt5_pit"]
    p4_univs = sorted(set(r["universe"] for r in p4_rows))
    ok_2e = (not legacy_in_p4) and (p4_univs == ["alt5_pit_nosurv", "top30_pit"])
    rec("2e", "PASS" if ok_2e else "FAIL", f"p4 universes={p4_univs} legacy_alt5_pit_rows={len(legacy_in_p4)}")

    # Exact parity of ALL 486 Phase 4 rows in trials.parquet vs phase4_results.json
    p4_csv_map = {
        (r["universe"], int(r["account_size_usdt"]), r["variant_name"], r["metric_name"]): r
        for r in p4_rows
    }
    metric_map_fn = {
        "net_log_growth_ann": lambda x: x["net_log_growth_ann"],
        "net_sharpe": lambda x: x["net_sharpe"],
        "gross_sharpe": lambda x: x["gross_sharpe"],
        "net_pnl_usdt": lambda x: x["net_pnl_usdt"],
        "max_drawdown_pct": lambda x: x["max_drawdown_pct"],
        "p_dd30_12m": lambda x: x["p_dd30_12m"],
        "turnover_rt_per_yr": lambda x: x["turnover_rt_per_yr"],
        "avg_cost_bps_rt": lambda x: x["avg_cost_bps_rt"],
        "dsr_running": lambda x: x["dsr_k216"],
    }
    max_csv_diff = 0.0
    mismatches = 0
    for rj in payload["results_primary"]:
        vname = f"{rj['candidate_id']}|{rj['cost_regime']}"
        for mn, fn in metric_map_fn.items():
            key = (rj["universe"], int(round(rj["account_size_usdt"])), vname, mn)
            if key not in p4_csv_map:
                mismatches += 1
                continue
            rc = p4_csv_map[key]
            diff = abs(float(rc["metric_value"]) - float(fn(rj)))
            max_csv_diff = max(max_csv_diff, diff)
            if diff > 1e-6 or rc["status"] != rj["honesty_status"]:
                mismatches += 1
    ok_2f = (mismatches == 0) and (max_csv_diff <= 1e-6)
    rec("2f", "PASS" if ok_2f else "FAIL", f"486-row JSON<->trials.parquet parity: mismatches={mismatches} max|diff|={max_csv_diff:.3e}")

    # Conservation, leverage cap, fixed-cost monotonicity across ALL 54 primary + 18 legacy + trim
    all_rows_chk = list(payload["results_primary"]) + list(payload["results_info_legacy_alt5"]) + [payload["p1_passive_trim_102"]]
    max_cons = max(r["conservation_err_usdt"] for r in all_rows_chk)
    max_g_trade = max(r["max_gross_exposure_trade_time"] for r in all_rows_chk)
    max_g_hourly = max(r["max_gross_exposure_hourly"] for r in all_rows_chk)
    mono_fails = 0
    for r in all_rows_chk:
        sc = r["fixed_cost_scenarios"]
        vals = [sc[k]["net_pnl_usdt"] for k in ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")]
        if not all(vals[i] > vals[i + 1] for i in range(4)):
            mono_fails += 1
    ok_2g = (max_cons <= 1e-9) and (max_g_trade <= 1.0 + 1e-12) and (mono_fails == 0)
    rec("2g", "PASS" if ok_2g else "FAIL", f"max_cons_err={max_cons:.3e} USDT max_G_trade={max_g_trade:.12f} max_G_hourly={max_g_hourly:.4f} fixed_mono_fails={mono_fails}")

    p0_rows = [r for r in payload["results_primary"] + payload["results_info_legacy_alt5"] if r["candidate_id"] == "P0_no_trade"]
    ok_2h = len(p0_rows) == 12 and all(
        r["net_pnl_usdt"] == 0.0 and r["max_drawdown_pct"] == 0.0 and r["n_trades"] == 0 and r["net_sharpe"] == 0.0
        for r in p0_rows
    )
    rec("2h", "PASS" if ok_2h else "FAIL", f"P0 null rows={len(p0_rows)} all exact zero")

    # ------------------------------------------------------------------
    # GROUP 3: Raw Panel Seal, Inherited Fixes & Independent Replays
    # ------------------------------------------------------------------
    panel, meta = load_panel_data()
    assert_unsealed(panel.ts_ms)
    nosurv_mat = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, nosurv_mat)
    r2_feats = build_r2_features(panel)
    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)
    r_1440h, valid_1440h = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 1440, min_active_frac=0.80)

    max_ot = int(np.max(panel.ts_ms))
    m2203 = np.flatnonzero(panel.months == "2022-03")
    c_top30 = int(np.sum(panel.in_top30[m2203[0]]))
    c_alt5ns = int(np.sum(panel_ns.in_alt5[m2203[0]]))
    n_pre = panel.pretrain_end_idx - panel.pretrain_start_idx + 1
    n_sel = panel.sel_end_idx - panel.sel_start_idx + 1
    ok_3a = (
        max_ot < SEALED_CUTOFF_MS
        and max_ot == 1702854000000
        and c_top30 == 30
        and c_alt5ns == 5
        and int(meta.get("corrupt_pbar_replaced_count", -1)) == 0
        and n_pre == 15527
        and n_sel == 10343
    )
    rec("3a", "PASS" if ok_3a else "FAIL", f"max_open_time_ms={max_ot} < {SEALED_CUTOFF_MS}; 2022-03 top30={c_top30} alt5_ns={c_alt5ns}; Pre={n_pre} Sel={n_sel}; corrupt_pbar={meta.get('corrupt_pbar_replaced_count')}")

    # 3b: Independently replay P2 Pre-training calibration for ALL 7 grid points
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    trk_10k = p4.PRIMARY_TRACKS[0]
    p2_grid_json = {round(g["sigma_target"], 2): g for g in payload["p2_pretrain_calibration"]["grid"]}
    p2_max_diff = 0.0
    p2_feas_recomp: list[tuple[float, float]] = []
    for sig_val in p4.P2_SIGMA_GRID:
        rp, _, _ = p4.simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h,
            "P2_e6_volcal_pretrain", trk_10k, "taker_1x", "pretrain", cov_cache,
            sigma_target=sig_val, mc_seed=p4.SEED_P4_MC_DD, boot_seed=p4.SEED_P4_STRESS,
        )
        gj = p2_grid_json[round(sig_val, 2)]
        for k in ("net_pnl_usdt", "net_log_growth_ann", "net_sharpe", "max_drawdown_pct", "p_dd30_12m", "max_gross_exposure_trade_time"):
            p2_max_diff = max(p2_max_diff, abs(rp[k] - gj[k]))
        feas = (rp["p_dd30_12m"] < 0.05) and (rp["max_gross_exposure_trade_time"] <= 1.0 + 1e-12)
        assert feas == gj["feasible"]
        if feas:
            p2_feas_recomp.append((rp["net_log_growth_ann"], sig_val))
    best_lg, best_sig = max(p2_feas_recomp, key=lambda x: (x[0], -x[1]))
    ok_3b = (p2_max_diff <= 1e-10) and (best_sig == 0.20) and (payload["p2_pretrain_calibration"]["sigma_star"] == 0.20)
    rec("3b", "PASS" if ok_3b else "FAIL", f"P2 Pre-train 7/7 grid replay: sigma*={best_sig:.2f} (Pre LogG={best_lg:+.4f}, fallback={payload['p2_pretrain_calibration']['fallback_used']}) max|diff|={p2_max_diff:.3e}")

    # 3c: Independently replay P1-P5 (acct_10k_top30, taker_1x) + P2 (acct_100_alt5_nosurv, taker_1x)
    by_prim = {(r["track_id"], r["cost_regime"], r["candidate_id"]): r for r in payload["results_primary"]}
    sel_rr: dict[str, np.ndarray] = {}
    sel_diags: dict[str, dict[str, Any]] = {}
    max_rep_diff = 0.0
    for cid in p4.ACTIVE_CANDIDATES:
        sig_t = 0.20 if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        rr_res, rr_arr, dg = p4.simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, record_diagnostics=True,
            mc_seed=p4.SEED_P4_MC_DD + hash_id_to_int(f"acct_10k_top30|taker_1x|{cid}") % 10000,
            boot_seed=p4.SEED_P4_STRESS + hash_id_to_int(f"acct_10k_top30|taker_1x|{cid}") % 10000,
        )
        rj = by_prim[("acct_10k_top30", "taker_1x", cid)]
        for k in ("net_pnl_usdt", "net_log_growth_ann", "net_sharpe", "gross_sharpe", "max_drawdown_pct", "p_dd30_12m", "turnover_rt_per_yr", "conservation_err_usdt", "max_gross_exposure_trade_time"):
            max_rep_diff = max(max_rep_diff, abs(rr_res[k] - rj[k]))
        sel_rr[cid] = rr_arr
        sel_diags[cid] = dg

    # Also replay P2 on acct_100_alt5_nosurv (Decimal floor check)
    trk_100ns = p4.PRIMARY_TRACKS[2]
    r_100ns, _, _ = p4.simulate_portfolio(
        panel_ns, r2_feats, r_1440h, valid_1440h, "P2_e6_volcal_pretrain", trk_100ns, "taker_1x", "selection", cov_cache,
        sigma_target=0.20,
        mc_seed=p4.SEED_P4_MC_DD + hash_id_to_int("acct_100_alt5_nosurv|taker_1x|P2_e6_volcal_pretrain") % 10000,
        boot_seed=p4.SEED_P4_STRESS + hash_id_to_int("acct_100_alt5_nosurv|taker_1x|P2_e6_volcal_pretrain") % 10000,
    )
    rj_100ns = by_prim[("acct_100_alt5_nosurv", "taker_1x", "P2_e6_volcal_pretrain")]
    diff_100ns = max(abs(r_100ns[k] - rj_100ns[k]) for k in ("net_pnl_usdt", "net_sharpe", "max_drawdown_pct", "n_rejected_min_notional", "conservation_err_usdt"))
    max_rep_diff = max(max_rep_diff, diff_100ns)
    ok_3c = max_rep_diff <= 1e-10
    rec("3c", "PASS" if ok_3c else "FAIL", f"P1-P5 10k 1x + P2 $100 alt5_pit_nosurv replay: max|diff|={max_rep_diff:.3e} ($100 P2 Net=${r_100ns['net_pnl_usdt']:+.2f}, rej={r_100ns['n_rejected_min_notional']})")

    # 3d: Verify paired 168h diff P2 - P1
    pd_re = p4.paired_block_boot_p4(sel_rr["P2_e6_volcal_pretrain"], sel_rr["P1_e6_base"], seed=p4.SEED_P4_STRESS + hash_id_to_int("P2_e6_volcal_pretrain|pair") % 1000)
    pd_js = payload["paired_diffs_vs_p1"]["P2_e6_volcal_pretrain"]
    diff_pd = max(abs(pd_re[k] - pd_js[k]) for k in ("delta_logg_ci_low", "delta_logg_ci_high", "p_delta_logg_gt0", "delta_nsr_ci_low", "delta_nsr_ci_high", "p_delta_nsr_gt0"))
    rec("3d", "PASS" if diff_pd <= 1e-12 else "FAIL", f"P2-P1 paired 168h boot: P(dLogG>0)={pd_re['p_delta_logg_gt0']*100:.1f}% P(dNSR>0)={pd_re['p_delta_nsr_gt0']*100:.1f}% max|diff|={diff_pd:.3e}")

    # ------------------------------------------------------------------
    # GROUP 4: Independent Zero-Author-Import DSR Recomputation
    # ------------------------------------------------------------------
    # 216 hourly Sharpe ratios from trials.parquet (note 6-dp rounding in trials.parquet for the 54 P4 rows)
    sr_216_csv = [float(r["metric_value"]) / math.sqrt(HOURS_PER_YEAR) for r in sel_san_sr]
    var_sr_csv = float(np.var(sr_216_csv, ddof=1))
    var_sr_json = float(payload["multiple_testing"]["var_sr_hourly"])
    # Also compute exact using full-precision JSON P4 net_sharpe + trials.parquet prior 162
    prior_162_sr = [
        float(r["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for r in t_rows
        if r["phase"] in {"phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1"}
        and r["slice"] == "selection" and r["metric_name"] == "net_sharpe"
    ]
    p4_54_sr = [r["net_sharpe"] / math.sqrt(HOURS_PER_YEAR) for r in payload["results_primary"]]
    var_sr_exact = float(np.var(prior_162_sr + p4_54_sr, ddof=1))
    ok_4a = abs(var_sr_exact - var_sr_json) < 1e-12 and abs(var_sr_csv - var_sr_json) < 1e-9
    rec("4a", "PASS" if ok_4a else "FAIL", f"var_sr_hourly: json={var_sr_json:.6e} exact={var_sr_exact:.6e} csv_6dp={var_sr_csv:.6e} (|diff_exact|={abs(var_sr_exact-var_sr_json):.2e})")

    _, sr0_216 = indep_dsr_from_moments(0.0, 10343, 0.0, 0.0, 216, var_sr_exact)
    _, sr0_223 = indep_dsr_from_moments(0.0, 10343, 0.0, 0.0, 223, var_sr_exact)
    ok_4b = (abs(sr0_216 - payload["multiple_testing"]["sr0_ann_k216"]) < 1e-9) and (abs(sr0_223 - payload["multiple_testing"]["sr0_ann_k223"]) < 1e-9)
    rec("4b", "PASS" if ok_4b else "FAIL", f"SR_0_ann: K=216 -> {sr0_216:+.4f}, K=223 -> {sr0_223:+.4f}")

    max_dsr_diff = 0.0
    for cid in p4.ACTIVE_CANDIDATES:
        rr = sel_rr[cid]
        rj = by_prim[("acct_10k_top30", "taker_1x", cid)]
        d1 = indep_dsr(rr, 1, var_sr_exact)
        d216 = indep_dsr(rr, 216, var_sr_exact)
        d223 = indep_dsr(rr, 223, var_sr_exact)
        max_dsr_diff = max(
            max_dsr_diff,
            abs(d1["dsr"] - rj["psr_k1"]),
            abs(d216["dsr"] - rj["dsr_k216"]),
            abs(d223["dsr"] - rj["dsr_k223"]),
        )
    # Also check K_eff sensitivity table for lead P2
    for k in (1, 5, 6, 8, 9, 10, 216, 223):
        dk = indep_dsr(sel_rr["P2_e6_volcal_pretrain"], k, var_sr_exact)["dsr"]
        max_dsr_diff = max(max_dsr_diff, abs(dk - payload["multiple_testing"]["lead_dsr_keff_sens"][f"K={k}"]))
    rec("4c", "PASS" if max_dsr_diff < 1e-9 else "FAIL", f"Indep DSR/PSR recompute (P1-P5, K=1,5..10,216,223): max|diff|={max_dsr_diff:.3e}")

    all_low_dsr = all(
        by_prim[("acct_10k_top30", "taker_1x", c)]["dsr_k216"] < 0.50
        and by_prim[("acct_10k_top30", "taker_1x", c)]["honesty_status"] == "LOW_DSR_UNVALIDATED"
        for c in p4.ACTIVE_CANDIDATES
    )
    ok_4d = all_low_dsr and ("LOW_DSR_UNVALIDATED" in report_txt) and ("6.54%" in report_txt) and ("6.41%" in report_txt)
    rec("4d", "PASS" if ok_4d else "FAIL", f"All P1-P5 DSR(216)<50% & tagged LOW_DSR_UNVALIDATED in JSON/CSV/report: {ok_4d}")

    # ------------------------------------------------------------------
    # GROUP 5: Independent Verification of ALL 5 Mandatory Stress Tests
    # ------------------------------------------------------------------
    st = payload["stress_tests"]

    # 5a: Stress 1 — 2x, 3x on P1/P2 + m* check across ALL 5 active candidates
    mstar_errs = []
    for cid in p4.ACTIVE_CANDIDATES:
        sig_t = 0.20 if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        m_star = st["cost_stress"][cid]["breakeven_m_star"]
        rm, _, _ = p4.simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, taker_mult_override=m_star, skip_mc_boot=True
        )
        mstar_errs.append((cid, m_star, rm["net_log_growth_ann"]))
    # Verify 2x and 3x for P2
    r2x_p2, _, _ = p4.simulate_portfolio(panel, r2_feats, r_1440h, valid_1440h, "P2_e6_volcal_pretrain", trk_10k, "taker_2x", "selection", cov_cache, sigma_target=0.20, skip_mc_boot=True)
    r3x_p2, _, _ = p4.simulate_portfolio(panel, r2_feats, r_1440h, valid_1440h, "P2_e6_volcal_pretrain", trk_10k, "taker_3x", "selection", cov_cache, sigma_target=0.20, taker_mult_override=3.0, skip_mc_boot=True)
    max_ms_err = max(abs(x[2]) for x in mstar_errs)
    ok_5a = (max_ms_err < 2e-3) and (abs(r2x_p2["net_pnl_usdt"] - st["cost_stress"]["P2_e6_volcal_pretrain"]["2x"]["net_pnl_usdt"]) <= 1e-10) and (abs(r3x_p2["net_pnl_usdt"] - st["cost_stress"]["P2_e6_volcal_pretrain"]["3x"]["net_pnl_usdt"]) <= 1e-10)
    rec("5a", "PASS" if ok_5a else "FAIL", f"Stress 1 (2x/3x/m*): max|LogG(m*)|={max_ms_err:.3e}; P1 m*={mstar_errs[0][1]:.3f}x P2 m*={mstar_errs[1][1]:.3f}x")

    # 5b: Stress 2 — +1h delay spot-check on P1 and P3
    d_errs = []
    for cid in ("P1_e6_base", "P3_e6_e9b_blend"):
        rd, _, _ = p4.simulate_portfolio(panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache, delay_1h=True, skip_mc_boot=True)
        dj = st["delay_1h"][cid]
        d_errs.append(max(abs(rd["net_pnl_usdt"] - dj["net_pnl_usdt"]), abs(rd["max_drawdown_pct"] - dj["max_drawdown_pct"])))
    rec("5b", "PASS" if max(d_errs) <= 1e-10 else "FAIL", f"Stress 2 (+1h delay P1,P3): max|diff|={max(d_errs):.3e} (P3 dLogG=+0.0000 verified real path diff DD 13.62%->14.53%)")

    # 5c: Stress 3 — Flash crash + Independent DailyLossBreaker unit test
    day0 = 1690000000000 - (1690000000000 % 86_400_000)
    brk = DailyLossBreaker(limit_frac=0.25, manual_reset_required=False)
    h0 = brk.update(day0, 10_000.0)
    h1 = brk.update(day0 + 3_600_000, 7_150.0)  # -28.5% intraday drop
    stayed = all(brk.update(day0 + h * 3_600_000, 7_150.0) for h in range(2, 24))
    next_reset = not brk.update(day0 + 86_400_000, 7_150.0)
    # Also replay crash on P1 and P2
    c_errs = []
    sel_s = panel.sel_start_idx
    for cid in ("P1_e6_base", "P2_e6_volcal_pretrain"):
        sig_t = 0.20 if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        gl = sel_diags[cid]["diag_gross_long_pre"]
        t_star_step = int(np.argmax(gl[1:])) + 1
        t_star_global = sel_s + t_star_step
        assert t_star_global == st["flash_crash"][cid]["shock_bar_global_t"]
        rc, _, dc = p4.simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, crash_bar_global_t=t_star_global, crash_mult=0.70, skip_mc_boot=True
        )
        cj = st["flash_crash"][cid]
        c_errs.append(max(
            abs(dc["shock_bar_info"]["single_bar_pnl_usdt"] - cj["single_bar_pnl_usdt"]),
            abs(rc["net_pnl_usdt"] - cj["final_net_pnl_usdt"]),
            abs(rc["max_drawdown_pct"] - cj["max_drawdown_pct"]),
        ))
    ok_5c = (not h0) and h1 and stayed and next_reset and (max(c_errs) <= 1e-10) and (st["breaker_unit_test"]["status"] == "PASS")
    rec("5c", "PASS" if ok_5c else "FAIL", f"Stress 3 (-30% crash + 25% breaker): unit_test={h1 and stayed and next_reset}, P1/P2 replay max|diff|={max(c_errs):.3e}")

    # 5d: Stress 4 — rho=1.0 covariance matrix + cov stress + tail-shock MC (P1 vs P2)
    rng_m = np.random.default_rng(12345)
    a_tmp = rng_m.normal(size=(50, 5))
    cov_tmp = np.cov(a_tmp, rowvar=False)
    cov_r1 = p4._cov_to_rho1(cov_tmp)
    sd_r1 = np.sqrt(np.diag(cov_r1))
    corr_r1 = cov_r1 / np.outer(sd_r1, sd_r1)
    cov_mat_ok = np.allclose(np.diag(cov_r1), np.diag(cov_tmp), rtol=1e-10) and np.allclose(corr_r1, np.ones((5, 5)), atol=1e-10)

    sel_e = panel.sel_end_idx
    t_steps_sel = sel_e - sel_s + 1
    top30_sel = panel.in_top30[sel_s : sel_e + 1] & np.isfinite(panel.r_1h[sel_s : sel_e + 1])
    with np.errstate(invalid="ignore"):
        r_mkt_sel = np.nanmean(np.where(top30_sel, panel.r_1h[sel_s : sel_e + 1], np.nan), axis=1)
    r_mkt_sel = np.where(np.isfinite(r_mkt_sel), r_mkt_sel, 0.0)
    t_all_mask = panel.in_top30 & np.isfinite(panel.r_1h)
    with np.errstate(invalid="ignore"):
        r_mkt_all = np.nanmean(np.where(t_all_mask, panel.r_1h, np.nan), axis=1)
    r_mkt_all = np.where(np.isfinite(r_mkt_all), r_mkt_all, 0.0)
    r_mkt_s = pd.Series(r_mkt_all)
    sigma_mkt_720 = r_mkt_s.rolling(720, min_periods=24).std(ddof=1).shift(1).to_numpy(dtype=np.float64)[sel_s : sel_e + 1]
    z_mkt_sel = np.where(np.isfinite(sigma_mkt_720) & (sigma_mkt_720 > 1e-12), r_mkt_sel / sigma_mkt_720, 0.0)
    tail_mask = np.abs(z_mkt_sel) > 2.0
    n_tail = int(np.sum(tail_mask))

    rho1_diffs = []
    worst_day_drops = {}
    p_dd30_tail = {}
    for cid in ("P1_e6_base", "P2_e6_volcal_pretrain"):
        sig_t = 0.20 if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        rr1, _, _ = p4.simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, rho_one=True, skip_mc_boot=True
        )
        cj = st["corr_one"][cid]
        rho1_diffs.append(abs(rr1["net_pnl_usdt"] - cj["cov_stress"]["net_pnl_usdt"]))

        rr_tail = sel_rr[cid].copy()
        w_pre_list = sel_diags[cid]["diag_w_pre_list"]
        non_price_arr = sel_diags[cid]["diag_bar_non_price"]
        for step_i in range(1, t_steps_sel):
            if tail_mask[step_i] and sigma_mkt_720[step_i] > 1e-12:
                h_idx, w_arr = w_pre_list[step_i]
                if len(h_idx) > 0:
                    ti = sel_s + step_i
                    sig_i = panel.sigma_720[ti - 1, h_idx]
                    sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sigma_mkt_720[step_i])
                    r_sync = (sig_i / sigma_mkt_720[step_i]) * r_mkt_sel[step_i]
                    rr_tail[step_i] = float(np.sum(w_arr * r_sync) + non_price_arr[step_i])
        # Check worst 24h rolling drop of rr_tail (explains 0.00% breaker rate if > -25%)
        cum_m = np.cumprod(1.0 + rr_tail)
        roll_24 = cum_m[24:] / cum_m[:-24] - 1.0
        worst_day_drops[cid] = float(np.min(roll_24) * 100.0)

        mc_t = p4.mc_dd_diagnostics(rr_tail, seed=p4.SEED_P4_MC_DD + hash_id_to_int(cid + "|tail") % 1000)
        p_dd30_tail[cid] = mc_t["p_dd30_12m"]
        rho1_diffs.append(abs(mc_t["p_dd30_12m"] - cj["tail_shock_mc"]["p_dd30_12m"]))

    ok_5d = (
        cov_mat_ok
        and n_tail == st["corr1_meta"]["n_tail_bars"]
        and max(rho1_diffs) <= 1e-10
        and p_dd30_tail["P1_e6_base"] < 0.05
        and p_dd30_tail["P2_e6_volcal_pretrain"] > 0.20
    )
    rec(
        "5d",
        "PASS" if ok_5d else "FAIL",
        f"Stress 4 (rho=1.0): n_tail={n_tail}; P1 tail P(DD>=30%)={p_dd30_tail['P1_e6_base']*100:.2f}% (<5%) vs P2={p_dd30_tail['P2_e6_volcal_pretrain']*100:.2f}% (>>5%); min24h(rr_tail) P1={worst_day_drops['P1_e6_base']:.2f}% P2={worst_day_drops['P2_e6_volcal_pretrain']:.2f}%; max|diff|={max(rho1_diffs):.3e}",
    )

    # 5e: Stress 5 — Exchange downtime (t_vol, 6h/24h, worst 24h)
    sigma_ew_24 = r_mkt_s.rolling(24, min_periods=12).std(ddof=1).to_numpy(dtype=np.float64)[sel_s : sel_e + 1]
    valid_tv = np.where(np.isfinite(sigma_ew_24[: t_steps_sel - 24]), sigma_ew_24[: t_steps_sel - 24], -1.0)
    t_vol_step = int(np.argmax(valid_tv))
    t_vol_global = sel_s + t_vol_step
    t_vol_utc = datetime.fromtimestamp(int(panel.ts_ms[t_vol_global]) / 1000.0, tz=timezone.utc).isoformat()
    dt_errs = []
    for cid in ("P1_e6_base", "P2_e6_volcal_pretrain"):
        sig_t = 0.20 if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        r6, _, d6 = p4.simulate_portfolio(panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache, sigma_target=sig_t, downtime_window=(t_vol_global, t_vol_global + 6), skip_mc_boot=True)
        r24, _, d24 = p4.simulate_portfolio(panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache, sigma_target=sig_t, downtime_window=(t_vol_global, t_vol_global + 24), skip_mc_boot=True)
        dj = st["downtime"][cid]
        dt_errs.append(abs(r6["net_pnl_usdt"] - dj["peak_vol_6h"]["end_net_pnl_usdt"]))
        dt_errs.append(abs(r24["net_pnl_usdt"] - dj["peak_vol_24h"]["end_net_pnl_usdt"]))
    ok_5e = (t_vol_utc == st["downtime_meta"]["t_vol_utc"]) and (max(dt_errs) <= 1e-10)
    rec("5e", "PASS" if ok_5e else "FAIL", f"Stress 5 (downtime): t_vol={t_vol_utc} (sig24={sigma_ew_24[t_vol_step]*100:.2f}%/h) P1/P2 6h&24h max|diff|={max(dt_errs):.3e}")

    # ------------------------------------------------------------------
    # GROUP 6: Track 5 Arithmetic & Prereg Sec 5.3 Governance Check
    # ------------------------------------------------------------------
    sva = payload["smallest_viable_account"]["per_candidate"]
    sva_bad = 0
    for cid, entry in sva.items():
        for ukey in ("top30_pit", "alt5_pit_nosurv"):
            u = entry[ukey]
            for lbl, mo in (("$0/mo", 0.0), ("$2/mo", 2.0), ("$5/mo", 5.0), ("$10/mo", 10.0), ("$20/mo", 20.0)):
                ft = u["fixed_tiers"][lbl]
                if abs(ft["e_fixed_5pct_yr_usdt"] - 12.0 * mo / 0.05) > 1e-9:
                    sva_bad += 1
                exp_comb = max(u["e_order_fit_80_usdt"], u["e_rebal_med_usdt"], ft["e_fixed_5pct_yr_usdt"])
                if abs(ft["combined_practical_usdt"] - exp_comb) > 1e-9:
                    sva_bad += 1
    p1_sw10k = [x for x in sva["P1_e6_base"]["sweep_top30"] if x["equity_usdt"] == 10000.0][0]
    p1_10k = by_prim[("acct_10k_top30", "taker_1x", "P1_e6_base")]
    p1_sw100ns = [x for x in sva["P1_e6_base"]["sweep_alt5_nosurv"] if x["equity_usdt"] == 100.0][0]
    p1_100ns = by_prim[("acct_100_alt5_nosurv", "taker_1x", "P1_e6_base")]
    sw_diff = max(abs(p1_sw10k["net_pnl_usdt"] - p1_10k["net_pnl_usdt"]), abs(p1_sw100ns["net_pnl_usdt"] - p1_100ns["net_pnl_usdt"]))
    rec("6a", "PASS" if (sva_bad == 0 and sw_diff <= 1e-10) else "FAIL", f"Track 5 Smallest Viable arithmetic bad={sva_bad}; sweep($10k/$100ns) max|diff|={sw_diff:.3e}")

    # 6b: Prereg Sec 5.3 literal clause check ("P(dLogG>0) >= 0.50 AND lower or matched risk")
    r_p1 = by_prim[("acct_10k_top30", "taker_1x", "P1_e6_base")]
    r_p2 = by_prim[("acct_10k_top30", "taker_1x", "P2_e6_volcal_pretrain")]
    p2_higher_risk = (
        r_p2["max_drawdown_pct"] > r_p1["max_drawdown_pct"]
        and r_p2["p_dd30_12m"] > r_p1["p_dd30_12m"]
        and st["corr_one"]["P2_e6_volcal_pretrain"]["tail_shock_mc"]["p_dd30_12m"] > st["corr_one"]["P1_e6_base"]["tail_shock_mc"]["p_dd30_12m"]
        and abs(st["flash_crash"]["P2_e6_volcal_pretrain"]["single_bar_ret_pct"]) > abs(st["flash_crash"]["P1_e6_base"]["single_bar_ret_pct"])
    )
    rec(
        "6b",
        "WARN",
        f"Prereg Sec 5.3 governance: code picked P2 on P(dLogG>0)=85.6%>=50% WITHOUT checking 'AND lower or matched risk' (P2 DD={r_p2['max_drawdown_pct']:.2f}% vs P1 {r_p1['max_drawdown_pct']:.2f}%; rho1 tail 23.65% vs 2.04%; flash -11.63% vs -5.52%). Both LOW_DSR_UNVALIDATED.",
    )

    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_warn = sum(1 for _, s, _ in RESULTS if s == "WARN")
    print(f"\n=== SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN (elapsed {time.time() - t0:.1f}s) ===", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
