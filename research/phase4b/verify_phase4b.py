"""Independent Statistician Verification Suite for Phase 4B.

Author of Phase 4B artifacts (``run_phase4b_leverage_rr.py``, ``phase4b_results.json``,
``phase4b_report.md``, ``trials.parquet`` append) does NOT verify own work.

Checks performed (zero live orders/keys, zero sealed-slice reads >= 2023-12-18 00:00Z):
  1. Preregistration SHA-256 lock + zero-weakening audit vs ``arxiv_stop_leverage.md``
     and ``run_phase4b_leverage_rr.py`` constants (seeds, thresholds, formulas, ledger counts).
  2. ``research/trials.parquet`` & ``research/trials.csv`` audit: exact 3,375 total rows
     (2,997 entering + 378 ``phase4b_leverage_rr``), K_nominal = 258 (216 + 42), zero
     duplicates, zero dropped/hidden runs, zero sealed/pretrain rows under phase4b,
     exact metric parity vs ``phase4b_results.json``.
  3. 5/5 synthetic unit tests (both ``run_unit_tests()`` AND independent re-checks):
     SL-first tie-break, gap-through SL & capped TP, 2x stressed stop slippage,
     cross-margin Tier 1 MMR liquidation + 0.50% clearance fee, external 25% daily breaker.
  4. Quantitative parity, PnL conservation (<= 1e-9 USDT across all 84+7 runs),
     Kelly ceiling g_max = SR^2 / 2, Bar A & Bar B boolean verdicts (0/7 PASS),
     independent replay of P1_e6_base + all 7 primary variants (acct_10k_top30 taker_1x),
     independent Bailey & Lopez de Prado (2014) DSR(K=258 / K=265) & PSR(1),
     R4 - L1 trailing-stop ablation, ATR_24 causality perturbation test,
     fixed-cost VPS scenario arithmetic, and report consistency spot-checks.
  5. Sealed-slice (>= 2023-12-18 00:00Z) zero-access, zero-OI, zero-plot, and
     zero live-key/order import AST/regex audit.

Run:
    $env:PYTHONDONTWRITEBYTECODE='1'; .venv\\Scripts\\python.exe research/phase4b/verify_phase4b.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import norm as sp_norm
from scipy.stats import skew as sp_skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    K_VOL_SLIP,
    N_BOOT,
    PANEL_DIR,
    TRIALS_HEADER,
    hash_id_to_int,
    load_panel_data,
)
from research.phase2.run_phase2_round2 import build_r2_features
from research.phase4.run_phase4_portfolio import (
    paired_block_boot_p4,
    simulate_portfolio as simulate_p4_portfolio,
)
from research.phase4b.run_phase4b_leverage_rr import (
    BAR_A_PRE_MONTHLY_PCT,
    BAR_A_SEL_MONTHLY_PCT,
    BAR_B_MAX_P_DD30,
    COST_REGIMES,
    DAILY_BREAKER_FRAC,
    EXPECTED_ROWS_APPEND,
    EXPECTED_TRIALS_BEFORE,
    K_NOMINAL_AUDIT_GRID,
    K_NOMINAL_ENTERING,
    K_NOMINAL_EXITING,
    K_NOMINAL_NEW,
    LIQ_CLEARANCE_FEE,
    MMR_ALT,
    MMR_BTC_ETH,
    R_INIT_ATR_MULT,
    R_RISK_FRAC,
    R_SIGNAL_THRESH,
    SEED_P4B_BOOT,
    SEED_P4B_MC_DD,
    TRACKS,
    TRAIL_ATR_MULT,
    VARIANTS,
    build_atr24,
    check_cross_margin_liquidation,
    compute_exit_cost_components,
    compute_symbol_mmr_array,
    evaluate_intrabar_stop_tp,
    run_unit_tests,
    simulate_phase4b,
)
from research.pipeline.costs import VIP0_TAKER_FEE
from research.pipeline.execution import DailyLossBreaker
from research.pipeline.splits import assert_unsealed

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

PHASE4B_DIR = Path(__file__).resolve().parent
PREREG_MD = PHASE4B_DIR / "phase4b_preregistration.md"
PREREG_SHA = PHASE4B_DIR / "phase4b_preregistration.sha256"
ARXIV_MD = PHASE4B_DIR / "arxiv_stop_leverage.md"
ENGINE_PY = PHASE4B_DIR / "run_phase4b_leverage_rr.py"
RESULTS_JSON = PHASE4B_DIR / "phase4b_results.json"
REPORT_MD = PHASE4B_DIR / "phase4b_report.md"
PHASE4_JSON = ROOT / "research" / "phase4" / "phase4_results.json"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
TRIALS_CSV = ROOT / "research" / "trials.csv"
PANEL_PARQUET = PANEL_DIR / "hourly_panel.parquet"

EXPECTED_PREREG_SHA = "14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7"
SEALED_CUTOFF_MS = 1_702_857_600_000  # 2023-12-18 00:00:00 UTC
EULER_MASCHERONI = 0.5772156649015329
PRIOR_SANITIZED_PHASES = {
    "phase2_round1_sanitized",
    "phase2_round2",
    "phase2_round3",
    "phase3_stage1",
    "phase4_portfolio",
}
EXPECTED_PHASE_COUNTS_BEFORE = {
    "phase2_round1": 567,
    "phase2_round1_sanitized": 567,
    "phase2_round2": 648,
    "phase2_round3": 324,
    "phase3_stage1": 405,
    "phase4_portfolio": 486,
}
STD_METRICS = (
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
# Recording Harness
# ---------------------------------------------------------------------------

class CheckLog:
    def __init__(self) -> None:
        self.counts = {"PASS": 0, "FAIL": 0, "WARN": 0, "INFO": 0}
        self.entries: list[tuple[str, str, str]] = []

    def record(self, status: str, name: str, detail: str) -> None:
        assert status in self.counts
        self.counts[status] += 1
        self.entries.append((status, name, detail))
        print(f"[{status:4s}] {name}: {detail}", flush=True)


# ---------------------------------------------------------------------------
# Independent Pure-Math DSR / PSR (Bailey & Lopez de Prado 2014)
# ---------------------------------------------------------------------------

def indep_dsr(r: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    """Zero-author-import hourly-matched DSR (Bailey & Lopez de Prado 2014)."""
    t_len = len(r)
    std = float(np.std(r, ddof=1))
    if t_len < 4 or std <= 1e-15:
        return {"sr_ann": 0.0, "sr_0_ann": 0.0, "psr_k1": 0.0, "dsr": 0.0}
    sr_h = float(np.mean(r) / std)
    g3 = float(sp_skew(r, bias=False))
    # Pearson kurtosis (normal = 3.0) matches Eq. in Bailey & Lopez de Prado (2014)
    g4_p = float(sp_kurtosis(r, fisher=False, bias=False))
    denom_sq = max(1.0 - g3 * sr_h + ((g4_p - 1.0) / 4.0) * (sr_h ** 2), 1e-12)
    psr_z = sr_h * math.sqrt(t_len - 1) / math.sqrt(denom_sq)
    psr_k1 = float(sp_norm.cdf(psr_z))

    if k_trials <= 1 or var_sr_hourly <= 0.0:
        sr_0_h = 0.0
    else:
        z1 = float(sp_norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(sp_norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr_0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    dsr_z = (sr_h - sr_0_h) * math.sqrt(t_len - 1) / math.sqrt(denom_sq)
    return {
        "sr_ann": sr_h * math.sqrt(HOURS_PER_YEAR),
        "sr_0_ann": sr_0_h * math.sqrt(HOURS_PER_YEAR),
        "psr_k1": psr_k1,
        "dsr": float(sp_norm.cdf(dsr_z)),
    }


# ---------------------------------------------------------------------------
# Verification Checks
# ---------------------------------------------------------------------------

def check_1_prereg_lock_and_no_weakening(log: CheckLog, p4b: dict[str, Any]) -> None:
    sha_file_val = PREREG_SHA.read_text(encoding="utf-8").strip().split()[0].upper()
    actual_sha = hashlib.sha256(PREREG_MD.read_bytes()).hexdigest().upper()
    json_sha = str(p4b["prereg_sha256"]).upper()
    ok = (sha_file_val == actual_sha == EXPECTED_PREREG_SHA == json_sha)
    log.record(
        "PASS" if ok else "FAIL",
        "1a_prereg_sha256_lock",
        f"actual={actual_sha} sha_file={sha_file_val} expected={EXPECTED_PREREG_SHA} json={json_sha}",
    )

    text = PREREG_MD.read_text(encoding="utf-8")
    stale_csv = re.findall(r"trials\.csv", text, flags=re.IGNORECASE)
    log.record(
        "PASS" if not stale_csv else "FAIL",
        "1b_prereg_no_stale_trials_csv",
        f"trials.csv occurrences in phase4b_preregistration.md = {len(stale_csv)}",
    )

    # Confirm ZERO weakened thresholds, seeds, or formulas inside phase4b_preregistration.md
    required_literals = [
        ("SEED_P4B_BOOT", "SEED_P4B_BOOT  = 20260451"),
        ("SEED_P4B_MC_DD", "SEED_P4B_MC_DD = 20260452"),
        ("bar_a_sel_10pct", "monthly_comp_return_pct >= 10.0%"),
        ("bar_a_ann_logg", "ann_log_growth >= 1.143722/yr"),
        ("bar_a_pre_3pct", "monthly_comp_return_pct >= +3.0%"),
        ("bar_b_pdd30_5pct", "p_dd30_12m < 5.0%"),
        ("seal_cutoff", "1702857600000"),
        ("mmr_btc_eth", "`0.005` (`0.50%`)"),
        ("mmr_alt", "`0.010` (`1.00%`)"),
        ("liq_clearance_fee", "`0.50%` (`50 bps`, `0.005`)"),
        ("daily_breaker_25pct", "25.0%"),
        ("stop_slip_2x", "2.0 * base_slip + 2.0 * K_VOL_SLIP * sigma_1h"),
        ("tp_cap_exact", "`tp_u` exact"),
        ("r_risk_1p5pct", "`1.5%` eq / `1R`"),
        ("r_sig_050", ">= 0.50"),
        ("r_1r_2atr", "1R = 2.0 * ATR_24"),
        ("trail_2p5atr", "2.5 * ATR_24"),
        ("k_enter_216", "K_nominal = 216"),
        ("k_exit_258", "K_nominal = 216 + 42 = 258"),
        ("rows_2997_3375", "2,997 + 378 = 3,375"),
        ("audit_k265", "dsr_k265"),
    ]
    missing = [name for name, lit in required_literals if lit not in text]
    const_ok = (
        SEED_P4B_BOOT == 20260451
        and SEED_P4B_MC_DD == 20260452
        and BAR_A_SEL_MONTHLY_PCT == 10.0
        and BAR_A_PRE_MONTHLY_PCT == 3.0
        and BAR_B_MAX_P_DD30 == 0.05
        and DAILY_BREAKER_FRAC == 0.25
        and LIQ_CLEARANCE_FEE == 0.005
        and MMR_BTC_ETH == 0.005
        and MMR_ALT == 0.010
        and R_RISK_FRAC == 0.015
        and R_SIGNAL_THRESH == 0.50
        and R_INIT_ATR_MULT == 2.0
        and TRAIL_ATR_MULT == 2.5
        and EXPECTED_TRIALS_BEFORE == 2997
        and EXPECTED_ROWS_APPEND == 378
        and K_NOMINAL_ENTERING == 216
        and K_NOMINAL_NEW == 42
        and K_NOMINAL_EXITING == 258
        and K_NOMINAL_AUDIT_GRID == 265
    )
    ok_1c = (len(missing) == 0) and const_ok
    log.record(
        "PASS" if ok_1c else "FAIL",
        "1c_thresholds_seeds_formulas_unweakened",
        f"missing_literals={missing}, code_constants_match={const_ok}",
    )

    # Confirm draft arxiv_stop_leverage.md matches core parameters (no silent relaxation)
    arxiv_txt = ARXIV_MD.read_text(encoding="utf-8")
    arxiv_ok = all(s in arxiv_txt for s in ("0.24", "0.36", "0.60", "2.0", "3.0", "5.0", "1.5%", "0.50", "2.5"))
    log.record(
        "PASS" if arxiv_ok else "FAIL",
        "1d_prereg_aligned_with_arxiv_spec",
        f"all core variant parameters present in arxiv_stop_leverage.md={arxiv_ok}",
    )

    # Verify JSON seeds match
    j_seeds = p4b["seeds"]
    s_ok = (j_seeds["SEED_P4B_BOOT"] == 20260451 and j_seeds["SEED_P4B_MC_DD"] == 20260452)
    log.record("PASS" if s_ok else "FAIL", "1e_json_seeds_match", f"json_seeds={j_seeds}")


def check_2_trials_ledger(log: CheckLog, p4b: dict[str, Any]) -> pd.DataFrame:
    csv_exists = TRIALS_CSV.exists()
    pq_exists = TRIALS_PARQUET.exists()
    log.record(
        "PASS" if (not csv_exists and pq_exists) else "FAIL",
        "2a_trials_parquet_only_status",
        f"trials.csv exists={csv_exists}, trials.parquet exists={pq_exists}",
    )
    df = pd.read_parquet(TRIALS_PARQUET)
    col_ok = list(df.columns) == list(TRIALS_HEADER)
    log.record(
        "PASS" if col_ok else "FAIL",
        "2b_trials_schema_exact",
        f"shape={df.shape}, cols_match={col_ok}",
    )

    phase_counts = df.groupby("phase").size().to_dict()
    expected_all = dict(EXPECTED_PHASE_COUNTS_BEFORE)
    expected_all["phase4b_leverage_rr"] = EXPECTED_ROWS_APPEND
    total_ok = len(df) == EXPECTED_TRIALS_BEFORE + EXPECTED_ROWS_APPEND == 3375
    counts_ok = phase_counts == expected_all
    log.record(
        "PASS" if (total_ok and counts_ok) else "FAIL",
        "2c_trials_row_counts_exact",
        f"total={len(df)} (exp 3375), by_phase={phase_counts}",
    )

    # K_nominal = 258 sanitized Selection configs
    sel_san = df[
        df["phase"].isin(PRIOR_SANITIZED_PHASES | {"phase4b_leverage_rr"})
        & (df["slice"] == "selection")
        & (df["metric_name"] == "net_sharpe")
    ]
    k_prior = int(sel_san[sel_san["phase"] != "phase4b_leverage_rr"].shape[0])
    k_p4b = int(sel_san[sel_san["phase"] == "phase4b_leverage_rr"].shape[0])
    k_tot = int(sel_san.shape[0])
    log.record(
        "PASS" if (k_prior == 216 and k_p4b == 42 and k_tot == 258) else "FAIL",
        "2d_k_nominal_258_exact",
        f"prior={k_prior}, phase4b={k_p4b}, total_K_nominal={k_tot}",
    )

    # Duplicates & unique trial_ids
    n_uniq_id = int(df["trial_id"].nunique())
    key_cols = ["phase", "variant_name", "universe", "account_size_usdt", "slice", "metric_name"]
    n_dup_keys = int(df.duplicated(subset=key_cols).sum())
    log.record(
        "PASS" if (n_uniq_id == len(df) and n_dup_keys == 0) else "FAIL",
        "2e_trials_zero_duplicates",
        f"unique_trial_ids={n_uniq_id}/{len(df)}, duplicate_keys={n_dup_keys}",
    )

    # Zero sealed / purge / unexpected slices
    allowed_slices = {"pretrain", "selection"}
    bad_slices = set(df["slice"].unique()) - allowed_slices
    p4b_df = df[df["phase"] == "phase4b_leverage_rr"].copy()
    p4b_slices = set(p4b_df["slice"].unique())
    p4b_notes_bad = int(df["notes"].astype(str).str.contains(r"\bfinal\b|purge_gap_2", case=False, regex=True).sum())
    log.record(
        "PASS" if (not bad_slices and p4b_slices == {"selection"} and p4b_notes_bad == 0) else "FAIL",
        "2f_trials_zero_sealed_rows",
        f"bad_slices={bad_slices}, p4b_slices={p4b_slices}, sealed_note_hits={p4b_notes_bad}",
    )

    # Zero dropped / hidden runs & exact metric parity vs phase4b_results.json
    p4b_df["metric_val_f"] = p4b_df["metric_value"].astype(float)
    lookup_pq = {
        (row["variant_name"], row["universe"], int(row["account_size_usdt"]), row["metric_name"]): float(row["metric_val_f"])
        for _, row in p4b_df.iterrows()
    }
    max_diff = 0.0
    missing_keys = 0
    for r in p4b["results_selection"]:
        vname = f"{r['variant_id']}|{r['cost_regime']}"
        acct = int(round(r["account_size_usdt"]))
        expected_map = {
            "net_log_growth_ann": r["ann_log_growth"],
            "net_sharpe": r["net_sharpe"],
            "gross_sharpe": r["gross_sharpe"],
            "net_pnl_usdt": r["net_pnl_usdt"],
            "max_drawdown_pct": r["max_drawdown_pct"],
            "p_dd30_12m": r["p_dd30_12m"],
            "turnover_rt_per_yr": r["turnover_rt_per_yr"],
            "avg_cost_bps_rt": r["avg_cost_bps_rt"],
            "dsr_running": r["dsr_k258"],
        }
        for mn, ev in expected_map.items():
            k = (vname, r["universe"], acct, mn)
            if k not in lookup_pq:
                missing_keys += 1
            else:
                max_diff = max(max_diff, abs(lookup_pq[k] - float(ev)))
    log.record(
        "PASS" if (missing_keys == 0 and len(lookup_pq) == 378 and max_diff <= 5.5e-7) else "FAIL",
        "2g_trials_p4b_json_parity",
        f"matched={len(lookup_pq)}/378, missing={missing_keys}, max|diff|={max_diff:.3e}",
    )

    # Check phase tag note (prereg phase4b_stop_lev vs trials phase4b_leverage_rr)
    has_alias = bool(p4b_df["notes"].astype(str).str.contains("prereg_phase_tag=phase4b_stop_lev", regex=False).all())
    log.record(
        "WARN" if has_alias else "FAIL",
        "2h_phase_tag_alias_note",
        f"trials uses phase='phase4b_leverage_rr' (prereg Sec 5 wrote 'phase4b_stop_lev'); all 378 notes preserve prereg_phase_tag=phase4b_stop_lev={has_alias}",
    )

    return df


def check_3_unit_tests(log: CheckLog) -> None:
    ut = run_unit_tests()
    all_pass = len(ut) == 5 and all(v["status"] == "PASS" for v in ut.values())
    log.record(
        "PASS" if all_pass else "FAIL",
        "3a_engine_unit_tests_5of5",
        f"passed={sum(1 for v in ut.values() if v['status'] == 'PASS')}/5 keys={list(ut.keys())}",
    )

    # Independent edge-case spot checks (exact touch, boundary gap, MMR BTC vs ALT, 25% exact)
    # 1) Exact touch SL+TP simultaneously on long and short -> SL first
    ev_l, px_l = evaluate_intrabar_stop_tp(+1, 100.0, 110.0, 95.0, 95.0, 110.0)
    ev_s, px_s = evaluate_intrabar_stop_tp(-1, 100.0, 105.0, 90.0, 105.0, 90.0)
    assert (ev_l, px_l) == ("SL", 95.0) and (ev_s, px_s) == ("SL", 105.0)
    # 2) Gap-through SL & capped TP (no favorable improvement)
    ev_gl, px_gl = evaluate_intrabar_stop_tp(+1, 91.5, 94.0, 90.0, 95.0, 110.0)
    ev_gs, px_gs = evaluate_intrabar_stop_tp(-1, 108.5, 110.0, 106.0, 105.0, 90.0)
    ev_tl, px_tl = evaluate_intrabar_stop_tp(+1, 115.0, 120.0, 114.0, 95.0, 110.0)
    ev_ts, px_ts = evaluate_intrabar_stop_tp(-1, 85.0, 86.0, 80.0, 105.0, 90.0)
    assert (ev_gl, px_gl) == ("SL", 91.5) and (ev_gs, px_gs) == ("SL", 108.5)
    assert (ev_tl, px_tl) == ("TP", 110.0) and (ev_ts, px_ts) == ("TP", 90.0)
    # 3) 2x stop slippage exact formula check across m={1,2,3}
    for m in (1.0, 2.0, 3.0):
        tot_n, fn, spn, sln = compute_exit_cost_components(1.5, 2.5, 0.02, m, stressed_stop=False)
        tot_x, fx, spx, slx = compute_exit_cost_components(1.5, 2.5, 0.02, m, stressed_stop=True)
        exp_slip_n = m * (2.5e-4 + K_VOL_SLIP * 0.02)
        assert abs(sln - exp_slip_n) < 1e-14 and abs(slx - 2.0 * exp_slip_n) < 1e-14
        assert abs(fn - fx) < 1e-14 and abs(spn - spx) < 1e-14 and abs(fn - m * VIP0_TAKER_FEE) < 1e-14
    # 4) BTC/ETH MMR 0.50% vs ALT 1.00% & exact clearance fee check
    mmr = compute_symbol_mmr_array(["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"])
    assert np.allclose(mmr, [0.005, 0.005, 0.010, 0.010])
    # Exact boundary: long 10x @ $100, qty=10, eq0=100, BTC MMR=0.005 -> liq when 100 + 10*(p-100) <= 10*p*0.005
    # => 9.95*p <= 900 => p <= 90.4522613065
    is_liq_hi, _, _, _ = check_cross_margin_liquidation(np.array([10.0]), np.array([100.0]), np.array([90.46]), 100.0, np.array([0.005]))
    is_liq_lo, eq_lo, mm_lo, _ = check_cross_margin_liquidation(np.array([10.0]), np.array([100.0]), np.array([90.45]), 100.0, np.array([0.005]))
    assert (not is_liq_hi) and is_liq_lo and (eq_lo <= mm_lo)
    # 5) Breaker exact -25.0% trigger
    brk = DailyLossBreaker(limit_frac=0.25, manual_reset_required=False)
    t0 = 1_700_006_400_000  # 00:00Z boundary
    t0 = t0 - (t0 % 86_400_000)
    assert not brk.update(t0, 1000.0)
    assert not brk.update(t0 + 3_600_000, 750.01)
    assert brk.update(t0 + 7_200_000, 750.00)  # exact -25.0%
    assert brk.update(t0 + 10_800_000, 1200.0)  # stays halted intraday even if equity jumps
    assert not brk.update(t0 + 86_400_000, 1200.0)  # resets next 00:00Z
    log.record("PASS", "3b_independent_edge_case_spot_checks", "5/5 independent boundary tests PASS (exact touch, gap/cap, 2x slip m=1/2/3, MMR BTC/ALT boundary, exact -25.0% breaker)")


def check_4_quant_parity_dsr_and_replay(log: CheckLog, p4b: dict[str, Any], trials_df: pd.DataFrame) -> dict[str, Any]:
    p4 = json.loads(PHASE4_JSON.read_text(encoding="utf-8"))
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in p4b["results_selection"]}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in p4b["results_pretrain"]}
    all_84 = p4b["results_selection"] + p4b["results_pretrain"]
    all_91 = all_84 + list(p4b["supp_taker_3x"].values())

    # 4a. P1_e6_base parity vs phase4_results.json (all 3 tracks x 2 regimes)
    p1_max_err = 0.0
    for r4 in p4["results_primary"]:
        if r4["candidate_id"] == "P1_e6_base" and r4["cost_regime"] in ("taker_1x", "taker_2x"):
            key = f"{r4['track_id']}|{r4['cost_regime']}"
            ref = p4b["p1_reference"][key]
            p1_max_err = max(
                p1_max_err,
                abs(ref["net_pnl_usdt"] - float(r4["net_pnl_usdt"])),
                abs(ref["net_log_growth_ann"] - float(r4["net_log_growth_ann"])),
                abs(ref["net_sharpe"] - float(r4["net_sharpe"])),
            )
    log.record(
        "PASS" if p1_max_err == 0.0 else "FAIL",
        "4a_p1_reference_parity_vs_phase4",
        f"max|diff|={p1_max_err:.6f} USDT/metric (meta reported={p4b['meta']['p1_parity_max_err_usdt']:.6f})",
    )

    # 4b. PnL conservation (<= 1e-9 USDT) + log-growth/monthly-comp formulas across ALL 84 runs (+7 taker_3x)
    max_cons_84 = 0.0
    max_cons_91 = 0.0
    max_logg_err = 0.0
    max_mo_err = 0.0
    max_fixed_err = 0.0
    max_g_trade_viol = 0.0
    for r in all_91:
        tx = r["fees_usdt"] + r["spread_usdt"] + r["slippage_usdt"] + r["liq_clearance_fee_usdt"]
        cons = abs((r["price_pnl_usdt"] + r["funding_income_usdt"] - tx) - r["net_pnl_usdt"])
        max_cons_91 = max(max_cons_91, cons)
        if r["cost_regime"] in ("taker_1x", "taker_2x"):
            max_cons_84 = max(max_cons_84, cons)
        if r["equity_end_usdt"] > 0.0:
            lg_exp = math.log(r["equity_end_usdt"] / r["equity_start_usdt"]) / r["years"]
            mo_exp = (math.exp(lg_exp / 12.0) - 1.0) * 100.0
            max_logg_err = max(max_logg_err, abs(lg_exp - r["ann_log_growth"]))
            max_mo_err = max(max_mo_err, abs(mo_exp - r["monthly_comp_return_pct"]))
        max_g_trade_viol = max(max_g_trade_viol, r["max_gross_exposure_trade_time"] - r["g_max"])
        # Fixed-cost VPS check
        for mc in FIXED_COSTS_MONTHLY:
            fc = r["fixed_cost_scenarios"][f"${int(mc)}/mo"]
            exp_net = r["net_pnl_usdt"] - mc * r["months"]
            max_fixed_err = max(max_fixed_err, abs(fc["net_pnl_usdt"] - exp_net))
    log.record(
        "PASS" if (max_cons_84 <= 1e-9 and max_cons_91 <= 1e-9) else "FAIL",
        "4b_pnl_conservation_all_84_plus_7",
        f"max_cons_84={max_cons_84:.3e} USDT, max_cons_91={max_cons_91:.3e} USDT (limit 1e-9)",
    )
    log.record(
        "PASS" if (max_logg_err <= 1e-12 and max_mo_err <= 1e-10 and max_fixed_err <= 1e-9 and max_g_trade_viol <= 1e-12) else "FAIL",
        "4c_logg_monthly_fixed_gmax_invariants",
        f"max_logg_err={max_logg_err:.2e}, max_mo_err={max_mo_err:.2e}, max_fixed_err={max_fixed_err:.2e}, max_G_trade_excess={max_g_trade_viol:.2e}",
    )

    # 4d. Exact Kelly ceiling g_max = max(SR, 0)^2 / 2 (L1-L3, P1, and all 84 runs)
    max_kelly_err = 0.0
    max_kelly_mo_err = 0.0
    kelly_table: dict[str, dict[str, float]] = {}
    for k, ref in p4b["p1_reference"].items():
        eg = (max(ref["net_sharpe"], 0.0) ** 2) / 2.0
        em = (math.exp(eg / 12.0) - 1.0) * 100.0
        max_kelly_err = max(max_kelly_err, abs(ref["kelly_ceiling_gmax"] - eg))
        max_kelly_mo_err = max(max_kelly_mo_err, abs(ref["kelly_ceiling_monthly_pct"] - em))
        if k == "acct_10k_top30|taker_1x":
            kelly_table["P1_e6_base"] = {"sr": ref["net_sharpe"], "g_max": eg, "mo_pct": em}
    for r in all_84:
        eg = (max(r["net_sharpe"], 0.0) ** 2) / 2.0
        em = (math.exp(eg / 12.0) - 1.0) * 100.0
        max_kelly_err = max(max_kelly_err, abs(r["kelly_ceiling_gmax"] - eg))
        max_kelly_mo_err = max(max_kelly_mo_err, abs(r["kelly_ceiling_monthly_pct"] - em))
        if r["slice"] == "selection" and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x" and r["variant_id"] in ("L1_e6_lev2x_s24", "L2_e6_lev3x_s36", "L3_e6_lev5x_s60"):
            kelly_table[r["variant_id"]] = {"sr": r["net_sharpe"], "g_max": eg, "mo_pct": em}
    log.record(
        "PASS" if (max_kelly_err <= 1e-12 and max_kelly_mo_err <= 1e-10) else "FAIL",
        "4d_kelly_ceiling_exact_math",
        f"max_gmax_err={max_kelly_err:.2e}, max_mo_err={max_kelly_mo_err:.2e}, L1-L3/P1={ {k: round(v['g_max'],4) for k,v in kelly_table.items()} }",
    )

    # 4e. Exact Bar A & Bar B boolean verdicts across all 3 tracks
    bar_mismatches = 0
    bar_pass_counts: dict[str, str] = {}
    for tid in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5_nosurv"):
        p1_r = p4b["p1_reference"][f"{tid}|taker_1x"]
        na, nb = 0, 0
        for vid in VARIANTS:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            rp1 = by_pre[(tid, "taker_1x", vid)]
            a1 = r1["monthly_comp_return_pct"] >= 10.0
            a2 = (not r1["ruin"]) and r1["liquidations"] == 0
            a3 = r2["ann_log_growth"] > 0.0
            a4 = rp1["monthly_comp_return_pct"] >= 3.0
            ba = a1 and a2 and a3 and a4
            b1 = r1["ann_log_growth"] > p1_r["net_log_growth_ann"]
            b2 = r1["net_sharpe"] > p1_r["net_sharpe"]
            b3 = (r1["p_dd30_12m"] < 0.05) and (r1["p_dd30_12m_tail_rho1"] < 0.05)
            b4 = (not r1["ruin"]) and r1["liquidations"] == 0
            b5 = r2["ann_log_growth"] > 0.0
            bb = b1 and b2 and b3 and b4 and b5
            na += int(ba)
            nb += int(bb)
            rep_b = p4b["evaluation_bars"][tid][vid]
            exp_d = {
                "a1_sel_10pct": a1, "a2_no_ruin": a2, "a3_2x_pos": a3, "a4_pre_3pct": a4, "bar_a_pass": ba,
                "b1_logg_gt_p1": b1, "b2_nsr_gt_p1": b2, "b3_pdd30_both_lt5": b3, "b4_no_ruin": b4, "b5_2x_pos": b5, "bar_b_pass": bb,
            }
            for ek, ev in exp_d.items():
                if bool(rep_b[ek]) != bool(ev):
                    bar_mismatches += 1
        bar_pass_counts[tid] = f"A={na}/7,B={nb}/7"
    log.record(
        "PASS" if bar_mismatches == 0 else "FAIL",
        "4e_bar_a_and_b_boolean_verdicts",
        f"mismatches={bar_mismatches}, passes={bar_pass_counts}",
    )

    # 4f. Independent replay of P1 + all 7 primary variants (acct_10k_top30, taker_1x, Selection)
    #     + ATR_24 causality perturbation + independent DSR(258/265) + R4 - L1 ablation!
    panel, meta = load_panel_data()
    assert_unsealed(int(meta["max_open_time_ms"]))
    r2_feats = build_r2_features(panel)
    atr24 = build_atr24(panel)
    mmr_arr = compute_symbol_mmr_array(panel.symbols)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    trk_10k = TRACKS[0]

    # Causality spot-check on ATR_24: perturb OHLC at bar t_cut..end by 10x, assert atr24[:t_cut] unchanged
    t_cut = panel.sel_start_idx + 2500
    orig_h, orig_l, orig_c = panel.high.copy(), panel.low.copy(), panel.close.copy()
    panel.high[t_cut:] = orig_h[t_cut:] * 10.0
    panel.low[t_cut:] = orig_l[t_cut:] * 0.1
    panel.close[t_cut:] = orig_c[t_cut:] * 5.0
    atr24_pert = build_atr24(panel)
    panel.high[:] = orig_h
    panel.low[:] = orig_l
    panel.close[:] = orig_c
    atr_diff = float(np.nanmax(np.abs(np.where(np.isfinite(atr24[:t_cut]), atr24[:t_cut], 0.0) - np.where(np.isfinite(atr24_pert[:t_cut]), atr24_pert[:t_cut], 0.0))))
    atr_nan_diff = int(np.sum(np.isnan(atr24[:t_cut]) != np.isnan(atr24_pert[:t_cut])))
    log.record(
        "PASS" if (atr_diff == 0.0 and atr_nan_diff == 0) else "FAIL",
        "4f_atr24_causality_perturbation",
        f"t_cut={t_cut}, max|diff|={atr_diff:.3e}, nan_mask_diff={atr_nan_diff}",
    )

    # Independent P1_e6_base replay (acct_10k_top30, taker_1x, Selection)
    r_1440_d = np.zeros_like(panel.close)
    v_1440_d = np.zeros_like(panel.valid_336h)
    r_p1_rep, rr_p1, _ = simulate_p4_portfolio(
        panel, r2_feats, r_1440_d, v_1440_d, "P1_e6_base", trk_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True
    )
    p1_rep_err = abs(r_p1_rep["net_pnl_usdt"] - p4b["p1_reference"]["acct_10k_top30|taker_1x"]["net_pnl_usdt"])
    log.record(
        "PASS" if p1_rep_err == 0.0 else "FAIL",
        "4g_p1_independent_replay_parity",
        f"replayed={r_p1_rep['net_pnl_usdt']:.6f} ref={p4b['p1_reference']['acct_10k_top30|taker_1x']['net_pnl_usdt']:.6f} diff={p1_rep_err:.6f}",
    )

    # Independent replay of all 7 Phase 4B variants (acct_10k_top30, taker_1x, Selection)
    max_rep_pnl_err = 0.0
    max_rep_sr_err = 0.0
    max_rep_dd_err = 0.0
    rep_returns: dict[str, np.ndarray] = {}
    for vid in VARIANTS:
        r_rep, rr = simulate_phase4b(
            panel, r2_feats, atr24, mmr_arr, vid, trk_10k, "taker_1x", "selection", cov_cache, skip_mc_boot=True
        )
        rep_returns[vid] = rr
        rj = by_sel[("acct_10k_top30", "taker_1x", vid)]
        max_rep_pnl_err = max(max_rep_pnl_err, abs(r_rep["net_pnl_usdt"] - rj["net_pnl_usdt"]))
        max_rep_sr_err = max(max_rep_sr_err, abs(r_rep["net_sharpe"] - rj["net_sharpe"]))
        max_rep_dd_err = max(max_rep_dd_err, abs(r_rep["max_drawdown_pct"] - rj["max_drawdown_pct"]))
    log.record(
        "PASS" if (max_rep_pnl_err <= 1e-9 and max_rep_sr_err <= 1e-12 and max_rep_dd_err <= 1e-12) else "FAIL",
        "4h_all7_10k_1x_independent_replay",
        f"max|dPnL|={max_rep_pnl_err:.3e}, max|dSR|={max_rep_sr_err:.3e}, max|dDD|={max_rep_dd_err:.3e}",
    )

    # Independent Bailey & Lopez de Prado (2014) DSR(258) & DSR(265) & PSR(1) check
    var_sr_json = float(p4b["multiple_testing"]["var_sr_hourly"])
    # Also independently compute var_sr_hourly from ALL 258 rounded rows in trials.parquet
    sr_258_pq = trials_df[
        trials_df["phase"].isin(PRIOR_SANITIZED_PHASES | {"phase4b_leverage_rr"})
        & (trials_df["slice"] == "selection")
        & (trials_df["metric_name"] == "net_sharpe")
    ]["metric_value"].astype(float).to_numpy() / math.sqrt(HOURS_PER_YEAR)
    assert len(sr_258_pq) == 258
    var_sr_pq = float(np.var(sr_258_pq, ddof=1))

    max_dsr258_err = 0.0
    max_dsr265_err = 0.0
    max_psr1_err = 0.0
    max_dsr_pq_sens = 0.0
    dsr_summary: dict[str, dict[str, float]] = {}
    for vid in VARIANTS:
        rr = rep_returns[vid]
        rj = by_sel[("acct_10k_top30", "taker_1x", vid)]
        d258 = indep_dsr(rr, 258, var_sr_json)
        d265 = indep_dsr(rr, 265, var_sr_json)
        d258_pq = indep_dsr(rr, 258, var_sr_pq)
        max_dsr258_err = max(max_dsr258_err, abs(d258["dsr"] - rj["dsr_k258"]))
        max_dsr265_err = max(max_dsr265_err, abs(d265["dsr"] - rj["dsr_k265"]))
        max_psr1_err = max(max_psr1_err, abs(d258["psr_k1"] - rj["psr_k1"]))
        max_dsr_pq_sens = max(max_dsr_pq_sens, abs(d258_pq["dsr"] - rj["dsr_k258"]))
        dsr_summary[vid] = {
            "dsr_k258": d258["dsr"],
            "dsr_k265": d265["dsr"],
            "psr_k1": d258["psr_k1"],
            "sr0_ann_k258": d258["sr_0_ann"],
        }
    p1_d258 = indep_dsr(rr_p1, 258, var_sr_json)
    dsr_summary["P1_e6_base"] = {
        "dsr_k258": p1_d258["dsr"],
        "dsr_k265": indep_dsr(rr_p1, 265, var_sr_json)["dsr"],
        "psr_k1": p1_d258["psr_k1"],
        "sr0_ann_k258": p1_d258["sr_0_ann"],
    }
    log.record(
        "PASS" if (max_dsr258_err <= 1e-10 and max_dsr265_err <= 1e-10 and max_psr1_err <= 1e-10) else "FAIL",
        "4i_indep_dsr_258_265_psr1",
        f"max|dDSR258|={max_dsr258_err:.2e}, max|dDSR265|={max_dsr265_err:.2e}, max|dPSR1|={max_psr1_err:.2e}, "
        f"var_sr_pq={var_sr_pq:.10e} vs json={var_sr_json:.10e} (max_dsr_sens={max_dsr_pq_sens:.2e}), "
        f"SR0_ann(258)={p1_d258['sr_0_ann']:.4f}",
    )

    # Independent R4 - L1 trailing-stop ablation check (acct_10k_top30, taker_1x)
    r4_l1_json = p4b["paired_diffs"]["r4_minus_l1"]["acct_10k_top30"]
    pd_chk = paired_block_boot_p4(
        rep_returns["R4_e6_lev2x_trail"],
        rep_returns["L1_e6_lev2x_s24"],
        block_len=BLOCK_LEN_H,
        n_boot=N_BOOT,
        seed=SEED_P4B_BOOT + (hash_id_to_int("acct_10k_top30|R4-L1") % 1000),
    )
    ab_err = max(
        abs(pd_chk["delta_logg_ci_low"] - r4_l1_json["delta_logg_ci_low"]),
        abs(pd_chk["delta_logg_ci_high"] - r4_l1_json["delta_logg_ci_high"]),
        abs(pd_chk["delta_nsr_ci_low"] - r4_l1_json["delta_nsr_ci_low"]),
        abs(pd_chk["delta_nsr_ci_high"] - r4_l1_json["delta_nsr_ci_high"]),
        abs(pd_chk["p_delta_logg_gt0"] - r4_l1_json["p_delta_logg_gt0"]),
        abs(pd_chk["p_delta_nsr_gt0"] - r4_l1_json["p_delta_nsr_gt0"]),
    )
    r4_r = by_sel[("acct_10k_top30", "taker_1x", "R4_e6_lev2x_trail")]
    l1_r = by_sel[("acct_10k_top30", "taker_1x", "L1_e6_lev2x_s24")]
    d_lg_err = abs((r4_r["ann_log_growth"] - l1_r["ann_log_growth"]) - r4_l1_json["delta_logg"])
    d_sr_err = abs((r4_r["net_sharpe"] - l1_r["net_sharpe"]) - r4_l1_json["delta_nsr"])
    d_dd_err = abs((r4_r["max_drawdown_pct"] - l1_r["max_drawdown_pct"]) - r4_l1_json["delta_max_dd_pp"])
    log.record(
        "PASS" if max(ab_err, d_lg_err, d_sr_err, d_dd_err) <= 1e-12 else "FAIL",
        "4j_r4_minus_l1_ablation_parity",
        f"dLogG={r4_l1_json['delta_logg']:+.4f} CI=[{r4_l1_json['delta_logg_ci_low']:+.4f},{r4_l1_json['delta_logg_ci_high']:+.4f}] "
        f"P(>0)={r4_l1_json['p_delta_logg_gt0']*100:.1f}%, dNSR={r4_l1_json['delta_nsr']:+.4f}, max_err={max(ab_err, d_lg_err, d_sr_err, d_dd_err):.2e}",
    )

    # Report headline spot-check (phase4b_report.md matches phase4b_results.json)
    rep_txt = REPORT_MD.read_text(encoding="utf-8")
    spot_strings = [
        "14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7",
        "2997", "3375", "+378", "258",
        "+4,326.03", "+6,395.45", "+11,887.13", "-9,036.03", "-9,610.86", "-8,129.33", "-2,324.63",
        "2.26%", "1.86%", "1.77%",
        "0/7",
    ]
    missing_rep = [s for s in spot_strings if s not in rep_txt]
    log.record(
        "PASS" if not missing_rep else "FAIL",
        "4k_report_md_headline_consistency",
        f"checked={len(spot_strings)} headline strings, missing={missing_rep}",
    )

    return {
        "kelly_table": kelly_table,
        "dsr_summary": dsr_summary,
        "var_sr_json": var_sr_json,
        "var_sr_pq": var_sr_pq,
        "max_cons_84": max_cons_84,
        "max_cons_91": max_cons_91,
        "max_open_time_ms": int(meta["max_open_time_ms"]),
        "max_open_time_utc": str(meta["max_open_time_utc"]),
    }


def check_5_seal_and_live_imports(log: CheckLog, p4b: dict[str, Any]) -> None:
    # 5a. Raw hourly_panel.parquet max(open_time_ms) < 1702857600000
    ts_col = pd.read_parquet(PANEL_PARQUET, columns=["open_time_ms"])["open_time_ms"]
    max_ts = int(ts_col.max())
    assert_unsealed(max_ts)
    log.record(
        "PASS" if max_ts < SEALED_CUTOFF_MS else "FAIL",
        "5a_raw_panel_seal_guard",
        f"max(open_time_ms)={max_ts} < {SEALED_CUTOFF_MS} (2023-12-18T00:00Z)",
    )

    # 5b. AST import scan of run_phase4b_leverage_rr.py for live-order / network / key packages
    src = ENGINE_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ENGINE_PY))
    banned_mods = {
        "ccxt", "binance", "python_binance", "pybit", "requests", "urllib",
        "http", "aiohttp", "websockets", "websocket", "hmac", "boto3", "dotenv",
    }
    bad_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0].lower()
                if top in banned_mods:
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0].lower()
            if top in banned_mods:
                bad_imports.append(node.module)
    log.record(
        "PASS" if not bad_imports else "FAIL",
        "5b_zero_live_exchange_network_imports",
        f"banned_imports={bad_imports}",
    )

    # 5c. Regex scan for live-key / live-order / OI / sealed-date literals in code
    code_no_doc = re.sub(r'""".*?"""', "", src, flags=re.DOTALL)
    key_hits = re.findall(
        r"\b(API_KEY|API_SECRET|SECRET_KEY|BINANCE_KEY|BINANCE_SECRET|create_order|futures_create_order|place_order)\b",
        code_no_doc,
        flags=re.IGNORECASE,
    )
    oi_hits = re.findall(r"\b(open_interest|oi_value|oi_sum|daily/metrics)\b", code_no_doc, flags=re.IGNORECASE)
    # Sealed cutoff appears in assert guard line only
    sealed_ts_lines = [
        (i + 1, ln.strip())
        for i, ln in enumerate(src.splitlines())
        if re.search(r"1702857600000|2023-12-18|2023-12-19|202[4-6]-\d{2}", ln)
        and "assert " not in ln
        and "SEED_" not in ln
    ]
    assert_call_count = len(re.findall(r"assert_unsealed\(", src))
    log.record(
        "PASS" if (not key_hits and not oi_hits and not sealed_ts_lines and assert_call_count >= 1) else "FAIL",
        "5c_zero_keys_orders_oi_sealed_literals",
        f"key_order_hits={key_hits}, oi_hits={oi_hits}, sealed_non_guard_lines={sealed_ts_lines}, assert_unsealed_calls={assert_call_count}",
    )

    # 5d. Zero plot / image files in research/phase4b/
    img_exts = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".pdf"}
    imgs = [p.name for p in PHASE4B_DIR.iterdir() if p.is_file() and p.suffix.lower() in img_exts]
    log.record(
        "PASS" if not imgs else "FAIL",
        "5d_zero_plots_in_phase4b_dir",
        f"image_files={imgs}",
    )

    # 5e. Zero sealed slice values inside phase4b_results.json
    j_max = int(p4b["meta"]["max_open_time_ms"])
    j_slices = set(r["slice"] for r in p4b["results_selection"] + p4b["results_pretrain"])
    log.record(
        "PASS" if (j_max < SEALED_CUTOFF_MS and j_slices == {"pretrain", "selection"}) else "FAIL",
        "5e_results_json_unsealed_only",
        f"json_max_open_time_ms={j_max}, slices={sorted(j_slices)}",
    )


def main() -> int:
    t0 = time.time()
    log = CheckLog()
    print("=== PHASE 4B INDEPENDENT VERIFICATION (Statistician) ===", flush=True)

    p4b = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    check_1_prereg_lock_and_no_weakening(log, p4b)
    trials_df = check_2_trials_ledger(log, p4b)
    check_3_unit_tests(log)
    extra = check_4_quant_parity_dsr_and_replay(log, p4b, trials_df)
    check_5_seal_and_live_imports(log, p4b)

    print("\n--- KEY INDEPENDENTLY COMPUTED SUMMARY ---", flush=True)
    print(f"Kelly table (10k, taker_1x, Sel): {json.dumps(extra['kelly_table'], indent=2)}", flush=True)
    print(f"DSR summary (10k, taker_1x, Sel): {json.dumps(extra['dsr_summary'], indent=2)}", flush=True)
    print(
        f"COUNTS: PASS={log.counts['PASS']} FAIL={log.counts['FAIL']} WARN={log.counts['WARN']} INFO={log.counts['INFO']} "
        f"(elapsed={time.time() - t0:.1f}s)",
        flush=True,
    )
    return 1 if log.counts["FAIL"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
