"""Independent Statistician verification suite for Phase 7.

Author != Verifier. Independently audits:
  1. Preregistration SHA-256 lock across .sha256, phase7_results.json, phase7_stress_results.json
  2. Hard seal (< 1702857600000) across panel/NPZ/JSONs & zero Open Interest references
  3. trials.parquet integrity (5,049 rows, +810 phase7_daily_mtf, K=444/451, 0 dups/NaNs)
     and independent Bailey & Lopez de Prado (2014) skew/kurt DSR(K=444/451) + PSR(1)
  4. RT-P6-02 s_ofi_z centering in [-0.15, +0.15] & RT-P6-03 M6c contiguity/maturity
  5. PyTorch checkpoints (params, finite weights, future-perturbation causality, M6b step-0
     parity), signals_phase7.npz bounds/shape/3-seed mean, scaler/M5 Pre-train isolation
  6. Conservation, G_max, return/LogG/fixed-cost arithmetic, all gate booleans, stress suite
     sanity, DailyLossBreaker 00:00Z rollover check, and independent BacktestEngine replays
     (M5_lin8_s12 $10k & $100, S1_e6btc_s12 $10k, M6b_dmtf_pt_s12 $10k; |dPnL| < $0.05)

Research verification only -- zero live orders, zero exchange keys, zero sealed reads.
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
from scipy.stats import kurtosis, norm, skew
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.config import (
    DEFAULT_PHASE7_SIGNALS,
    AccountConfig,
    BacktestConfig,
    CostConfig,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import load_unsealed_panel
from trade.data.splits import GAP1_START_MS, SEALED_CUTOFF_MS, assert_unsealed
from trade.engine.backtest import BacktestEngine
from trade.risk.breaker import DailyLossBreaker
from trade.signals.daily_mtf import (
    ContiguousChunkSampler,
    DAILY_IN_DIM,
    DAILY_SEQ_LEN,
    EXPECTED_M6A_PARAMS,
    EXPECTED_M6BC_PARAMS,
    EXPECTED_M6_BACKBONE_PARAMS,
    DailyMTFSignal,
    DailyMomentumTransformer,
)
from trade.signals.factors import build_daily_features_12
from trade.signals.meta_linear import M5LinearSignal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PHASE7_DIR = ROOT / "research" / "phase7"
CKPT_DIR = PHASE7_DIR / "checkpoints"
PREREG_MD = PHASE7_DIR / "phase7_preregistration.md"
PREREG_SHA = PHASE7_DIR / "phase7_preregistration.sha256"
EXPECTED_SHA = "268A440369F8E23C8AC45F7EE35BD835308E5554F769C1AE1E45B29389EA7A3E"
RESULTS_JSON = PHASE7_DIR / "phase7_results.json"
STRESS_JSON = PHASE7_DIR / "phase7_stress_results.json"
SIGNALS_NPZ = CKPT_DIR / "signals_phase7.npz"
SCALER_JSON = CKPT_DIR / "scaler_daily12.json"
M5_JSON = CKPT_DIR / "m5_lin8.json"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
HOURLY_PANEL_PARQUET = ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet"

SEEDS_P7 = (20260701, 20260702, 20260703)
HOURS_PER_YEAR = 8760.0
EULER_GAMMA = 0.5772156649015329
EXPECTED_TRIALS_ROWS = 5049
EXPECTED_P7_ROWS = 810
EXPECTED_K_NOMINAL = 444
EXPECTED_K_AUDIT = 451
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
    "phase6a_new_edges", "phase6b_transformer",
}
P1_SEL_LOGG = 0.1524
P1_SEL_NSR = 1.1590
P1_PRE_LOGG = 0.1349
L1_SEL_LOGG = 0.3045
L1_SEL_NSR = 1.2255
L3_SEL_LOGG = 0.6634
L3_SEL_NSR = 1.2978
BAR_A_SEL_LOGG = 1.1437
BAR_A_PRE_LOGG = 0.3547

RESULTS: list[dict[str, Any]] = []


def record(check_id: str, status: str, detail: str) -> None:
    assert status in ("PASS", "FAIL", "WARN")
    RESULTS.append({"id": check_id, "status": status, "detail": detail})
    print(f"[{status:4s}] {check_id}: {detail}", flush=True)


def indep_dsr(returns: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    """Independent Bailey & Lopez de Prado (2014) DSR using scipy.stats.norm."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    sd = float(np.std(r, ddof=1))
    sr_h = float(np.mean(r) / sd) if sd > 1e-15 else 0.0
    if k_trials <= 1 or var_sr_hourly <= 0.0:
        sr0_h = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr0_h = math.sqrt(var_sr_hourly) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    sk = float(skew(r, bias=False)) if n >= 3 and sd > 1e-15 else 0.0
    # Fisher excess kurtosis vs Pearson kurtosis: BLP(2014) uses Pearson kurtosis (normal=3)
    k_pearson = float(kurtosis(r, fisher=False, bias=False)) if n >= 4 and sd > 1e-15 else 3.0
    denom_sq = 1.0 - sk * sr_h + ((k_pearson - 1.0) / 4.0) * (sr_h ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (sr_h - sr0_h) * math.sqrt(max(n - 1, 1)) / denom
    dsr_val = float(norm.cdf(z))
    return {
        "dsr": dsr_val,
        "sr0_ann": sr0_h * math.sqrt(HOURS_PER_YEAR),
        "sr_ann": sr_h * math.sqrt(HOURS_PER_YEAR),
        "skew": sk,
        "kurt_pearson": k_pearson,
        "n": n,
    }


def _scan_oi_refs(directories: list[Path]) -> tuple[list[str], int]:
    """Scan Python source files for Open Interest column reads/code references.

    Ignores comments, docstrings, and explicit ``assert_zero_oi_panel`` field-name guards
    (tracked separately in ``guard_lines``).
    """
    pat = re.compile(
        r"\b(sum_open_interest|open_interest|open_interest_value|oi_value|oi_usd|oi_ratio|oi_chg|oi_z)\b",
        re.IGNORECASE,
    )
    hits: list[str] = []
    guard_lines = 0
    for d in directories:
        for p in sorted(d.rglob("*.py")):
            if p.name == "verify_phase7.py":
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(text, filename=str(p))
                doc_lines: set[int] = set()
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                            for ln in range(node.body[0].lineno, node.body[0].end_lineno + 1):
                                doc_lines.add(ln)
            except SyntaxError:
                doc_lines = set()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if lineno in doc_lines:
                    continue
                code_part = line.split("#", 1)[0]
                if not code_part.strip():
                    continue
                if re.search(r"zero_oi|0\s+oi|no\s+oi|not\s+oi", code_part, re.IGNORECASE):
                    continue
                m = pat.search(code_part)
                if m:
                    # Explicit negative guard scanning dataclass field names for prohibition
                    if ("in fn.lower()" in code_part or "in f.name.lower()" in code_part) and "open_interest" in code_part.lower():
                        guard_lines += 1
                        continue
                    hits.append(f"{p.relative_to(ROOT)}:{lineno}: {code_part.strip()[:100]}")
    return hits, guard_lines


def main() -> int:
    t0 = time.perf_counter()
    print("=== Phase 7 Independent Statistician Verification ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Preregistration SHA-256 Lock
    # ------------------------------------------------------------------
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    stress = json.loads(STRESS_JSON.read_text(encoding="utf-8"))
    sha_file_val = PREREG_SHA.read_text(encoding="utf-8").strip().split()[0].upper()
    sha_actual = hashlib.sha256(PREREG_MD.read_bytes()).hexdigest().upper()
    sha_res = str(res.get("prereg_sha256", "")).upper()
    sha_stress = str(stress.get("prereg_sha256", "")).upper()

    ok_1a = (sha_actual == EXPECTED_SHA == sha_file_val == sha_res == sha_stress)
    record(
        "1a_prereg_sha256_lock",
        "PASS" if ok_1a else "FAIL",
        f"actual={sha_actual[:16]}... file={sha_file_val[:16]}... res={sha_res[:16]}... stress={sha_stress[:16]}... (expected={EXPECTED_SHA[:16]}...)",
    )
    # Note filename: phase7_preregistration.sha256 (not .md.sha256)
    alt_sha_exists = (PHASE7_DIR / "phase7_preregistration.md.sha256").exists()
    record(
        "1b_prereg_sha_filename_note",
        "PASS",
        f"phase7_preregistration.sha256 exists={PREREG_SHA.exists()}, .md.sha256 exists={alt_sha_exists} (matches Prereg Sec 7 link)",
    )

    # ------------------------------------------------------------------
    # 2. Hard Seal (< 1702857600000), Zero OI, Zero Plots
    # ------------------------------------------------------------------
    hp_ts = pd.read_parquet(HOURLY_PANEL_PARQUET, columns=["open_time_ms"])["open_time_ms"]
    hp_max = int(hp_ts.max())
    assert_unsealed(hp_ts.to_numpy(), "verify_phase7_hourly_panel")
    npz = np.load(SIGNALS_NPZ)
    npz_max = int(np.max(npz["day_ts_ms"]))
    assert_unsealed(npz["day_ts_ms"], "verify_phase7_npz")
    res_max = int(res["meta"]["max_open_time_ms"])
    stress_max = int(stress["meta"]["max_open_time_ms"])
    ok_2a = all(x < SEALED_CUTOFF_MS for x in (hp_max, npz_max, res_max, stress_max))
    record(
        "2a_hard_seal_timestamps",
        "PASS" if ok_2a else "FAIL",
        f"hourly_panel={hp_max}, npz={npz_max}, results={res_max}, stress={stress_max} (< {SEALED_CUTOFF_MS})",
    )

    oi_hits, oi_guard_lines = _scan_oi_refs([SRC / "trade", PHASE7_DIR])
    import pyarrow.parquet as pq
    hp_schema_cols = [f.name for f in pq.read_schema(HOURLY_PANEL_PARQUET)]
    hp_oi_cols = [c for c in hp_schema_cols if "open_interest" in c.lower() or c.lower().startswith("oi_")]
    ok_2b = (len(oi_hits) == 0) and (len(hp_oi_cols) == 0)
    record(
        "2b_zero_oi_columns_and_refs",
        "PASS" if ok_2b else "FAIL",
        f"code_oi_hits={len(oi_hits)}, guard_lines_allowlisted={oi_guard_lines}, panel_oi_cols={len(hp_oi_cols)}" + (f" sample={oi_hits[:3]}" if oi_hits else ""),
    )

    plot_files = [p.name for p in PHASE7_DIR.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".svg")]
    record(
        "2c_zero_plots_in_phase7",
        "PASS" if len(plot_files) == 0 else "FAIL",
        f"plot_files={len(plot_files)} {plot_files[:5]}",
    )

    # ------------------------------------------------------------------
    # 3. Trials Ledger Integrity & Exact DSR(K=444 / 451) Audit
    # ------------------------------------------------------------------
    trials = pd.read_parquet(TRIALS_PARQUET)
    ok_3a = (
        trials.shape == (EXPECTED_TRIALS_ROWS, 15)
        and list(trials.columns) == CANONICAL_COLS
        and int(trials["trial_id"].duplicated().sum()) == 0
    )
    record(
        "3a_trials_shape_schema_dups",
        "PASS" if ok_3a else "FAIL",
        f"shape={trials.shape}, cols_match={list(trials.columns)==CANONICAL_COLS}, dup_ids={int(trials['trial_id'].duplicated().sum())}",
    )

    p7_df = trials[trials["phase"] == "phase7_daily_mtf"].copy()
    p7_ids = p7_df["trial_id"].tolist()
    expected_ids = [f"P7-{i}" for i in range(4240, 5050)]
    p7_nans_mv = int(p7_df["metric_value"].isna().sum())
    p7_metrics = set(p7_df["metric_name"].unique())
    p7_n_configs = int(len(p7_df) // 9)
    p7_slice_set = set(p7_df["slice"].unique())
    p7_metric_counts = p7_df["metric_name"].value_counts().to_dict()
    ok_3b = (
        len(p7_df) == EXPECTED_P7_ROWS
        and p7_ids == expected_ids
        and p7_nans_mv == 0
        and p7_metrics == EXPECTED_METRICS
        and all(v == 90 for v in p7_metric_counts.values())
        and p7_slice_set == {"selection"}
    )
    record(
        "3b_phase7_trials_rows_ids_nans",
        "PASS" if ok_3b else "FAIL",
        f"rows={len(p7_df)}, id_range={p7_ids[0]}..{p7_ids[-1]}, mv_nans={p7_nans_mv}, configs={p7_n_configs}, slices={p7_slice_set}",
    )

    # K_nominal = 444 across sanitized phases (drop duplicate phase2_round1)
    san_sel_sr_df = trials[
        trials["phase"].isin(SANITIZED_PRIOR_PHASES | {"phase7_daily_mtf"})
        & (trials["slice"] == "selection")
        & (trials["metric_name"] == "net_sharpe")
    ]
    k_nom_actual = len(san_sel_sr_df)
    # Audit grid K = K_nominal + 7 (phase2/4 historical grid count)
    mt = res["multiple_testing"]
    var_sr_pq = float(np.var(san_sel_sr_df["metric_value"].astype(float).to_numpy() / math.sqrt(HOURS_PER_YEAR), ddof=1))
    var_sr_json = float(mt["var_sr_hourly"])
    dvar = abs(var_sr_pq - var_sr_json)
    ok_3c = (
        k_nom_actual == EXPECTED_K_NOMINAL
        and int(mt["k_nominal_exiting"]) == EXPECTED_K_NOMINAL
        and int(mt["k_audit_exiting"]) == EXPECTED_K_AUDIT
        and dvar < 1e-11
    )
    record(
        "3c_k_nominal_audit_and_var_sr",
        "PASS" if ok_3c else "FAIL",
        f"K_nom={k_nom_actual}, K_audit={mt['k_audit_exiting']}, var_pq={var_sr_pq:.10e}, var_json={var_sr_json:.10e}, |d|={dvar:.3e}",
    )

    # Check trials.parquet dsr_running matches results_selection dsr_k444 exactly (RT-P6-07 fix!)
    sel_lookup = {
        (r["variant_id"], r["cost_regime"], r["universe"], int(r["account_size_usdt"])): r
        for r in res["results_selection"]
    }
    max_dsr_ledger_err = 0.0
    max_sr_ledger_err = 0.0
    max_logg_ledger_err = 0.0
    k451_note_mismatches = 0
    for _, row in p7_df.iterrows():
        vid, cname = str(row["variant_name"]).split("|", 1)
        r = sel_lookup[(vid, cname, str(row["universe"]), int(row["account_size_usdt"]))]
        mn = str(row["metric_name"])
        mv = float(row["metric_value"])
        if mn == "dsr_running":
            max_dsr_ledger_err = max(max_dsr_ledger_err, abs(mv - float(r["dsr_k444"])))
            m_k451 = re.search(r"dsr_k451=([0-9.]+)", str(row["notes"]))
            if not m_k451 or abs(float(m_k451.group(1)) - float(r["dsr_k451"])) > 5e-5:
                k451_note_mismatches += 1
        elif mn == "net_sharpe":
            max_sr_ledger_err = max(max_sr_ledger_err, abs(mv - float(r["net_sharpe"])))
        elif mn == "net_log_growth_ann":
            max_logg_ledger_err = max(max_logg_ledger_err, abs(mv - float(r["ann_log_growth"])))
    ok_3d = (max_dsr_ledger_err < 1e-12) and (max_sr_ledger_err < 1e-12) and (max_logg_ledger_err < 1e-12) and (k451_note_mismatches == 0)
    record(
        "3d_trials_dsr_running_exact_k444",
        "PASS" if ok_3d else "FAIL",
        f"max|dsr_run-k444|={max_dsr_ledger_err:.2e}, max|sr|={max_sr_ledger_err:.2e}, max|logg|={max_logg_ledger_err:.2e}, k451_note_mismatch={k451_note_mismatches}",
    )

    # Check stress suite left trials.parquet untouched at 5,049
    ok_3e = (
        int(stress["meta"]["trials_rows_before"]) == EXPECTED_TRIALS_ROWS
        and int(stress["meta"]["trials_rows_after"]) == EXPECTED_TRIALS_ROWS
        and len(trials) == EXPECTED_TRIALS_ROWS
    )
    record(
        "3e_stress_suite_trials_untouched",
        "PASS" if ok_3e else "FAIL",
        f"stress_before={stress['meta']['trials_rows_before']}, stress_after={stress['meta']['trials_rows_after']}, actual={len(trials)}",
    )

    # ------------------------------------------------------------------
    # 4. Scaler / M5 Pre-train Isolation & RT-P6-02 / RT-P6-03 Checks
    # ------------------------------------------------------------------
    scaler = json.loads(SCALER_JSON.read_text(encoding="utf-8"))
    m5_ckpt = json.loads(M5_JSON.read_text(encoding="utf-8"))
    ok_4a = (
        scaler["fit_slice"] == "pretrain_top30_pit_daily00"
        and int(scaler["fit_end_ms"]) < GAP1_START_MS
        and int(m5_ckpt["max_label_end_ms"]) < GAP1_START_MS
        and len(m5_ckpt["weights_vec"]) == 8
        and all(math.isfinite(float(w)) for w in m5_ckpt["weights_vec"])
    )
    record(
        "4a_scaler_m5_pretrain_isolation",
        "PASS" if ok_4a else "FAIL",
        f"scaler_fit_end={scaler['fit_end_ms']} < GAP1={GAP1_START_MS}, m5_max_label_end={m5_ckpt['max_label_end_ms']} < GAP1, m5_params={len(m5_ckpt['weights_vec'])}",
    )

    # Verify M6c contiguity/maturity: JSON stats + independent sampler fuzz test + AST check
    m6c_stats = res["m6_training"]["m6c_stats_by_seed"]
    m6c_gaps = {k: int(v["max_target_minus_cutoff_ms"]) for k, v in m6c_stats.items()}
    m6c_weeks = {k: int(v["n_weeks"]) for k, v in m6c_stats.items()}
    day_ts_ms = np.asarray(npz["day_ts_ms"], dtype=np.int64)
    sampler = ContiguousChunkSampler(day_ts_ms, chunk_len=16, recent_days=60)
    rng_fuzz = np.random.default_rng(99999)
    dup_cnt = 0
    bad_space_cnt = 0
    for _ in range(200):
        med = int(rng_fuzz.integers(100, len(day_ts_ms) - 1))
        for ch in sampler.sample_pair(med, 0, rng_fuzz):
            if len(np.unique(ch)) != 16:
                dup_cnt += 1
            if not np.all(np.diff(day_ts_ms[ch]) == 86_400_000):
                bad_space_cnt += 1
    dmtf_src = (SRC / "trade" / "signals" / "daily_mtf.py").read_text(encoding="utf-8")
    has_26h_cutoff = "t_ms - 26 * 3_600_000" in dmtf_src
    has_val_contig = "np.all(np.diff(day_ts_ms[val_days]) == DAY_MS)" in dmtf_src
    ok_4b = (
        all(g <= 0 for g in m6c_gaps.values())
        and all(w == 61 for w in m6c_weeks.values())
        and dup_cnt == 0
        and bad_space_cnt == 0
        and has_26h_cutoff
        and has_val_contig
    )
    record(
        "4b_m6c_contiguity_maturity_rt_p6_03",
        "PASS" if ok_4b else "FAIL",
        f"gaps_ms={m6c_gaps}, weeks={m6c_weeks}, fuzz_dups={dup_cnt}, fuzz_bad_spacing={bad_space_cnt}, 26h_cutoff={has_26h_cutoff}, val_contig={has_val_contig}",
    )

    # ------------------------------------------------------------------
    # 5. PyTorch Checkpoints, Causality, M6b Step-0 Parity & NPZ Bounds
    # ------------------------------------------------------------------
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    ckpt_ok = True
    ckpt_msgs: list[str] = []
    max_causal_delta = 0.0
    rng_t = torch.Generator().manual_seed(12345)
    x_base = torch.randn((4, DAILY_SEQ_LEN, DAILY_IN_DIM), generator=rng_t)

    def _causal_check(model: torch.nn.Module) -> float:
        model.eval()
        # Perturb positions >= 16 and verify output using prefix [:16] is identical
        x_p = x_base.clone()
        x_p[:, 16:, :] = x_p[:, 16:, :] + 100.0
        with torch.no_grad():
            o1 = model(x_base[:, :16, :])
            o2 = model(x_p[:, :16, :])
            d_pref = float((o1 - o2).abs().max().item())
            # Direct full-sequence check via encoder hidden states at token k=15
            h1 = model.encoder(model.drop(model.input_proj(x_base) + model.pos_enc[:, :DAILY_SEQ_LEN, :]), mask=model.causal_mask[:DAILY_SEQ_LEN, :DAILY_SEQ_LEN], is_causal=True)
            h2 = model.encoder(model.drop(model.input_proj(x_p) + model.pos_enc[:, :DAILY_SEQ_LEN, :]), mask=model.causal_mask[:DAILY_SEQ_LEN, :DAILY_SEQ_LEN], is_causal=True)
            d_hid = float((h1[:, :16, :] - h2[:, :16, :]).abs().max().item())
        return max(d_pref, d_hid)

    for s in SEEDS_P7:
        for tag, path, htype, exp_p in [
            (f"m6a_{s}", CKPT_DIR / f"m6a_seed{s}.pt", "multi_horizon", EXPECTED_M6A_PARAMS),
            (f"m6b_{s}", CKPT_DIR / f"m6b_seed{s}.pt", "scalar", EXPECTED_M6BC_PARAMS),
            (f"m6c_{s}", CKPT_DIR / f"m6c_seed{s}_final.pt", "scalar", EXPECTED_M6BC_PARAMS),
        ]:
            m = DailyMomentumTransformer(head_type=htype)
            sd = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            m.load_state_dict(sd)
            n_params = sum(p.numel() for p in m.parameters())
            bb_params = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("head."))
            all_finite = all(bool(torch.isfinite(p).all().item()) for p in m.parameters())
            cd = _causal_check(m)
            max_causal_delta = max(max_causal_delta, cd)
            if n_params != exp_p or bb_params != EXPECTED_M6_BACKBONE_PARAMS or not all_finite or cd != 0.0:
                ckpt_ok = False
                ckpt_msgs.append(f"{tag}(p={n_params},bb={bb_params},fin={all_finite},cd={cd})")
    record(
        "5a_pytorch_checkpoints_params_causality",
        "PASS" if ckpt_ok else "FAIL",
        f"torch={torch.__version__}, 9/9 ckpts loaded, params=4739/4705 (bb=4688), max|future_pert_d|={max_causal_delta:.1e}, issues={ckpt_msgs}",
    )

    # Fresh M6b step-0 zero-init parity vs M5
    m_fresh = DailyMomentumTransformer(head_type="scalar")
    m_fresh.init_zero_residual_head()
    m_fresh.eval()
    with torch.no_grad():
        res_step0 = 0.50 * torch.tanh(m_fresh(x_base).squeeze(-1)).numpy()
    s_m5_dummy = np.array([0.25, -0.60, 0.0, 0.99], dtype=np.float64)
    step0_err = float(np.max(np.abs(np.clip(s_m5_dummy + res_step0, -1.0, 1.0) - s_m5_dummy)))
    json_step0 = res["m6_training"]["m6b_step0_max_abs_err_by_seed"]
    ok_5b = (step0_err == 0.0) and all(float(v) == 0.0 for v in json_step0.values())
    record(
        "5b_m6b_step0_zero_init_parity",
        "PASS" if ok_5b else "FAIL",
        f"fresh_max|d|={step0_err:.1e}, json_by_seed={json_step0}",
    )

    # signals_phase7.npz shape, bounds [-1, 1], and exact 3-seed unweighted mean
    sig_keys = ["sig_E6", "sig_S1", "sig_M5", "sig_M6a", "sig_M6b", "sig_M6c"]
    oob: list[str] = []
    shapes_ok = (len(npz["day_ts_ms"]) == 1112 and len(npz["symbols"]) == 136)
    for k in sig_keys:
        arr = np.asarray(npz[k], dtype=np.float64)
        if arr.shape != (1112, 136):
            shapes_ok = False
        fin = arr[np.isfinite(arr)]
        if fin.size == 0 or float(np.min(fin)) < -1.0 - 1e-12 or float(np.max(fin)) > 1.0 + 1e-12:
            oob.append(k)
    import warnings
    mean_errs: dict[str, float] = {}
    for ens_k, seed_k in [("sig_M6a", "sig_M6a_seeds"), ("sig_M6b", "sig_M6b_seeds"), ("sig_M6c", "sig_M6c_seeds")]:
        sa = np.asarray(npz[seed_k], dtype=np.float64)
        if sa.shape != (3, 1112, 136):
            shapes_ok = False
        ens = np.asarray(npz[ens_k], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m_calc = np.nanmean(sa, axis=0)
        ok_m = np.isfinite(ens) & np.isfinite(m_calc)
        mean_errs[ens_k] = float(np.max(np.abs(ens[ok_m] - m_calc[ok_m]))) if np.any(ok_m) else float("nan")
    ok_5c = shapes_ok and len(oob) == 0 and all(v < 1e-12 for v in mean_errs.values())
    record(
        "5c_signals_npz_shape_bounds_seed_mean",
        "PASS" if ok_5c else "FAIL",
        f"shapes_ok={shapes_ok}, oob={oob}, max|ens-mean(seeds)|={ {k: f'{v:.2e}' for k, v in mean_errs.items()} }",
    )

    # Stale default path check in src/trade/config.py
    if not DEFAULT_PHASE7_SIGNALS.exists():
        record(
            "5d_config_default_signals_path",
            "WARN",
            f"src/trade/config.py DEFAULT_PHASE7_SIGNALS={DEFAULT_PHASE7_SIGNALS} does NOT exist; actual NPZ is at {SIGNALS_NPZ}",
        )
    else:
        record("5d_config_default_signals_path", "PASS", f"exists={DEFAULT_PHASE7_SIGNALS}")

    # ------------------------------------------------------------------
    # 6. Arithmetic, Conservation, G_max, Fixed Costs & All Gate Booleans
    # ------------------------------------------------------------------
    all_rows = res["results_selection"] + res["results_pretrain"]
    max_cons = max(abs(float(r["conservation_err_usdt"])) for r in all_rows)
    max_pnl_err = max(abs(float(r["net_pnl_usdt"]) - (float(r["equity_end_usdt"]) - float(r["equity_start_usdt"]))) for r in all_rows)
    max_logg_err = max(abs(float(r["ann_log_growth"]) - math.log(float(r["equity_end_usdt"]) / float(r["equity_start_usdt"])) / float(r["years"])) for r in all_rows)
    max_mocomp_err = max(abs(float(r["monthly_comp_return_pct"]) - (math.exp(float(r["ann_log_growth"]) / 12.0) - 1.0) * 100.0) for r in all_rows)
    gmax_fails = [
        f"{r['variant_id']}|{r['track_id']}|{r['slice']}"
        for r in all_rows
        if float(r["max_gross_trade_time"]) > float(r["g_max"]) + 1e-9
    ]
    ok_6a = (max_cons < 1e-6) and (max_pnl_err < 1e-6) and (max_logg_err < 1e-9) and (max_mocomp_err < 1e-6) and (len(gmax_fails) == 0)
    record(
        "6a_conservation_return_logg_gmax",
        "PASS" if ok_6a else "FAIL",
        f"rows={len(all_rows)}, max_cons={max_cons:.2e}, max_pnl={max_pnl_err:.2e}, max_logg={max_logg_err:.2e}, max_mocomp={max_mocomp_err:.2e}, gmax_fails={len(gmax_fails)}",
    )

    # Fixed-cost arithmetic ($0/$2/$5/$10/$20/mo) across all 180 rows (incl. $100 alt5_nosurv)
    max_fc_err = 0.0
    max_fc_100_err = 0.0
    for r in all_rows:
        fc = r["fixed_cost_scenarios"]
        months = float(r["months"])
        pnl = float(r["net_pnl_usdt"])
        eq0 = float(r["equity_start_usdt"])
        for tier in (0, 2, 5, 10, 20):
            key = f"${tier}/mo"
            d = fc[key]
            exp_drag = float(tier) * months
            exp_net = pnl - exp_drag
            exp_ret = (exp_net / eq0) * 100.0
            err = max(
                abs(float(d["fixed_drag_usdt"]) - exp_drag),
                abs(float(d["net_pnl_after_fixed_usdt"]) - exp_net),
                abs(float(d["net_return_after_fixed_pct"]) - exp_ret),
            )
            max_fc_err = max(max_fc_err, err)
            if abs(eq0 - 100.0) < 1e-9:
                max_fc_100_err = max(max_fc_100_err, err)
    ok_6b = max_fc_err < 1e-9
    record(
        "6b_fixed_cost_tiers_arithmetic",
        "PASS" if ok_6b else "FAIL",
        f"max_err_all={max_fc_err:.2e}, max_err_$100={max_fc_100_err:.2e} across $0/$2/$5/$10/$20/mo",
    )

    # Verify all preliminary gate booleans (P7-1X_pre_stress, P7-2X, P7-5X, BAR-A)
    pre_10k_1x = {
        r["variant_id"]: r for r in res["results_pretrain"]
        if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    }
    sel_10k_1x = {
        r["variant_id"]: r for r in res["results_selection"]
        if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    }
    sel_10k_2x = {
        r["variant_id"]: r for r in res["results_selection"]
        if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_2x"
    }
    gate_mismatches: list[str] = []
    for vid, g in res["preliminary_gates"]["by_variant"].items():
        r1 = sel_10k_1x[vid]
        r2 = sel_10k_2x[vid]
        rp = pre_10k_1x[vid]
        bar_a = (
            float(r1["monthly_comp_return_pct"]) >= 10.0
            and float(r1["ann_log_growth"]) >= BAR_A_SEL_LOGG
            and (not bool(r1["ruin"])) and int(r1["liquidations"]) == 0
            and float(r2["ann_log_growth"]) > 0.0
            and float(rp["monthly_comp_return_pct"]) >= 3.0
            and float(rp["ann_log_growth"]) >= BAR_A_PRE_LOGG
        )
        exp_bar_a = "PASS" if bar_a else "FAIL"
        if g["BAR-A"] != exp_bar_a:
            gate_mismatches.append(f"{vid}:BAR-A {g['BAR-A']}!={exp_bar_a}")
        if r1["mode"] == "1x":
            p1x_num = (
                float(r1["ann_log_growth"]) > P1_SEL_LOGG
                and float(r1["net_sharpe"]) > P1_SEL_NSR
                and float(r1["p_dd30_12m"]) < 0.05
                and float(r1["p_dd30_12m_tail_rho1"]) < 0.05
                and (not bool(r1["ruin"])) and int(r1["liquidations"]) == 0
                and float(r2["ann_log_growth"]) > 0.0
                and float(rp["ann_log_growth"]) >= P1_PRE_LOGG
            )
            exp_p1x = "EXCLUDED_POST_HOC" if r1["role"] == "POST_HOC_ABLATION_BENCHMARK" else ("PASS" if p1x_num else "FAIL")
            if g["P7-1X_pre_stress"] != exp_p1x:
                gate_mismatches.append(f"{vid}:P7-1X {g['P7-1X_pre_stress']}!={exp_p1x}")
        elif r1["mode"] == "2x":
            p2x = (
                float(r1["ann_log_growth"]) > L1_SEL_LOGG
                and float(r1["net_sharpe"]) > L1_SEL_NSR
                and (not bool(r1["ruin"])) and int(r1["liquidations"]) == 0
                and float(r2["ann_log_growth"]) > 0.0
            )
            exp_p2x = "PASS" if p2x else "FAIL"
            if g["P7-2X"] != exp_p2x:
                gate_mismatches.append(f"{vid}:P7-2X {g['P7-2X']}!={exp_p2x}")
        elif r1["mode"] == "5x":
            p5x = (
                float(r1["ann_log_growth"]) > L3_SEL_LOGG
                and float(r1["net_sharpe"]) > L3_SEL_NSR
                and (not bool(r1["ruin"])) and int(r1["liquidations"]) == 0
                and float(r2["ann_log_growth"]) > 0.0
            )
            exp_p5x = "PASS" if p5x else "FAIL"
            if g["P7-5X"] != exp_p5x:
                gate_mismatches.append(f"{vid}:P7-5X {g['P7-5X']}!={exp_p5x}")
    record(
        "6c_preliminary_gates_exact",
        "PASS" if len(gate_mismatches) == 0 else "FAIL",
        f"checked=15 variants (P7-1X/2X/5X/BAR-A), mismatches={len(gate_mismatches)} {gate_mismatches[:5]}",
    )

    # Verify stress suite top-blind selection, parity, and final P7-1X gates
    stress_10k_map = {x["variant_id"]: x for x in stress["results"]["acct_10k_top30"]}
    top_blind_expected: dict[str, str] = {}
    for md in ("1x", "2x", "5x"):
        cands = [r for r in sel_10k_1x.values() if r["mode"] == md and r["role"] != "POST_HOC_ABLATION_BENCHMARK"]
        top_blind_expected[md] = max(cands, key=lambda x: float(x["ann_log_growth"]))["variant_id"]
    top_blind_ok = (stress["meta"]["top_blind_models"] == top_blind_expected)
    stress_parity_ok = float(stress["meta"]["max_parity_abs_diff_usdt"]) < 1e-6
    p7_final_mismatches: list[str] = []
    for g in stress["p7_1x_gates"]:
        vid = g["variant_id"]
        sx = stress_10k_map[vid]
        c = g["checks"]
        exp_ex_sol = float(sx["ex_SOLUSDT"]["ann_log_growth"]) > 0.0
        exp_ex_2303 = float(sx["ex_2023_03"]["ann_log_growth"]) > 0.0
        exp_2x = float(sx["taker_2x"]["ann_log_growth"]) > 0.0
        if c["ex_SOLUSDT_logg_gt_0"] != exp_ex_sol or c["ex_2023_03_logg_gt_0"] != exp_ex_2303 or c["taker_2x_logg_gt_0"] != exp_2x:
            p7_final_mismatches.append(f"{vid}:conc/2x")
        if g["role"] == "POST_HOC_ABLATION_BENCHMARK" and g["status"] != "EXCLUDED_POST_HOC":
            p7_final_mismatches.append(f"{vid}:post_hoc_status")
    ok_6d = top_blind_ok and stress_parity_ok and len(p7_final_mismatches) == 0
    record(
        "6d_stress_suite_gates_and_parity",
        "PASS" if ok_6d else "FAIL",
        f"top_blind_ok={top_blind_ok} ({top_blind_expected}), max_parity=${stress['meta']['max_parity_abs_diff_usdt']:.2e}, gate_mismatches={p7_final_mismatches}",
    )

    # Confirm DailyLossBreaker 00:00Z rollover gap reported in phase7_stress_report.md
    brk = DailyLossBreaker(limit_frac=0.25)
    ts_d0 = 1_673_136_000_000  # 2023-01-08 00:00:00Z
    ts_d1 = ts_d0 + 86_400_000  # 2023-01-09 00:00:00Z
    brk.update(ts_d0 + 23 * 3_600_000, 100.0)
    halted_at_rollover = brk.update(ts_d1, 60.0)  # -40% gap right at 00:00Z!
    record(
        "6e_breaker_00z_rollover_gap",
        "WARN" if not halted_at_rollover else "PASS",
        f"confirmed src/trade/risk/breaker.py resets day_start_equity=60.0 before checking -40% bar at 00:00Z (halted={halted_at_rollover}; forward-fix recommended)",
    )

    # ------------------------------------------------------------------
    # 7. Load Unsealed Panel -> Independent s_ofi_z Check & 4 Replays
    # ------------------------------------------------------------------
    print("[panel] Loading unsealed panel for independent s_ofi_z & BacktestEngine replays...", flush=True)
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_phase7_loaded_panel")

    # 7a. Independent s_ofi_z (RT-P6-02) check via build_daily_features_12
    feats = build_daily_features_12(panel, assert_ofi_centered=False)
    ofi_diag_indep = feats["ofi_diagnostics"]
    ofi_mean_indep = float(ofi_diag_indep["pretrain_mean"])
    ofi_mean_json = float(res["unit_tests"]["ofi_diagnostics"]["pretrain_mean"])
    ofi_mean_scaler = float(scaler["mean"][4])
    ok_7a = (
        -0.15 <= ofi_mean_indep <= 0.15
        and abs(ofi_mean_indep - ofi_mean_json) < 1e-12
        and abs(ofi_mean_indep - ofi_mean_scaler) < 1e-12
    )
    record(
        "7a_s_ofi_z_centering_rt_p6_02",
        "PASS" if ok_7a else "FAIL",
        f"indep_mean={ofi_mean_indep:+.6f} (in [-0.15,+0.15]), json={ofi_mean_json:+.6f}, scaler={ofi_mean_scaler:+.6f}, %<0={ofi_diag_indep['pretrain_pct_neg']:.2f}%, BTC%>0={ofi_diag_indep['pretrain_btc_pct_pos']:.2f}%, %|s|>0.9={ofi_diag_indep['pretrain_pct_abs_gt_09']:.2f}%",
    )

    # 7b. Independent BacktestEngine replays: M5_lin8_s12 ($10k & $100), S1_e6btc_s12 ($10k), M6b_dmtf_pt_s12 ($10k)
    engine = BacktestEngine(panel=panel)
    day_ts = np.asarray(npz["day_ts_ms"], dtype=np.int64)
    replay_specs = [
        (
            "M5_lin8_s12", "top30_pit", 10_000.0,
            StrategyConfig(name="m5_lin8_replay_10k", signal_family="m5_lin8", sigma_target=0.12, g_max=1.0),
            M5LinearSignal(weights_path=M5_JSON, precomputed_daily=np.asarray(npz["sig_M5"], dtype=np.float64), day_ts_ms=day_ts),
        ),
        (
            "M5_lin8_s12", "alt5_pit_nosurv", 100.0,
            StrategyConfig(name="m5_lin8_replay_100", signal_family="m5_lin8", sigma_target=0.12, g_max=1.0),
            M5LinearSignal(weights_path=M5_JSON, precomputed_daily=np.asarray(npz["sig_M5"], dtype=np.float64), day_ts_ms=day_ts),
        ),
        (
            "S1_e6btc_s12", "top30_pit", 10_000.0,
            get_strategy_preset("s1_e6_btc"),
            None,
        ),
        (
            "M6b_dmtf_pt_s12", "top30_pit", 10_000.0,
            StrategyConfig(name="m6b_replay_10k", signal_family="m6b_dmtf", sigma_target=0.12, g_max=1.0),
            DailyMTFSignal(name="m6b_dmtf", precomputed_daily=np.asarray(npz["sig_M6b"], dtype=np.float64), day_ts_ms=day_ts),
        ),
    ]

    max_dsr444_indep_err = 0.0
    max_dsr451_indep_err = 0.0
    max_psr1_indep_err = 0.0
    for vid, univ, eq0, scfg, smod in replay_specs:
        cfg = BacktestConfig(
            strategy=scfg,
            account=AccountConfig(account_size_usdt=eq0, universe=univ),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        bt = engine.run(cfg, signal_model=smod)
        rep_pnl = float(bt.metrics["net_pnl_usdt"])
        rep_sr = float(bt.metrics["net_sharpe"])
        rep_lg = float(bt.metrics["ann_log_growth"])
        ref = sel_lookup[(vid, "taker_1x", univ, int(eq0))]
        dpnl = abs(rep_pnl - float(ref["net_pnl_usdt"]))
        dsr_i444 = indep_dsr(bt.hourly_net_r, EXPECTED_K_NOMINAL, var_sr_pq)
        dsr_i451 = indep_dsr(bt.hourly_net_r, EXPECTED_K_AUDIT, var_sr_pq)
        psr_i1 = indep_dsr(bt.hourly_net_r, 1, var_sr_pq)
        e444 = abs(dsr_i444["dsr"] - float(ref["dsr_k444"]))
        e451 = abs(dsr_i451["dsr"] - float(ref["dsr_k451"]))
        e1 = abs(psr_i1["dsr"] - float(ref["psr_k1"]))
        max_dsr444_indep_err = max(max_dsr444_indep_err, e444)
        max_dsr451_indep_err = max(max_dsr451_indep_err, e451)
        max_psr1_indep_err = max(max_psr1_indep_err, e1)
        ok_rep = (dpnl < 0.05) and (abs(rep_sr - float(ref["net_sharpe"])) < 1e-4) and (abs(rep_lg - float(ref["ann_log_growth"])) < 1e-4)
        record(
            f"7b_replay_{vid}_{int(eq0)}",
            "PASS" if ok_rep else "FAIL",
            f"replay=${rep_pnl:+.4f} vs json=${float(ref['net_pnl_usdt']):+.4f} (|d|=${dpnl:.4f}), SR={rep_sr:+.4f}, LogG={rep_lg:+.4f}, indep DSR444={dsr_i444['dsr']:.6f} (|d|={e444:.2e}), DSR451={dsr_i451['dsr']:.6f} (|d|={e451:.2e}), skew={dsr_i444['skew']:+.2f}, kurtP={dsr_i444['kurt_pearson']:.2f}",
        )

    ok_7c = (max_dsr444_indep_err < 1e-6) and (max_dsr451_indep_err < 1e-6) and (max_psr1_indep_err < 1e-6)
    record(
        "7c_indep_skew_kurt_dsr_match",
        "PASS" if ok_7c else "FAIL",
        f"max|d_DSR444|={max_dsr444_indep_err:.2e}, max|d_DSR451|={max_dsr451_indep_err:.2e}, max|d_PSR1|={max_psr1_indep_err:.2e} (exact scipy.stats.norm BLP 2014)",
    )

    # Also spot-check M5LinearSignal direct from weights (not precomputed NPZ) on Selection!
    m5_direct = M5LinearSignal(weights_path=M5_JSON)
    bt_m5_dir = engine.run(
        BacktestConfig(
            strategy=StrategyConfig(name="m5_lin8_direct", signal_family="m5_lin8", sigma_target=0.12, g_max=1.0),
            account=AccountConfig(account_size_usdt=10_000.0, universe="top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        ),
        signal_model=m5_direct,
    )
    ref_m5 = sel_lookup[("M5_lin8_s12", "taker_1x", "top30_pit", 10_000)]
    dpnl_dir = abs(float(bt_m5_dir.metrics["net_pnl_usdt"]) - float(ref_m5["net_pnl_usdt"]))
    record(
        "7d_m5_raw_weights_end_to_end_replay",
        "PASS" if dpnl_dir < 0.05 else "FAIL",
        f"raw weights PnL=${float(bt_m5_dir.metrics['net_pnl_usdt']):+.4f} vs json=${float(ref_m5['net_pnl_usdt']):+.4f} (|d|=${dpnl_dir:.4f})",
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    n_warn = sum(1 for r in RESULTS if r["status"] == "WARN")
    elapsed = time.perf_counter() - t0
    print(f"\n=== SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN ({len(RESULTS)} checks, {elapsed:.1f}s) ===", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
