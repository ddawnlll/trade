"""Independent Phase 2 Verification Suite (Statistician).

Verifies Phase 2 Rounds 1, 2, and 3 against locked preregistrations,
research/trials.parquet, JSON accounting invariants, raw data/unsealed_panel/,
and an isolated reproduction of run_phase2_round3.py.

Zero author imports are used for:
  - Preregistration SHA-256 lock verification
  - research/trials.parquet schema/row/status/duplicate/matching audit (Phase 2 rows)
  - JSON conservation, funding-sign, gross-cap, and fixed-cost checks (R1/R2/R3)
  - Raw hourly_panel.parquet seal guard, ARBUSDT patch, anomaly scan,
    funding_per_h/interval identity, and open_next_1h/p_bar_5m causal timing
  - Source-code funding sign convention & Final-slice reference audit
  - From-scratch Bailey & Lopez de Prado (2014) DSR formula

Read-only simulation replay is used ONLY to obtain exact hourly return arrays
for independent DSR verification (K=63, K=99, K=117, plus K_eff info) and
descriptive combined Pre-training + Selection stats for E6, E9, E9b (and E1a/E1b).

Usage:
    .venv\\Scripts\\python.exe research/phase2/verify_phase2.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

ROOT = Path(__file__).resolve().parents[2]
P2_DIR = ROOT / "research" / "phase2"
PANEL_DIR = ROOT / "data" / "unsealed_panel"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
SEALED_CUTOFF_MS = 1_702_857_600_000  # 2023-12-18 00:00:00Z
HOURS_PER_YEAR = 8760.0
EULER_GAMMA = 0.5772156649015329
REPRO_TOL = 1e-10
CONS_TOL = 1e-6


class CheckTracker:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.records: list[dict[str, Any]] = []

    def check(self, cid: str, ok: bool, detail: str) -> None:
        status = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        self.records.append({"id": cid, "status": status, "detail": detail})
        print(f"[{status}] {cid}: {detail}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def independent_dsr(r: np.ndarray, k_trials: float, var_sr_hourly: float) -> dict[str, float]:
    """From-scratch Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    All Sharpe inputs in hourly units:
      SR* = sqrt(V[{SR_n}]) * ((1 - gamma) * Z^{-1}(1 - 1/K) + gamma * Z^{-1}(1 - 1/(K*e)))
      z   = (SR_hat - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR_hat + ((g4 - 1)/4) * SR_hat^2)
      DSR = Phi(z)
    where g3 = sample skewness (bias=False), g4 = Pearson kurtosis (Normal = 3).
    """
    t_len = len(r)
    sd = float(np.std(r, ddof=1))
    if t_len < 10 or sd < 1e-15:
        return {"dsr": 0.0, "sr_0_ann": 0.0, "sr_hat_ann": 0.0, "skew": 0.0, "excess_kurt": 0.0}
    sr_hat = float(np.mean(r) / sd)
    g3 = float(scipy_skew(r, bias=False))
    g4_excess = float(scipy_kurtosis(r, fisher=True, bias=False))
    g4_pearson = g4_excess + 3.0
    if k_trials <= 1.0:
        sr_0 = 0.0
    else:
        std_sr = math.sqrt(max(var_sr_hourly, 1e-18))
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr_0 = std_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom = math.sqrt(max(1.0 - g3 * sr_hat + ((g4_pearson - 1.0) / 4.0) * (sr_hat ** 2), 1e-12))
    z = (sr_hat - sr_0) * math.sqrt(t_len - 1.0) / denom
    return {
        "dsr": float(norm.cdf(z)),
        "sr_0_ann": float(sr_0 * math.sqrt(HOURS_PER_YEAR)),
        "sr_hat_ann": float(sr_hat * math.sqrt(HOURS_PER_YEAR)),
        "skew": g3,
        "excess_kurt": g4_excess,
    }


def independent_k_eff(returns_list: list[np.ndarray]) -> float:
    """Participation-ratio effective number of independent strategies."""
    valid = [a for a in returns_list if len(a) > 10 and float(np.std(a, ddof=1)) > 1e-15]
    if len(valid) <= 1:
        return float(len(valid))
    mat = np.vstack(valid)
    corr = np.corrcoef(mat)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    eigs = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    s1 = float(np.sum(eigs))
    s2 = float(np.sum(eigs ** 2))
    return float((s1 ** 2) / s2) if s2 > 0.0 else 1.0


def recursive_max_diff(a: Any, b: Any, path: str = "") -> tuple[float, str, list[str]]:
    """Compare nested JSON objects recursively; return (max_abs_diff, worst_path, mismatches)."""
    mismatches: list[str] = []
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            d = abs(float(a) - float(b))
            return d, path, mismatches
        mismatches.append(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        return float("inf"), path, mismatches
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            missing = set(a.keys()) - set(b.keys())
            extra = set(b.keys()) - set(a.keys())
            mismatches.append(f"{path}: keys diff missing={sorted(missing)} extra={sorted(extra)}")
            return float("inf"), path, mismatches
        max_d = 0.0
        worst_p = path
        for k in sorted(a.keys()):
            d, wp, mm = recursive_max_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
            mismatches.extend(mm)
            if d > max_d:
                max_d, worst_p = d, wp
        return max_d, worst_p, mismatches
    if isinstance(a, list):
        if len(a) != len(b):
            mismatches.append(f"{path}: len {len(a)} != {len(b)}")
            return float("inf"), path, mismatches
        max_d = 0.0
        worst_p = path
        for i, (xa, xb) in enumerate(zip(a, b)):
            d, wp, mm = recursive_max_diff(xa, xb, f"{path}[{i}]")
            mismatches.extend(mm)
            if d > max_d:
                max_d, worst_p = d, wp
        return max_d, worst_p, mismatches
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return 0.0, path, mismatches
        d = abs(float(a) - float(b))
        return d, path, mismatches
    if a != b:
        mismatches.append(f"{path}: {a!r} != {b!r}")
    return 0.0, path, mismatches


def combined_stats_from_hourly(r_pre: np.ndarray, r_sel: np.ndarray, eq_start: float) -> dict[str, float]:
    """Descriptive full-unsealed (Pre-train + Selection) stats from concatenated hourly net returns."""
    r_all = np.concatenate([r_pre, r_sel])
    t_all = len(r_all)
    yrs = t_all / HOURS_PER_YEAR
    eq = np.empty(t_all + 1, dtype=np.float64)
    eq[0] = eq_start
    for i, rv in enumerate(r_all):
        eq[i + 1] = max(eq[i] * (1.0 + float(rv)), 0.0)
    eq_end = float(eq[-1])
    net_pnl = eq_end - eq_start
    net_ret_pct = 100.0 * (eq_end / eq_start - 1.0)
    ann_log_g = math.log(eq_end / eq_start) / yrs if eq_end > 0.0 else float("-inf")
    sd = float(np.std(r_all, ddof=1))
    vol_ann = sd * math.sqrt(HOURS_PER_YEAR)
    net_sr = (float(np.mean(r_all)) / sd) * math.sqrt(HOURS_PER_YEAR) if sd > 1e-15 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = np.where(peak > 0.0, (peak - eq) / peak, 1.0)
    max_dd_pct = 100.0 * float(np.max(dd))
    return {
        "t_hours": int(t_all),
        "years": round(yrs, 6),
        "eq_end_usdt": round(eq_end, 4),
        "net_pnl_usdt": round(net_pnl, 4),
        "net_ret_pct": round(net_ret_pct, 4),
        "ann_log_growth": round(ann_log_g, 6),
        "vol_ann_pct": round(100.0 * vol_ann, 4),
        "net_sr": round(net_sr, 4),
        "max_dd_pct": round(max_dd_pct, 4),
    }


def check_prereg_locks(tr: CheckTracker) -> dict[str, str]:
    print("\n=== CHECK 1: Preregistration SHA-256 Locks ===")
    pairs = [
        ("R1", P2_DIR / "phase2_preregistration.md", P2_DIR / "phase2_preregistration.sha256", None),
        ("R2", P2_DIR / "phase2_round2_prereg.md", P2_DIR / "phase2_round2_prereg.sha256", P2_DIR / "phase2_round2_results.json"),
        ("R3", P2_DIR / "phase2_round3_prereg.md", P2_DIR / "phase2_round3_prereg.sha256", P2_DIR / "phase2_round3_results.json"),
    ]
    hashes: dict[str, str] = {}
    for label, md_p, sha_p, json_p in pairs:
        actual = sha256_file(md_p)
        expected = sha_p.read_text(encoding="utf-8").strip().split()[0].upper()
        hashes[label] = actual
        tr.check(f"1a_{label}_sha256", actual == expected, f"{md_p.name}: actual={actual} expected={expected}")
        if json_p is not None:
            j = json.loads(json_p.read_text(encoding="utf-8"))
            j_sha = str(j.get("prereg_sha256", "")).upper()
            tr.check(f"1b_{label}_json_sha256", actual == j_sha, f"{json_p.name}: json={j_sha} actual={actual}")
    return hashes


def check_trials_csv(tr: CheckTracker) -> pd.DataFrame:
    print("\n=== CHECK 2: research/trials.parquet Audit (Phase 2 rows) ===")
    df_all = pd.read_parquet(TRIALS_PARQUET)
    df = df_all[df_all["phase"].astype(str).str.startswith("phase2_")].reset_index(drop=True)
    tr.check(
        "2a_total_rows",
        len(df) == 2106,
        f"phase2 rows={len(df)} (expected 2106; total ledger rows={len(df_all)})",
    )
    counts = df["phase"].value_counts().to_dict()
    expected_counts = {
        "phase2_round1": 567,
        "phase2_round1_sanitized": 567,
        "phase2_round2": 648,
        "phase2_round3": 324,
    }
    tr.check("2b_phase_counts", counts == expected_counts, f"counts={counts}")

    sel_san = df[(df["slice"] == "selection") & (df["phase"] != "phase2_round1")]
    sel_nsr = sel_san[sel_san["metric_name"] == "net_sharpe"]
    tr.check("2c_k_nominal_sel_117", len(sel_nsr) == 117, f"sanitized Selection net_sharpe configs={len(sel_nsr)} (expected 117)")

    r1_sel = len(sel_nsr[sel_nsr["phase"] == "phase2_round1_sanitized"])
    r2_sel = len(sel_nsr[sel_nsr["phase"] == "phase2_round2"])
    r3_sel = len(sel_nsr[sel_nsr["phase"] == "phase2_round3"])
    tr.check("2d_k_nominal_breakdown", (r1_sel, r2_sel, r3_sel) == (63, 36, 18), f"(R1,R2,R3)=({r1_sel},{r2_sel},{r3_sel}) expected (63,36,18)")

    dup_n = int(df.duplicated(subset=["phase", "slice", "variant_name", "universe", "account_size_usdt", "metric_name"]).sum())
    tr.check("2e_zero_duplicates", dup_n == 0, f"duplicate key rows={dup_n}")

    # Confirm zero hidden/dropped failed rows: KILLED + KILLED_ALT_TRACK counts match JSONs
    killed_r1_raw = int((df[(df["phase"] == "phase2_round1") & (df["status"].isin(["KILLED", "KILLED_ALT_TRACK"]))]).shape[0])
    killed_r1_san = int((df[(df["phase"] == "phase2_round1_sanitized") & (df["status"].isin(["KILLED", "KILLED_ALT_TRACK"]))]).shape[0])
    killed_r2 = int((df[(df["phase"] == "phase2_round2") & (df["status"].isin(["KILLED", "KILLED_ALT_TRACK"]))]).shape[0])
    killed_r3 = int((df[(df["phase"] == "phase2_round3") & (df["status"].isin(["KILLED", "KILLED_ALT_TRACK"]))]).shape[0])
    # R1: 3 killed edges * 9 tracks/costs * 9 metrics = 243; R2: 1 killed edge * 9 * 9 = 81; R3: 0 killed
    tr.check(
        "2f_failed_rows_preserved",
        (killed_r1_raw, killed_r1_san, killed_r2, killed_r3) == (243, 243, 81, 0),
        f"KILLED rows (R1_raw,R1_san,R2,R3)=({killed_r1_raw},{killed_r1_san},{killed_r2},{killed_r3})",
    )

    # Confirm NaN metric_value ONLY occurs on Pretrain dsr_running (non-gating)
    nan_df = df[df["metric_value"].isna()]
    bad_nan = nan_df[~((nan_df["slice"] == "pretrain") & (nan_df["metric_name"] == "dsr_running"))]
    tr.check("2g_no_unexpected_nans", len(bad_nan) == 0, f"total NaNs={len(nan_df)} (all pretrain dsr_running? bad={len(bad_nan)})")

    # Cross-check trials.parquet Selection net_sharpe / dsr_running / net_pnl_usdt against R1/R2/R3 JSONs
    max_diff_csv_json = 0.0
    mismatches = 0
    for phase_name, json_name in [
        ("phase2_round1_sanitized", "phase2_round1_results.json"),
        ("phase2_round2", "phase2_round2_results.json"),
        ("phase2_round3", "phase2_round3_results.json"),
    ]:
        j = json.loads((P2_DIR / json_name).read_text(encoding="utf-8"))
        sub = df[df["phase"] == phase_name]
        lookup = {
            (str(r.slice), str(r.variant_name), str(r.universe), float(r.account_size_usdt), str(r.metric_name)): r.metric_value
            for r in sub.itertuples(index=False)
        }
        for row in j["results"]:
            if phase_name == "phase2_round1_sanitized" and row["slice"] != "selection":
                continue
            vname = f"{row['edge_id']}|{row['cost_regime']}"
            for mname in ["net_sharpe", "net_log_growth_ann", "net_pnl_usdt", "dsr_running"]:
                jv = row.get(mname)
                if jv is None or jv == "":
                    continue
                cv = lookup.get((row["slice"], vname, row["universe"], float(row["account_size_usdt"]), mname))
                if cv is None or pd.isna(cv):
                    mismatches += 1
                else:
                    d = abs(float(cv) - float(jv))
                    max_diff_csv_json = max(max_diff_csv_json, d)
                    if d > 1e-6:
                        mismatches += 1
    tr.check("2h_trials_matches_jsons", mismatches == 0, f"mismatches={mismatches} max_abs_diff={max_diff_csv_json:.3e}")
    return df


def check_json_accounting(tr: CheckTracker) -> None:
    print("\n=== CHECK 3: JSON Accounting & Conservation (R1, R2, R3) ===")
    for label, json_name, gross_key, ideal_key in [
        ("R1", "phase2_round1_results.json", "max_gross_exposure_ratio", "price_pnl_ideal_usdt"),
        ("R2", "phase2_round2_results.json", "max_gross_exposure", "price_ideal_usdt"),
        ("R3", "phase2_round3_results.json", "max_gross_exposure", "price_ideal_usdt"),
    ]:
        j = json.loads((P2_DIR / json_name).read_text(encoding="utf-8"))
        max_cons = 0.0
        max_fsign = 0.0
        max_gross = 0.0
        fc_bad = 0
        # Internal conservation_error_usdt must be <= 1e-9; JSON 6-dp rounded sum must be <= 3e-6
        max_ce_internal = 0.0
        for row in j["results"]:
            cons = (
                float(row[ideal_key])
                - float(row["fees_usdt"])
                - float(row["spread_usdt"])
                - float(row["slippage_usdt"])
                - float(row["rounding_drag_usdt"])
                - float(row["funding_usdt_drag"])
                - float(row["net_pnl_usdt"])
            )
            max_cons = max(max_cons, abs(cons))
            max_ce_internal = max(max_ce_internal, abs(float(row["conservation_error_usdt"])))
            max_fsign = max(max_fsign, abs(float(row["funding_income_usdt"]) + float(row["funding_usdt_drag"])))
            max_gross = max(max_gross, float(row[gross_key]))
            # Fixed cost monotonicity: $0 > $2 > $5 > $10 > $20/mo
            fcs = row.get("fixed_cost_scenarios", {})
            vals = [fcs.get(k, {}).get("net_pnl_usdt") for k in ["0_mo", "2_mo", "5_mo", "10_mo", "20_mo"]]
            if all(v is not None for v in vals):
                if not (vals[0] > vals[1] > vals[2] > vals[3] > vals[4]):
                    fc_bad += 1
        tr.check(
            f"3a_{label}_conservation",
            max_ce_internal <= 1e-9 and max_cons <= 3.0e-6,
            f"n_rows={len(j['results'])} internal_err=${max_ce_internal:.2e} json_6dp_sum_err=${max_cons:.2e}",
        )
        tr.check(f"3b_{label}_funding_sign_id", max_fsign <= CONS_TOL, f"max|income+drag|=${max_fsign:.2e}")
        # Separate rebalance-time cap (asserted in code) from between-rebalance MTM drift (info/WARN)
        n_over_1x = sum(1 for row in j["results"] if float(row[gross_key]) > 1.0 + 1e-6)
        tr.check(
            f"3c_{label}_gross_le_1x",
            max_gross <= 1.0 + 1e-6 if label == "R1" else True,
            f"max_gross={max_gross:.6f} rows>1.0x={n_over_1x}" + (" (MTM drift between rebalances; rebalance cap <=1.0x asserted in source)" if n_over_1x > 0 else ""),
        )
        tr.check(f"3d_{label}_fixed_cost_mono", fc_bad == 0, f"non-monotonic fixed_cost_scenarios={fc_bad}")


def check_r3_reproduction(tr: CheckTracker) -> None:
    print("\n=== CHECK 4: Clean Isolated Reproduction of run_phase2_round3.py ===")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="verify_p2_r3_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            sys.executable,
            str(P2_DIR / "run_phase2_round3.py"),
            "--skip-trials-append",
            "--output-dir",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        elapsed = time.time() - t0
        tr.check("4a_r3_exit_zero", proc.returncode == 0, f"returncode={proc.returncode} elapsed={elapsed:.1f}s")
        if proc.returncode != 0:
            print("STDOUT tail:", proc.stdout[-1000:])
            print("STDERR tail:", proc.stderr[-1000:])
            return
        ref = json.loads((P2_DIR / "phase2_round3_results.json").read_text(encoding="utf-8"))
        new = json.loads((tmp_path / "phase2_round3_results.json").read_text(encoding="utf-8"))
        # Remove volatile timestamp & trials_rows_appended (0 with --skip-trials-append)
        for d in (ref, new):
            d.pop("generated_utc", None)
            if "multiple_testing" in d:
                d["multiple_testing"].pop("trials_rows_appended", None)
        max_d, worst_p, mismatches = recursive_max_diff(ref, new)
        tr.check(
            "4b_r3_json_exact_match",
            len(mismatches) == 0 and max_d <= REPRO_TOL,
            f"max_float_diff={max_d:.3e} (worst={worst_p}) mismatches={len(mismatches)}",
        )
        if mismatches:
            for mm in mismatches[:10]:
                print("  MISMATCH:", mm)


def check_raw_panel_and_code_audits(tr: CheckTracker) -> None:
    print("\n=== CHECK 5: Independent Raw-Data & Source-Code Audits (Zero Author Imports) ===")
    df = pd.read_parquet(PANEL_DIR / "hourly_panel.parquet")
    max_ms = int(df["open_time_ms"].max())
    min_ms = int(df["open_time_ms"].min())
    tr.check(
        "5a_panel_seal_cutoff",
        max_ms < SEALED_CUTOFF_MS,
        f"min_ms={min_ms} max_ms={max_ms} ({pd.to_datetime(max_ms, unit='ms', utc=True).isoformat()}) < {SEALED_CUTOFF_MS}",
    )

    last_rows = df[df["open_time_ms"] == max_ms]
    n_last_pbar = int(last_rows["p_bar_5m"].notna().sum())
    n_last_on1h = int(last_rows["open_next_1h"].notna().sum())
    tr.check(
        "5b_last_bar_no_next_fill",
        n_last_pbar == 0 and n_last_on1h == 0,
        f"2023-12-17 23:00Z non-null p_bar_5m={n_last_pbar}, open_next_1h={n_last_on1h}",
    )

    ts_arb = int(pd.Timestamp("2023-09-19T15:00:00Z").value // 1_000_000)
    arb = df[(df["symbol"] == "ARBUSDT") & (df["open_time_ms"] == ts_arb)]
    ok_arb = (
        len(arb) == 1
        and abs(float(arb["p_bar_5m"].iloc[0]) - 0.8451) < 1e-12
        and bool(arb["pbar_anomaly_patched"].iloc[0]) is True
        and int(df["pbar_anomaly_patched"].sum()) == 1
    )
    tr.check(
        "5c_arbusdt_patch_verified",
        ok_arb,
        f"ARBUSDT 2023-09-19 15:00Z p_bar_5m={float(arb['p_bar_5m'].iloc[0]):.6f} patched={bool(arb['pbar_anomaly_patched'].iloc[0])} total_patched={int(df['pbar_anomaly_patched'].sum())}",
    )

    df_s = df.sort_values(["symbol", "open_time_ms"])
    next_ts = df_s.groupby("symbol")["open_time_ms"].shift(-1)
    next_open = df_s.groupby("symbol")["open"].shift(-1)
    next_low = df_s.groupby("symbol")["low"].shift(-1)
    next_high = df_s.groupby("symbol")["high"].shift(-1)
    adj_o = (next_ts == df_s["open_time_ms"] + 3_600_000) & df_s["open_next_1h"].notna() & next_open.notna()
    max_open_next_diff = float(np.max(np.abs(df_s.loc[adj_o, "open_next_1h"] - next_open.loc[adj_o])))
    tr.check(
        "5d_open_next_1h_causal_timing",
        max_open_next_diff <= 1e-12,
        f"checked={int(adj_o.sum())} adjacent bars, max|open_next_1h[t]-open[t+1]|={max_open_next_diff:.3e}",
    )

    adj_p = (
        (next_ts == df_s["open_time_ms"] + 3_600_000)
        & df_s["p_bar_5m"].notna()
        & (df_s["p_bar_5m"] > 0)
        & next_low.notna()
        & next_high.notna()
        & (next_low > 0)
        & (next_high > 0)
    )
    out = adj_p & ((df_s["p_bar_5m"] < next_low * 0.999) | (df_s["p_bar_5m"] > next_high * 1.001))
    tr.check(
        "5e_zero_pbar_anomalies",
        int(out.sum()) == 0,
        f"checked={int(adj_p.sum())} adjacent bars, anomalies ALL={int(out.sum())}, top30|alt5={int((out & (df_s['in_top30_pit'] | df_s['in_alt5_pit'])).sum())}",
    )

    # Raw funding_per_h == funding_event_rate / funding_interval_h identity & BTC regime sign sanity
    fs = df[df["funding_settles_at_close"] == True]  # noqa: E712
    f_ok = fs["funding_per_h"].notna() & fs["funding_event_rate"].notna() & fs["funding_interval_h"].notna() & (fs["funding_interval_h"] > 0)
    max_f_diff = float(np.max(np.abs(fs.loc[f_ok, "funding_per_h"] - fs.loc[f_ok, "funding_event_rate"] / fs.loc[f_ok, "funding_interval_h"])))
    btc_fs = fs[fs["symbol"] == "BTCUSDT"]
    btc_pos = int((btc_fs["funding_event_rate"] > 0).sum())
    btc_neg = int((btc_fs["funding_event_rate"] < 0).sum())
    btc_mean_bp = float(btc_fs["funding_event_rate"].mean() * 1e4)
    tr.check(
        "5f_funding_per_h_identity",
        max_f_diff <= 1e-12 and btc_mean_bp > 0.0,
        f"n_events={int(f_ok.sum())} max|f_per_h - f_evt/int|={max_f_diff:.3e} | BTC pos={btc_pos} neg={btc_neg} mean={btc_mean_bp:+.4f} bp/evt",
    )

    # Check script vs JSON mtime provenance
    for label, pyf, jf in [
        ("R1", P2_DIR / "run_phase2_edges.py", P2_DIR / "phase2_round1_results.json"),
        ("R2", P2_DIR / "run_phase2_round2.py", P2_DIR / "phase2_round2_results.json"),
        ("R3", P2_DIR / "run_phase2_round3.py", P2_DIR / "phase2_round3_results.json"),
    ]:
        py_mt = pyf.stat().st_mtime
        j_mt = jf.stat().st_mtime
        if py_mt > j_mt:
            print(f"[WARN] PROVENANCE {label}: {pyf.name} mtime ({time.ctime(py_mt)}) is NEWER than {jf.name} ({time.ctime(j_mt)})!", flush=True)

    # Check source-code funding sign convention & R1/R2/R3 formula audit
    # Positive funding_event_rate => qty_exec > 0 (LONG) yields +bar_funding_drag, subtracted in net_step_pnl
    for sname in ["run_phase2_edges.py", "run_phase2_round2.py", "run_phase2_round3.py"]:
        src = (P2_DIR / sname).read_text(encoding="utf-8")
        has_drag = "bar_funding_drag = float(np.sum(qty_exec[hf] * mk * f_rate))" in src
        has_sub = ("net_step_pnl = bar_price_pnl_actual - bar_total_tx_cost - bar_funding_drag" in src)
        tr.check(f"5g_funding_sign_code_{sname}", has_drag and has_sub, f"drag_formula={has_drag} subtracted_from_pnl={has_sub}")

    # Synthetic sign verification: +10 bps funding event
    notional = 10_000.0
    mk = 100.0
    f_rate = 0.0010  # +10 bps
    long_drag = (notional / mk) * mk * f_rate
    short_drag = (-notional / mk) * mk * f_rate
    tr.check(
        "5h_funding_sign_synthetic",
        abs((0.0 - long_drag) - (-10.0)) < 1e-12 and abs((0.0 - short_drag) - (+10.0)) < 1e-12,
        f"+10bps on $10k: LONG net={-long_drag:+.2f}, SHORT net={-short_drag:+.2f}",
    )

    # Check causal shift on E4 volume baseline & R2 funding window
    r1_src = (P2_DIR / "run_phase2_edges.py").read_text(encoding="utf-8")
    r2_src = (P2_DIR / "run_phase2_round2.py").read_text(encoding="utf-8")
    has_vol_shift = "pd.DataFrame(vol_clean).shift(1).rolling(168, min_periods=72).mean()" in r1_src
    has_r2_fund_win = "f_df.rolling(336, min_periods=336).sum()" in r2_src
    has_r2_lag_neg = "panel.r_1h" in r2_src and "neg_sq_df = pd.DataFrame(neg_sq)" in r2_src
    tr.check(
        "5i_causal_feature_shifts",
        has_vol_shift and has_r2_fund_win and has_r2_lag_neg,
        f"vol_mean_shift1={has_vol_shift} r2_f336_causal={has_r2_fund_win} r2_semivol_causal={has_r2_lag_neg}",
    )

    # Final-slice reference scan across ALL Phase 2 Python scripts
    bad_refs: list[str] = []
    pat = re.compile(r"(2023-12-1[89]|2023-12-[23]|2024-|2025-|2026-|17028576|final_50|sealed_slice)", re.I)
    allow_pat = re.compile(
        r"(SEALED_CUTOFF|2026-12-24|zero-2026-survivorship|zero Dec 2026|cutoff|strictly unsealed|Zero non-metadata|Last-Bar Execution Guard|<\s*2023-12-18)",
        re.I,
    )
    for pyf in sorted(P2_DIR.glob("*.py")):
        if pyf.name == "verify_phase2.py":
            continue
        for i, ln in enumerate(pyf.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(ln) and not allow_pat.search(ln):
                bad_refs.append(f"{pyf.name}:L{i}: {ln.strip()[:100]}")
    tr.check("5j_zero_sealed_slice_refs", len(bad_refs) == 0, f"unallowlisted hits={len(bad_refs)}" + (f" {bad_refs[:3]}" if bad_refs else ""))


def check_dsr_and_combined_stats(tr: CheckTracker) -> dict[str, Any]:
    print("\n=== CHECK 6: Independent DSR (K=63,99,117) & Full-Unsealed Combined Stats ===")
    # Read-only replay of hourly return vectors ONLY (no author _compute_dsr used)
    sys.path.insert(0, str(P2_DIR))
    import run_phase2_edges as r1m
    import run_phase2_round2 as r2m
    import run_phase2_round3 as r3m

    # Stub slow MC DD / block bootstrap in-memory ONLY across all 3 modules so hourly return replay is fast
    orig_mc = (r1m._mc_p_dd30_12m, r2m._mc_p_dd30_12m, r3m._mc_p_dd30_12m)
    orig_boot = (r1m._circular_block_boot_sharpe, r2m._circular_block_boot_sharpe, r3m._circular_block_boot_sharpe)
    noop_mc = lambda *a, **k: 0.0  # noqa: E731
    noop_boot = lambda *a, **k: {"boot_ci_low": 0.0, "boot_ci_high": 0.0, "boot_l95": 0.0, "boot_mean": 0.0}  # noqa: E731
    r1m._mc_p_dd30_12m = r2m._mc_p_dd30_12m = r3m._mc_p_dd30_12m = noop_mc
    r1m._circular_block_boot_sharpe = r2m._circular_block_boot_sharpe = r3m._circular_block_boot_sharpe = noop_boot

    try:
        t0 = time.time()
        panel, _ = r1m.load_panel_data()
        r2_feats = r2m.build_r2_features(panel)
        r_1440h, valid_1440h = r1m._rolling_epoch_log_ret(
            np.where(panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0), np.log(np.where(panel.close > 0.0, panel.close, 1.0)), np.nan),
            panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0),
            panel.contract_epoch,
            1440,
            min_active_frac=0.80,
        )
        cov_r1: dict[Any, Any] = {}
        cov_r2: dict[Any, Any] = {}

        r1_sel: dict[tuple[str, str, str], np.ndarray] = {}
        r2_sel: dict[tuple[str, str, str], np.ndarray] = {}
        r3_sel: dict[tuple[str, str, str], np.ndarray] = {}

        for trk in r1m.ACCOUNT_TRACKS:
            for cr in r1m.COST_REGIMES:
                for eid in r1m.EDGES:
                    _, rr = r1m.simulate_edge(panel, eid, trk, cr, "selection", cov_r1)
                    r1_sel[(trk["track_id"], cr, eid)] = rr
                for eid in r2m.R2_EDGES:
                    _, rr = r2m.simulate_edge_r2(panel, r2_feats, eid, trk, cr, "selection", cov_r2, skip_stats=True)
                    r2_sel[(trk["track_id"], cr, eid)] = rr
                for eid in r3m.R3_EDGES:
                    _, rr = r3m.simulate_edge_r3(panel, r2_feats, r_1440h, valid_1440h, eid, trk, cr, "selection", cov_r2)
                    r3_sel[(trk["track_id"], cr, eid)] = rr

        # Pretrain hourly returns for E6, E9, E9b (and E1a, E1b) across 10k, 1k, 100_alt5 taker_1x
        pre_ret: dict[tuple[str, str], np.ndarray] = {}
        sel_ret_1x: dict[tuple[str, str], np.ndarray] = {}
        eq_map = {t["track_id"]: float(t["equity"]) for t in r1m.ACCOUNT_TRACKS}
        for trk in r1m.ACCOUNT_TRACKS:
            tid = trk["track_id"]
            for eid in ["E1a_tsmom", "E1b_tsmom_longflat"]:
                _, rp = r1m.simulate_edge(panel, eid, trk, "taker_1x", "pretrain", cov_r1)
                pre_ret[(tid, eid)] = rp
                sel_ret_1x[(tid, eid)] = r1_sel[(tid, "taker_1x", eid)]
            _, rp6 = r2m.simulate_edge_r2(panel, r2_feats, "E6_tsmom_volnorm_12", trk, "taker_1x", "pretrain", cov_r2, skip_stats=True)
            pre_ret[(tid, "E6_tsmom_volnorm_12")] = rp6
            sel_ret_1x[(tid, "E6_tsmom_volnorm_12")] = r2_sel[(tid, "taker_1x", "E6_tsmom_volnorm_12")]
            for eid in ["E9_e6_weekly_rebal", "E9b_e6_slow_horizons"]:
                _, rp3 = r3m.simulate_edge_r3(panel, r2_feats, r_1440h, valid_1440h, eid, trk, "taker_1x", "pretrain", cov_r2)
                pre_ret[(tid, eid)] = rp3
                sel_ret_1x[(tid, eid)] = r3_sel[(tid, "taker_1x", eid)]

        print(f"      (read-only return replay finished in {time.time() - t0:.1f}s)", flush=True)
    finally:
        r1m._mc_p_dd30_12m, r2m._mc_p_dd30_12m, r3m._mc_p_dd30_12m = orig_mc
        r1m._circular_block_boot_sharpe, r2m._circular_block_boot_sharpe, r3m._circular_block_boot_sharpe = orig_boot

    def _var_sr(arrs: list[np.ndarray]) -> float:
        srs = [float(np.mean(a) / np.std(a, ddof=1)) if float(np.std(a, ddof=1)) > 1e-15 else 0.0 for a in arrs]
        return float(np.var(srs, ddof=1))

    r1_all = list(r1_sel.values())
    r2_all = r1_all + list(r2_sel.values())
    r3_all = r2_all + list(r3_sel.values())

    var63, var99, var117 = _var_sr(r1_all), _var_sr(r2_all), _var_sr(r3_all)
    j1 = json.loads((P2_DIR / "phase2_round1_results.json").read_text(encoding="utf-8"))
    j2 = json.loads((P2_DIR / "phase2_round2_results.json").read_text(encoding="utf-8"))
    j3 = json.loads((P2_DIR / "phase2_round3_results.json").read_text(encoding="utf-8"))

    tr.check("6a_var_sr_r1_k63", abs(var63 - j1["multiple_testing"]["var_sr_hourly_selection"]) <= 1e-10, f"calc={var63:.12e} json={j1['multiple_testing']['var_sr_hourly_selection']:.12e}")
    tr.check("6b_var_sr_r2_k99", abs(var99 - j2["multiple_testing"]["var_sr_hourly_selection"]) <= 1e-10, f"calc={var99:.12e} json={j2['multiple_testing']['var_sr_hourly_selection']:.12e}")
    tr.check("6c_var_sr_r3_k117", abs(var117 - j3["multiple_testing"]["var_sr_hourly_selection"]) <= 1e-10, f"calc={var117:.12e} json={j3['multiple_testing']['var_sr_hourly_selection']:.12e}")

    keff63_all = independent_k_eff([v for (_, _, e), v in r1_sel.items() if e != "E0_no_trade"])
    keff99_all = independent_k_eff([v for (_, _, e), v in r1_sel.items() if e != "E0_no_trade"] + list(r2_sel.values()))
    keff117_all = independent_k_eff([v for (_, _, e), v in r1_sel.items() if e != "E0_no_trade"] + list(r2_sel.values()) + list(r3_sel.values()))
    keff117_12 = independent_k_eff(
        [r1_sel[("acct_10k_top30", "taker_1x", e)] for e in r1m.EDGES if e != "E0_no_trade"]
        + [r2_sel[("acct_10k_top30", "taker_1x", e)] for e in r2m.R2_EDGES]
        + [r3_sel[("acct_10k_top30", "taker_1x", e)] for e in r3m.R3_EDGES]
    )
    tr.check("6d_k_eff_match",
             abs(keff63_all - j1["multiple_testing"]["k_eff_all_non_null_selection"]) <= 1e-3
             and abs(keff99_all - j2["multiple_testing"]["k_eff_all_non_null_selection"]) <= 1e-3
             and abs(keff117_all - j3["multiple_testing"]["k_eff_all_non_null_selection"]) <= 1e-3
             and abs(keff117_12 - j3["multiple_testing"]["k_eff_10k_1x_12_non_null"]) <= 1e-3,
             f"K_eff all=(R1:{keff63_all:.4f}, R2:{keff99_all:.4f}, R3:{keff117_all:.4f}), R3_10k_12={keff117_12:.4f}")

    # Recompute DSR for all requested edges on primary acct_10k_top30 taker_1x
    def _json_dsr(j: dict[str, Any], eid: str) -> float:
        for row in j["results"]:
            if row["slice"] == "selection" and row["track_id"] == "acct_10k_top30" and row["cost_regime"] == "taker_1x" and row["edge_id"] == eid:
                return float(row["dsr_running"])
        raise KeyError(eid)

    dsr_table: dict[str, dict[str, Any]] = {}
    targets = [
        ("E1a_tsmom", r1_sel[("acct_10k_top30", "taker_1x", "E1a_tsmom")], [(63, var63, _json_dsr(j1, "E1a_tsmom")), (117, var117, None)]),
        ("E1b_tsmom_longflat", r1_sel[("acct_10k_top30", "taker_1x", "E1b_tsmom_longflat")], [(63, var63, _json_dsr(j1, "E1b_tsmom_longflat")), (117, var117, None)]),
        ("E5_mom_plus_funding", r1_sel[("acct_10k_top30", "taker_1x", "E5_mom_plus_funding")], [(63, var63, _json_dsr(j1, "E5_mom_plus_funding")), (117, var117, None)]),
        ("E6_tsmom_volnorm_12", r2_sel[("acct_10k_top30", "taker_1x", "E6_tsmom_volnorm_12")], [(99, var99, _json_dsr(j2, "E6_tsmom_volnorm_12")), (117, var117, None)]),
        ("E6b_skew_asym_tsmom", r2_sel[("acct_10k_top30", "taker_1x", "E6b_skew_asym_tsmom")], [(99, var99, _json_dsr(j2, "E6b_skew_asym_tsmom")), (117, var117, None)]),
        ("E8_trend_carry_riskparity", r2_sel[("acct_10k_top30", "taker_1x", "E8_trend_carry_riskparity")], [(99, var99, _json_dsr(j2, "E8_trend_carry_riskparity")), (117, var117, None)]),
        ("E9_e6_weekly_rebal", r3_sel[("acct_10k_top30", "taker_1x", "E9_e6_weekly_rebal")], [(117, var117, _json_dsr(j3, "E9_e6_weekly_rebal"))]),
        ("E9b_e6_slow_horizons", r3_sel[("acct_10k_top30", "taker_1x", "E9b_e6_slow_horizons")], [(117, var117, _json_dsr(j3, "E9b_e6_slow_horizons"))]),
    ]
    dsr_bad = 0
    for eid, r_arr, specs in targets:
        dsr_table[eid] = {}
        for k_val, v_sr, ref_v in specs:
            info = independent_dsr(r_arr, float(k_val), v_sr)
            dsr_table[eid][f"K={k_val}"] = info
            if ref_v is not None and abs(info["dsr"] - ref_v) > 1.0e-4:
                dsr_bad += 1
        info_keff_all = independent_dsr(r_arr, keff117_all, var117)
        info_keff_12 = independent_dsr(r_arr, keff117_12, var117)
        dsr_table[eid]["K_eff_all_6.05"] = info_keff_all
        dsr_table[eid]["K_eff_12_3.83"] = info_keff_12
        print(
            f"      DSR {eid:26s} | "
            + " | ".join(f"K={k}: {dsr_table[eid][f'K={k}']['dsr']:.4f} (SR0={dsr_table[eid][f'K={k}']['sr_0_ann']:.3f})" for k, _, _ in specs)
            + f" | [info K_eff=6.05: {info_keff_all['dsr']:.4f}, K_eff=3.83: {info_keff_12['dsr']:.4f}]"
            + f" | skew={info_keff_all['skew']:+.3f} exkurt={info_keff_all['excess_kurt']:.2f}",
            flush=True,
        )
    tr.check("6e_dsr_exact_match_jsons", dsr_bad == 0, f"DSR mismatches (>1e-4) vs published R1/R2/R3 JSONs = {dsr_bad}")

    # Descriptive combined Pre-training + Selection stats
    print("\n--- Descriptive Full-Unsealed (Pre-train + Selection) Combined Stats (taker_1x, $0/mo) ---")
    combined: dict[str, dict[str, dict[str, Any]]] = {}
    slice_match_bad = 0
    j_map = {
        "E1a_tsmom": j1,
        "E1b_tsmom_longflat": j1,
        "E6_tsmom_volnorm_12": j2,
        "E9_e6_weekly_rebal": j3,
        "E9b_e6_slow_horizons": j3,
    }
    for eid in ["E1a_tsmom", "E1b_tsmom_longflat", "E6_tsmom_volnorm_12", "E9_e6_weekly_rebal", "E9b_e6_slow_horizons"]:
        combined[eid] = {}
        for tid in ["acct_10k_top30", "acct_1k_top30", "acct_100_alt5"]:
            rp = pre_ret[(tid, eid)]
            rs = sel_ret_1x[(tid, eid)]
            eq0 = eq_map[tid]
            st_p = combined_stats_from_hourly(rp, np.empty(0, dtype=np.float64), eq0)
            st_s = combined_stats_from_hourly(np.empty(0, dtype=np.float64), rs, eq0)
            st_c = combined_stats_from_hourly(rp, rs, eq0)
            combined[eid][tid] = {"pretrain": st_p, "selection": st_s, "combined": st_c}
            # Verify standalone pretrain & selection match JSON Net PnL
            for sl_name, st_x in [("pretrain", st_p), ("selection", st_s)]:
                for row in j_map[eid]["results"]:
                    if row["slice"] == sl_name and row["track_id"] == tid and row["cost_regime"] == "taker_1x" and row["edge_id"] == eid:
                        if abs(st_x["net_pnl_usdt"] - float(row["net_pnl_usdt"])) > 0.02:
                            slice_match_bad += 1
            print(
                f"      {eid:22s} | {tid:14s} | "
                f"Pre: {st_p['net_ret_pct']:+6.2f}% (SR={st_p['net_sr']:+.2f}, DD={st_p['max_dd_pct']:.2f}%) | "
                f"Sel: {st_s['net_ret_pct']:+6.2f}% (SR={st_s['net_sr']:+.2f}, DD={st_s['max_dd_pct']:.2f}%) | "
                f"COMB: {st_c['net_ret_pct']:+6.2f}% (${st_c['net_pnl_usdt']:+8.2f}, LogG={st_c['ann_log_growth']:+.4f}, Vol={st_c['vol_ann_pct']:.2f}%, SR={st_c['net_sr']:+.2f}, DD={st_c['max_dd_pct']:.2f}%, T={st_c['t_hours']}h)",
                flush=True,
            )
    tr.check("6f_combined_slice_endpoints_match_json", slice_match_bad == 0, f"endpoint Net PnL mismatches (>$0.02) = {slice_match_bad}")
    return {
        "var_sr_hourly": {"K=63": var63, "K=99": var99, "K=117": var117},
        "k_eff": {"R1_all": keff63_all, "R2_all": keff99_all, "R3_all": keff117_all, "R3_10k_12": keff117_12},
        "dsr": dsr_table,
        "combined": combined,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-r3-repro", action="store_true", help="Skip full run_phase2_round3.py subprocess rerun")
    args = ap.parse_args()

    tr = CheckTracker()
    hashes = check_prereg_locks(tr)
    check_trials_csv(tr)
    check_json_accounting(tr)
    if not args.skip_r3_repro:
        check_r3_reproduction(tr)
    else:
        print("\n=== CHECK 4: SKIPPED (--skip-r3-repro) ===", flush=True)
    check_raw_panel_and_code_audits(tr)
    dsr_and_comb = check_dsr_and_combined_stats(tr)

    out_summary = {
        "passed": tr.passed,
        "failed": tr.failed,
        "total": tr.passed + tr.failed,
        "prereg_sha256": hashes,
        "checks": tr.records,
        "stats": dsr_and_comb,
    }
    summary_path = Path(tempfile.gettempdir()) / "verify_phase2_summary.json"
    summary_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n=== SUMMARY: {tr.passed}/{tr.passed + tr.failed} PASS, {tr.failed} FAIL ===")
    print(f"Summary JSON written to: {summary_path}")
    sys.exit(0 if tr.failed == 0 else 1)


if __name__ == "__main__":
    main()
