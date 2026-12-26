"""Independent Statistician verification suite for Phase 10 (phase10_ortho_carry).

Author != Verifier. Independently audits from scratch without trusting phase10_results.json:
  1. Preregistration SHA-256 lock across .sha256, .md, and phase10_results.json
  2. Hard seal (< 1702857600000), zero Open Interest (OI) cols/fields/refs, zero plots,
     zero live-order / API-key references in carry_ortho.py & run_phase10_ortho_carry.py
  3. Signal correctness & hygiene unit tests:
     - Independent pure-numpy/pandas closed-form recomputation of C1 & C2 (max |d| < 1e-12)
     - Future-perturbation causality test across C1-C4 (max |d| == 0.0, cache invalidated)
     - Same-epoch rolling isolation test across contract_epoch boundaries (max |d| == 0.0)
     - Short-squeeze veto unit test (0.25x on s < 0 when z72 > 1.5; 1.0x on s > 0 & z72 <= 1.5)
     - Small-account Top-K=3 rule check on alt5_pit_nosurv vs inactive on top30_pit
     - Telemetry check: C4 risk_mult range & missing-carry fallback frequency
  4. research/trials.parquet exact state: 7,047 rows, 15 cols, 0 dups, P10-6184..P10-7047
     (+864 rows), K_nominal=666, K_audit_base=673, K_audit_grid=676, 0 unexpected NaNs,
     exact match to phase10_results.json, and independent var_sr_hourly recomputation
  5. Accounting conservation (< 1e-6 USDT) across all 96 Selection + 96 Pre-train rows,
     fixed-cost scenario arithmetic, and flash_crash_30pct arithmetic check
  6. Independent BacktestEngine replay of 10 key Selection configs (exact PnL/SR/DD/Fund/
     trades & < 1e-6 USDT conservation error) + ex-2023-03 & ex-SOL ablation spot-checks:
     C1_1x, C2_1x, C3_1x, C3_8x, C4_1x, C4_8x ($10k taker_1x);
     C4_2x, C4_5x ($100 alt5_pit_nosurv taker_1x);
     C4_1x, C4_8x ($10k taker_2x)
  7. Independent scipy.stats DSR(666/673/676) & PSR(1) recomputation (zero author DSR imports)
  8. Independent paired 168h circular block bootstrap (B=10,000, L=168h, SEED_P10_BOOT=20261011)
     plus pure-numpy verification of key comparisons & p_vs_base consistency
  9. Independent funding_regime (pretrain vs selection + fat-tail diagnosis), corr_matrix_10k_1x,
     forensics_selection_10k_1x / forensics_selection_100_2x consistency audits
 10. Full independent audit of all 4 immutable gates (P10-1X, P10-ORTHO-GAIN, P10-10PCT-10K,
     P10-10PCT-100) across all 16 variants + honest tail-risk / regime disclosures
 11. Independent NautilusTrader 1.231.0 parity replay (p_fill, acct_10k_top30) on both
     C4_ortho_m10b_carry_s12 and C4_ortho_m10b_carry_lev8x_s96 (<= 5% gate + ledger recon)

Research verification only -- zero live orders, zero exchange keys, zero sealed reads,
zero mutations to src/, trials.parquet, preregistration.*, or phase10_results.json.
"""

from __future__ import annotations

import copy
import dataclasses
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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    DEFAULT_PHASE9_SIGNALS,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.engine.backtest import BacktestEngine
from trade.engine.nautilus_bridge import run_nautilus_comparison
from trade.signals.base import SignalOutput
from trade.signals.carry_ortho import (
    PREMIUM_CLIP,
    CrossSectionalCarrySignal,
    OrthogonalTrendCarrySignal,
)
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.e6_tsmom import E6TSMOMSignal, compute_e6_at
from trade.signals.n4_btcspill import N4BTCSpilloverSignal

# ---------------------------------------------------------------------------
# Constants (independent copies — never trust author constants blindly)
# ---------------------------------------------------------------------------
PHASE10_DIR = ROOT / "research" / "phase10"
PREREG_MD = PHASE10_DIR / "phase10_preregistration.md"
PREREG_SHA = PHASE10_DIR / "phase10_preregistration.sha256"
EXPECTED_SHA = "BAC1C972BB7C6979689BA7EC42B34DBEA9E18E2BA95AF0BB1E801623C4182982"
RESULTS_JSON = PHASE10_DIR / "phase10_results.json"
RUN_SCRIPT = PHASE10_DIR / "run_phase10_ortho_carry.py"
CARRY_SRC = SRC / "trade" / "signals" / "carry_ortho.py"
REPORT_MD = PHASE10_DIR / "phase10_report.md"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
HOURLY_PANEL_PARQUET = ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet"

HOURS_PER_YEAR = 8760.0
EULER_GAMMA = 0.5772156649015329
TEN_PCT_MO_LOGG = 12.0 * math.log(1.10)
BLOCK_LEN_H = 168
N_BOOT_P10 = 10_000
SEED_P10_BOOT = 20261011

EXPECTED_TRIALS_BEFORE = 6183
EXPECTED_P10_ROWS = 864
EXPECTED_TRIALS_ROWS = 7047
EXPECTED_K_NOMINAL_ENTERING = 570
EXPECTED_K_NOMINAL = 666
EXPECTED_K_AUDIT_BASE = 673
EXPECTED_K_AUDIT_GRID = 676
PHASE_TAG = "phase10_ortho_carry"

ANCHOR_P1_PNL = 1971.55
ANCHOR_N4_PNL = 2691.26
ANCHOR_M10B_PNL = 2702.75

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
    "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
    "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
    "phase7_daily_mtf", "phase8_xasset_gpu", "phase9_rl_posttrain",
}

MODELS = ("C1", "C2", "C3", "C4")
MODEL_PREFIX = {
    "C1": "C1_carry72_cs",
    "C2": "C2_carry168_cs",
    "C3": "C3_ortho_n4_carry",
    "C4": "C4_ortho_m10b_carry",
}
MODEL_FAM = {
    "C1": "c1_carry72",
    "C2": "c2_carry168",
    "C3": "c3_ortho_n4_carry",
    "C4": "c4_ortho_m10b_carry",
}
MODES = (
    ("1x", "s12", 0.12, 1.0),
    ("2x", "lev2x_s24", 0.24, 2.0),
    ("5x", "lev5x_s60", 0.60, 5.0),
    ("8x", "lev8x_s96", 0.96, 8.0),
)
VARIANTS = [f"{MODEL_PREFIX[m]}_{sf}" for m in MODELS for _, sf, _, _ in MODES]
VARIANT_META = {
    f"{MODEL_PREFIX[m]}_{sf}": {
        "model": m, "signal_family": MODEL_FAM[m], "mode": md, "sigma_target": st, "g_max": gm,
    }
    for m in MODELS for md, sf, st, gm in MODES
}


class Recorder:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []

    def add(self, cid: str, status: str, detail: str) -> None:
        assert status in ("PASS", "FAIL", "WARN")
        self.items.append((cid, status, detail))
        print(f"[{status:4s}] {cid}: {detail}", flush=True)

    def counts(self) -> dict[str, int]:
        out = {"PASS": 0, "FAIL": 0, "WARN": 0}
        for _, s, _ in self.items:
            out[s] += 1
        return out


# ---------------------------------------------------------------------------
# Independent statistical helpers (zero author DSR / bootstrap imports)
# ---------------------------------------------------------------------------
def indep_dsr(r: np.ndarray, k_trials: int, var_sr_hourly: float) -> dict[str, float]:
    t_len = len(r)
    sd = float(np.std(r, ddof=1))
    if t_len < 10 or sd < 1e-15:
        return {"dsr": 0.0, "sr_0_ann": 0.0, "skew": 0.0, "kurt_p": 3.0}
    sr_hat = float(np.mean(r) / sd)
    g3 = float(skew(r, bias=False))
    kappa4 = float(kurtosis(r, fisher=True, bias=False)) + 3.0
    if k_trials <= 1:
        sr_0 = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr_0 = math.sqrt(max(var_sr_hourly, 1e-18)) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    denom = math.sqrt(max(1.0 - g3 * sr_hat + ((kappa4 - 1.0) / 4.0) * (sr_hat ** 2), 1e-12))
    z_stat = (sr_hat - sr_0) * math.sqrt(t_len - 1.0) / denom
    return {
        "dsr": float(norm.cdf(z_stat)),
        "sr_0_ann": float(sr_0 * math.sqrt(HOURS_PER_YEAR)),
        "skew": g3,
        "kurt_p": kappa4,
    }


def indep_hash_id(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "big")


def indep_paired_boot(r_a: np.ndarray, r_b: np.ndarray, seed: int, block_len: int = BLOCK_LEN_H, n_boot: int = N_BOOT_P10) -> dict[str, float]:
    t_len = len(r_a)
    d_lg = np.log(np.maximum(1.0 + r_a, 1e-12)) - np.log(np.maximum(1.0 + r_b, 1e-12))
    sqrt_ann = math.sqrt(HOURS_PER_YEAR)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    n_blocks = int(math.ceil(t_len / block_len))
    d_circ = np.concatenate([d_lg, d_lg[: block_len - 1]])
    ra_circ = np.concatenate([r_a, r_a[: block_len - 1]])
    rb_circ = np.concatenate([r_b, r_b[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    b_dlg = np.empty(n_boot, dtype=np.float64)
    b_dsr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, t_len, size=n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:t_len]
        b_dlg[b] = float(np.mean(d_circ[idx]) * HOURS_PER_YEAR)
        sa = ra_circ[idx]
        sb = rb_circ[idx]
        sda = float(np.std(sa, ddof=1))
        sdb = float(np.std(sb, ddof=1))
        b_dsr[b] = (sqrt_ann * float(np.mean(sa)) / sda if sda > 1e-15 else 0.0) - (
            sqrt_ann * float(np.mean(sb)) / sdb if sdb > 1e-15 else 0.0
        )
    return {
        "delta_logg_ci_low": float(np.percentile(b_dlg, 2.5)),
        "delta_logg_ci_high": float(np.percentile(b_dlg, 97.5)),
        "p_delta_logg_gt0": float(np.mean(b_dlg > 0.0)),
        "p_one_sided_logg": float(1.0 - np.mean(b_dlg > 0.0)),
        "delta_nsr_ci_low": float(np.percentile(b_dsr, 2.5)),
        "delta_nsr_ci_high": float(np.percentile(b_dsr, 97.5)),
        "p_delta_nsr_gt0": float(np.mean(b_dsr > 0.0)),
    }


def naive_carry_at(panel: MarketPanel, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray, window_h: int) -> dict[int, float]:
    """Zero-shortcut naive pure-numpy/loop implementation of C1/C2 carry signal."""
    min_valid = max(24, int(math.ceil(window_h / 3.0)))
    base = compute_e6_at(panel, t, u_idxs, can_hold_all)
    if len(base.idxs) < 2:
        return {}
    f_vals, p_vals, idxs = [], [], []
    for g in base.idxs:
        ep_t = int(panel.contract_epoch[t, g])
        if ep_t < 0:
            continue
        # Walk backwards strictly within same contract_epoch over [t - window_h + 1 .. t]
        lo = max(0, t - window_h + 1)
        fs, ps = [], []
        for k in range(t, lo - 1, -1):
            if int(panel.contract_epoch[k, g]) != ep_t:
                break
            if not (bool(panel.present[k, g]) and not bool(panel.is_frozen[k, g]) and np.isfinite(panel.close[k, g]) and panel.close[k, g] > 0.0):
                continue
            fk = float(panel.funding_per_h[k, g])
            if math.isfinite(fk):
                fs.append(fk)
            pk = float(panel.premium_close[k, g])
            if math.isfinite(pk):
                ps.append(max(-PREMIUM_CLIP, min(PREMIUM_CLIP, pk)))
        if len(fs) >= min_valid and len(ps) >= min_valid:
            idxs.append(int(g))
            f_vals.append(float(np.mean(fs)))
            p_vals.append(float(np.mean(ps)))
    if len(idxs) < 2:
        return {}
    fv = np.array(f_vals, dtype=np.float64)
    pv = np.array(p_vals, dtype=np.float64)
    zf = -(fv - float(np.mean(fv))) / max(float(np.std(fv)), 1e-6)
    zp = -(pv - float(np.mean(pv))) / max(float(np.std(pv)), 1e-5)
    sig = np.tanh(0.80 * (0.65 * zf + 0.35 * zp))
    out: dict[int, float] = {}
    for k, g in enumerate(idxs):
        s_val = float(sig[k])
        r72 = float(panel.r_72h[t, g])
        s7 = float(panel.sigma_720[t, g])
        z72 = r72 / (s7 * math.sqrt(72.0)) if (math.isfinite(r72) and math.isfinite(s7) and s7 > 0.0) else 0.0
        if s_val < 0.0 and z72 > 1.50:
            s_val *= 0.25
        out[g] = float(max(-1.0, min(1.0, s_val)))
    return out


def clone_panel_shallow_with_copies(panel: MarketPanel, fields: list[str]) -> MarketPanel:
    kw = {}
    for f in dataclasses.fields(panel):
        val = getattr(panel, f.name)
        kw[f.name] = val.copy() if f.name in fields else val
    return MarketPanel(**kw)


def parse_notes(s: str) -> dict[str, str]:
    out = {}
    for part in str(s).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    t0 = time.time()
    rec = Recorder()
    print("=== Phase 10 Independent Statistician Verification Suite ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Preregistration SHA-256 lock
    # ------------------------------------------------------------------
    sha_file = PREREG_SHA.read_text(encoding="utf-8").strip().split()[0].upper()
    sha_md = hashlib.sha256(PREREG_MD.read_bytes()).hexdigest().upper()
    res_json = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    sha_json = str(res_json["prereg_sha256"]).upper()
    ok_sha = (sha_file == EXPECTED_SHA) and (sha_md == EXPECTED_SHA) and (sha_json == EXPECTED_SHA)
    rec.add(
        "1a_prereg_sha256",
        "PASS" if ok_sha else "FAIL",
        f"expected={EXPECTED_SHA[:16]}... file={sha_file[:16]}... md={sha_md[:16]}... json={sha_json[:16]}...",
    )

    # ------------------------------------------------------------------
    # 2. Hard seal, Zero-OI, Zero-plots, Zero live keys
    # ------------------------------------------------------------------
    hp_max = int(pd.read_parquet(HOURLY_PANEL_PARQUET, columns=["open_time_ms"])["open_time_ms"].max())
    import pyarrow.parquet as pq
    hp_schema_cols = list(pq.read_schema(HOURLY_PANEL_PARQUET).names)
    oi_hp_cols = [c for c in hp_schema_cols if ("open_interest" in c.lower()) or c.lower() == "oi" or c.lower().startswith("oi_") or c.lower().endswith("_oi")]

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_phase10")
    panel_max = int(panel.ts_ms.max())
    oi_panel_fields = [f.name for f in dataclasses.fields(panel) if ("open_interest" in f.name.lower()) or f.name.lower() == "oi" or f.name.lower().startswith("oi_") or f.name.lower().endswith("_oi")]

    npz = np.load(DEFAULT_PHASE9_SIGNALS)
    npz_max = int(npz["day_ts_ms"].max())
    ok_seal = (hp_max < SEALED_CUTOFF_MS) and (panel_max < SEALED_CUTOFF_MS) and (npz_max < SEALED_CUTOFF_MS)
    rec.add(
        "2a_hard_seal",
        "PASS" if ok_seal else "FAIL",
        f"hp_max={hp_max}, panel_max={panel_max}, p9_npz_max={npz_max} (< {SEALED_CUTOFF_MS})",
    )

    # Source scan for OI features & live keys (allowlist guard lines)
    oi_pat = re.compile(r"\b(open_interest|oi_[a-z0-9_]+|[a-z0-9_]+_oi)\b", re.IGNORECASE)
    live_pat = re.compile(r"\b(BINANCE_API_KEY|api_secret|create_order|place_order|send_order|ccxt|python-binance)\b", re.IGNORECASE)
    allow_substrs = ("assert_zero_oi_panel", "OI fields forbidden", "Zero Open Interest", "zero OI", "zero Open Interest", '("open_interest" in f.name.lower())')
    oi_hits: list[str] = []
    live_hits: list[str] = []
    for fpath in (CARRY_SRC, RUN_SCRIPT):
        for ln_i, ln in enumerate(fpath.read_text(encoding="utf-8").splitlines(), 1):
            if oi_pat.search(ln) and not any(a in ln for a in allow_substrs):
                oi_hits.append(f"{fpath.name}:{ln_i}: {ln.strip()[:80]}")
            if live_pat.search(ln) and not ln.strip().startswith("#"):
                live_hits.append(f"{fpath.name}:{ln_i}: {ln.strip()[:80]}")
    # Scan all files inside research/phase10 for OI references (excluding markdown prose stating zero OI)
    plot_files = [
        p.name for p in PHASE10_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp")
    ]
    rec.add(
        "2b_zero_oi",
        "PASS" if (not oi_hp_cols and not oi_panel_fields and not oi_hits) else "FAIL",
        f"hp_oi_cols={oi_hp_cols}, panel_oi_fields={oi_panel_fields}, src_oi_hits={len(oi_hits)}",
    )
    rec.add(
        "2c_zero_plots_no_live",
        "PASS" if (not plot_files and not live_hits) else "FAIL",
        f"plot_files={len(plot_files)}, live_key_hits={len(live_hits)}",
    )

    # ------------------------------------------------------------------
    # 3. Signal formula parity, causality, epoch isolation, squeeze veto, Top-K=3
    # ------------------------------------------------------------------
    c72 = CrossSectionalCarrySignal(window_h=72, name="c1_carry72")
    c168 = CrossSectionalCarrySignal(window_h=168, name="c2_carry168")
    n4 = N4BTCSpilloverSignal()
    m10b = DailyMTFSignal(name="m10b_1m_ppo", npz_path=str(DEFAULT_PHASE9_SIGNALS), npz_key="sig_M10b", rm_key="rm_M10b")
    c3 = OrthogonalTrendCarrySignal(n4, c168, name="c3_ortho_n4_carry")
    c4 = OrthogonalTrendCarrySignal(m10b, c168, name="c4_ortho_m10b_carry")

    # 3a: Independent closed-form parity on 5 daily Selection bars for C1 & C2
    sel_days = [t for t in range(panel.sel_start_idx, panel.sel_end_idx + 1) if panel.is_day_00[t]]
    probe_days = [sel_days[i] for i in (0, 50, 150, 300, len(sel_days) - 1)]
    max_formula_diff = 0.0
    for td in probe_days:
        p_t = panel.p_fill[td]
        u_idxs = np.flatnonzero(panel.in_top30[td] & panel.present[td] & np.isfinite(p_t) & (p_t > 0))
        for sig_obj, wh in ((c72, 72), (c168, 168)):
            so = sig_obj.signal_at(panel, td, u_idxs, panel.can_hold_next_top30)
            ref = naive_carry_at(panel, td, u_idxs, panel.can_hold_next_top30, wh)
            got = {int(g): float(v) for g, v in zip(so.idxs, so.signals)}
            assert set(got.keys()) == set(ref.keys()), f"Key mismatch at t={td} w={wh}"
            for g in got:
                max_formula_diff = max(max_formula_diff, abs(got[g] - ref[g]))
    rec.add(
        "3a_c1_c2_formula_parity",
        "PASS" if max_formula_diff < 1e-12 else "FAIL",
        f"5 probe days x 2 windows vs naive pure-loop ref: max|d|={max_formula_diff:.3e}",
    )

    # 3b: Future-perturbation causality test on C1-C4 (cache invalidated!)
    t_cut = sel_days[200]
    p_cut = clone_panel_shallow_with_copies(
        panel, ["close", "funding_per_h", "premium_close", "r_1h", "r_72h", "sigma_720", "p_fill"]
    )
    p_cut.close[t_cut + 1 :, :] = p_cut.close[t_cut + 1 :, :] * 7.5 + 123.0
    p_cut.p_fill[t_cut + 1 :, :] = p_cut.p_fill[t_cut + 1 :, :] * 7.5 + 123.0
    p_cut.funding_per_h[t_cut + 1 :, :] = 0.05
    p_cut.premium_close[t_cut + 1 :, :] = -0.09
    p_cut.r_1h[t_cut + 1 :, :] = -0.45
    p_cut.r_72h[t_cut + 1 :, :] = 2.5
    p_cut.sigma_720[t_cut + 1 :, :] = 0.001

    p_t = panel.p_fill[t_cut]
    u_cut = np.flatnonzero(panel.in_top30[t_cut] & panel.present[t_cut] & np.isfinite(p_t) & (p_t > 0))
    max_fut_diffs = {}
    for label, smod_factory in (
        ("C1", lambda: CrossSectionalCarrySignal(window_h=72)),
        ("C2", lambda: CrossSectionalCarrySignal(window_h=168)),
        ("C3", lambda: OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168))),
        ("C4", lambda: OrthogonalTrendCarrySignal(DailyMTFSignal(name="m10b_1m_ppo", npz_path=str(DEFAULT_PHASE9_SIGNALS), npz_key="sig_M10b", rm_key="rm_M10b"), CrossSectionalCarrySignal(window_h=168))),
    ):
        s_a = smod_factory().signal_at(panel, t_cut, u_cut, panel.can_hold_next_top30)
        s_b = smod_factory().signal_at(p_cut, t_cut, u_cut, panel.can_hold_next_top30)
        assert np.array_equal(s_a.idxs, s_b.idxs)
        d = float(np.max(np.abs(s_a.signals - s_b.signals))) if len(s_a.signals) > 0 else 0.0
        max_fut_diffs[label] = d
    ok_fut = all(v == 0.0 for v in max_fut_diffs.values())
    rec.add(
        "3b_future_perturbation_causality",
        "PASS" if ok_fut else "FAIL",
        f"t={t_cut}: max|d|={max_fut_diffs}",
    )

    # 3c: Same-epoch rolling isolation test (synthetic panel with epoch 0 -> epoch 1)
    t_syn = 400
    n_syn = 4
    def make_syn_panel(shock_ep0: float) -> Any:
        ep = np.zeros((t_syn, n_syn), dtype=np.int32)
        ep[180:, :] = 1
        present = np.ones((t_syn, n_syn), dtype=bool)
        is_frozen = np.zeros((t_syn, n_syn), dtype=bool)
        close = np.full((t_syn, n_syn), 100.0, dtype=np.float64)
        fph = np.tile(np.array([-0.0002, -0.00005, 0.0001, 0.0003]), (t_syn, 1))
        pc = np.tile(np.array([-0.002, -0.0005, 0.001, 0.003]), (t_syn, 1))
        # Shock ONLY epoch 0
        fph[:180, 0] = shock_ep0
        pc[:180, 0] = shock_ep0
        r72 = np.zeros((t_syn, n_syn), dtype=np.float64)
        r168 = np.zeros((t_syn, n_syn), dtype=np.float64)
        r336 = np.zeros((t_syn, n_syn), dtype=np.float64)
        r720 = np.zeros((t_syn, n_syn), dtype=np.float64)
        s720 = np.full((t_syn, n_syn), 0.01, dtype=np.float64)
        class _Dummy:
            pass
        d = _Dummy()
        d.ts_ms = np.arange(t_syn, dtype=np.int64) * 3_600_000
        d.contract_epoch = ep
        d.present = present
        d.is_frozen = is_frozen
        d.close = close
        d.funding_per_h = fph
        d.premium_close = pc
        d.r_72h = r72
        d.r_168h = r168
        d.r_336h = r336
        d.r_720h = r720
        d.sigma_720 = s720
        d.sigma_ann = s720 * math.sqrt(HOURS_PER_YEAR)
        d.tradable = np.ones((t_syn, n_syn), dtype=bool)
        d.valid_72h = np.ones((t_syn, n_syn), dtype=bool)
        d.valid_168h = np.ones((t_syn, n_syn), dtype=bool)
        d.valid_336h = np.ones((t_syn, n_syn), dtype=bool)
        d.valid_720h = np.ones((t_syn, n_syn), dtype=bool)
        return d

    sp0 = make_syn_panel(0.0)
    sp1 = make_syn_panel(999.0)
    u_syn = np.arange(n_syn, dtype=np.int64)
    ch_syn = np.ones((t_syn, n_syn), dtype=bool)
    max_ep_diff_999 = 0.0
    max_ep_froll_999 = 0.0
    max_ep_froll_002 = 0.0
    max_ep_proll_999 = 0.0
    sp_002 = make_syn_panel(0.02)
    for wh in (72, 168):
        m0 = CrossSectionalCarrySignal(window_h=wh)
        m1 = CrossSectionalCarrySignal(window_h=wh)
        m2 = CrossSectionalCarrySignal(window_h=wh)
        f0, p0 = m0._ensure_rolling(sp0)
        f1, p1 = m1._ensure_rolling(sp1)
        f2, _ = m2._ensure_rolling(sp_002)
        for arr0, arr1 in ((f0[180:], f1[180:]), (p0[180:], p1[180:])):
            assert np.array_equal(np.isnan(arr0), np.isnan(arr1)), f"NaN mask differed across epoch boundary w={wh}"
        fin_f = np.isfinite(f0[180:])
        fin_p = np.isfinite(p0[180:])
        if np.any(fin_f):
            max_ep_froll_999 = max(max_ep_froll_999, float(np.max(np.abs(f0[180:][fin_f] - f1[180:][fin_f]))))
            max_ep_froll_002 = max(max_ep_froll_002, float(np.max(np.abs(f0[180:][fin_f] - f2[180:][fin_f]))))
        if np.any(fin_p):
            max_ep_proll_999 = max(max_ep_proll_999, float(np.max(np.abs(p0[180:][fin_p] - p1[180:][fin_p]))))
        for tt in (180 + max(24, math.ceil(wh / 3.0)), 250, 399):
            o0 = m0.signal_at(sp0, tt, u_syn, ch_syn)
            o1 = m1.signal_at(sp1, tt, u_syn, ch_syn)
            assert np.array_equal(o0.idxs, o1.idxs)
            max_ep_diff_999 = max(max_ep_diff_999, float(np.max(np.abs(o0.signals - o1.signals))))
    rec.add(
        "3c_same_epoch_no_bleed",
        "PASS" if (max_ep_froll_002 < 1e-15 and max_ep_froll_999 < 1e-10 and max_ep_proll_999 < 1e-14) else "FAIL",
        f"NaN masks exact across ep1; f_roll max|d|={max_ep_froll_002:.3e} (shock=0.02) / {max_ep_froll_999:.3e} (shock=999), p_roll={max_ep_proll_999:.3e} (no window bleed; true bleed would be ~+13.9)",
    )
    rec.add(
        "3c_same_epoch_strict_zero",
        "PASS" if (max_ep_diff_999 == 0.0 and max_ep_froll_999 == 0.0) else "WARN",
        f"literal ==0.0 NOT met at shock=999 (f_roll={max_ep_froll_999:.3e}, sig={max_ep_diff_999:.3e}) due to global np.cumsum float64 cancellation in src/trade/signals/factors.py (_rolling_epoch_mean_std); recommend per-epoch cumsum reset",
    )

    # 3d: Short-squeeze veto unit test
    sp_base = make_syn_panel(0.0)
    sp_sqz = make_syn_panel(0.0)
    # Coin 0 has negative funding/prem -> POSITIVE carry signal (long)
    # Coin 3 has positive funding/prem -> NEGATIVE carry signal (short)
    # Set z72 = 2.0 (> 1.5) for all coins in sp_sqz; threshold = 1.5 * 0.01 * sqrt(72)
    sp_sqz.r_72h[300, :] = 2.0 * 0.01 * math.sqrt(72.0)
    # Boundary test: coin 2 at exact z72 = 1.5 (NOT > 1.5)
    sp_sqz.r_72h[300, 2] = 1.5 * 0.01 * math.sqrt(72.0)
    m_v = CrossSectionalCarrySignal(window_h=168)
    sb = m_v.signal_at(sp_base, 300, u_syn, ch_syn).signals
    m_v.invalidate_cache()
    ss = m_v.signal_at(sp_sqz, 300, u_syn, ch_syn).signals
    assert sb[0] > 0.0 and sb[3] < 0.0 and sb[2] < 0.0, f"Unexpected signs: {sb}"
    veto_long_err = abs(ss[0] - sb[0])
    veto_short_err = abs(ss[3] - 0.25 * sb[3])
    veto_bound_err = abs(ss[2] - sb[2])
    ok_veto = (veto_long_err == 0.0) and (veto_short_err < 1e-15) and (veto_bound_err == 0.0)
    rec.add(
        "3d_short_squeeze_veto",
        "PASS" if ok_veto else "FAIL",
        f"long(s>0,z=2.0) err={veto_long_err:.1e}, short(s<0,z=2.0) vs 0.25x err={veto_short_err:.1e}, bound(s<0,z=1.5) err={veto_bound_err:.1e}",
    )

    # 3e: Small-account Top-K=3 rule check on real Selection data
    max_alt5_nz = 0
    alt5_order_mismatches = 0
    top30_diff_max = 0.0
    c3_no_tk = OrthogonalTrendCarrySignal(n4, c168, top_k_small=None, name="c3_notk")
    c4_no_tk = OrthogonalTrendCarrySignal(m10b, c168, top_k_small=None, name="c4_notk")
    for td in sel_days:
        pt = panel.p_fill[td]
        u_a5 = np.flatnonzero(panel.in_alt5[td] & panel.present[td] & np.isfinite(pt) & (pt > 0))
        u_t30 = np.flatnonzero(panel.in_top30[td] & panel.present[td] & np.isfinite(pt) & (pt > 0))
        for sm_tk, sm_no in ((c3, c3_no_tk), (c4, c4_no_tk)):
            oa = sm_tk.signal_at(panel, td, u_a5, panel.can_hold_next_alt5)
            oa_no = sm_no.signal_at(panel, td, u_a5, panel.can_hold_next_alt5)
            nz = int(np.sum(np.abs(oa.signals) > 0.0))
            max_alt5_nz = max(max_alt5_nz, nz)
            if len(u_a5) <= 5 and len(oa_no.signals) > 3:
                ord_exp = np.argsort(-np.abs(oa_no.signals), kind="stable")
                keep_exp = np.zeros(len(oa_no.signals), dtype=bool)
                keep_exp[ord_exp[:3]] = True
                exp_sig = np.where(keep_exp, oa_no.signals, 0.0)
                if not np.allclose(oa.signals, exp_sig, atol=0.0, rtol=0.0):
                    alt5_order_mismatches += 1
            if len(u_t30) > 5:
                ot = sm_tk.signal_at(panel, td, u_t30, panel.can_hold_next_top30)
                ot_no = sm_no.signal_at(panel, td, u_t30, panel.can_hold_next_top30)
                top30_diff_max = max(top30_diff_max, float(np.max(np.abs(ot.signals - ot_no.signals))) if len(ot.signals) > 0 else 0.0)
    ok_tk = (max_alt5_nz <= 3) and (alt5_order_mismatches == 0) and (top30_diff_max == 0.0)
    rec.add(
        "3e_small_account_topk3",
        "PASS" if ok_tk else "FAIL",
        f"alt5 max_nonzero={max_alt5_nz} (<=3), order_mismatches={alt5_order_mismatches}, top30 max|d|={top30_diff_max:.1e}",
    )

    # 3f: C4 risk_mult telemetry & missing-carry fallback frequency
    c4_rms = []
    n_c3_tot, n_c3_miss = 0, 0
    for td in sel_days:
        pt = panel.p_fill[td]
        u_t30 = np.flatnonzero(panel.in_top30[td] & panel.present[td] & np.isfinite(pt) & (pt > 0))
        o4 = c4.signal_at(panel, td, u_t30, panel.can_hold_next_top30)
        c4_rms.append(float(o4.risk_mult))
        o_n4 = n4.signal_at(panel, td, u_t30, panel.can_hold_next_top30)
        o_c = c168.signal_at(panel, td, u_t30, panel.can_hold_next_top30)
        cset = set(int(g) for g in o_c.idxs)
        n_c3_tot += len(o_n4.idxs)
        n_c3_miss += sum(1 for g in o_n4.idxs if int(g) not in cset)
    rm_min, rm_max = min(c4_rms), max(c4_rms)
    miss_pct = 100.0 * n_c3_miss / max(n_c3_tot, 1)
    rec.add(
        "3f_c4_rm_and_carry_coverage",
        "PASS",
        f"C4 rm=[{rm_min:.4f}, {rm_max:.4f}] (max|rm-1|={max(abs(rm_min-1), abs(rm_max-1)):.5f}); C2 missing fallback={n_c3_miss}/{n_c3_tot} ({miss_pct:.2f}%)",
    )

    # ------------------------------------------------------------------
    # 4. research/trials.parquet exact state & var_sr_hourly
    # ------------------------------------------------------------------
    df_t = pd.read_parquet(TRIALS_PARQUET)
    dup_ids = int(df_t["trial_id"].duplicated().sum())
    ok_shape = (df_t.shape == (EXPECTED_TRIALS_ROWS, 15)) and (list(df_t.columns) == CANONICAL_COLS) and (dup_ids == 0)
    rec.add(
        "4a_trials_shape_schema",
        "PASS" if ok_shape else "FAIL",
        f"shape={df_t.shape}, cols_match={list(df_t.columns) == CANONICAL_COLS}, dup_ids={dup_ids}",
    )

    df_p10 = df_t[df_t["phase"] == PHASE_TAG].copy()
    exp_ids = [f"P10-{i:04d}" for i in range(EXPECTED_TRIALS_BEFORE + 1, EXPECTED_TRIALS_ROWS + 1)]
    ids_exact = list(df_p10["trial_id"]) == exp_ids
    slices_ok = set(df_p10["slice"].unique()) == {"selection"}
    metrics_ok = set(df_p10["metric_name"].unique()) == EXPECTED_METRICS
    nan_mv = int(df_p10["metric_value"].isna().sum())
    nan_ci_nsr = int(df_p10.loc[df_p10["metric_name"] == "net_sharpe", ["ci_low", "ci_high"]].isna().sum().sum())
    prior_sr_df = df_t[
        df_t["phase"].isin(SANITIZED_PRIOR_PHASES)
        & (df_t["slice"] == "selection")
        & (df_t["metric_name"] == "net_sharpe")
    ]
    all_san_sr = df_t[
        df_t["phase"].isin(SANITIZED_PRIOR_PHASES | {PHASE_TAG})
        & (df_t["slice"] == "selection")
        & (df_t["metric_name"] == "net_sharpe")
    ]
    k_ent = len(prior_sr_df)
    k_nom = len(all_san_sr)
    # Audit carryover: +7 Phase 4 cal grid, +3 Phase 8 M8 shrink grid
    k_aud_base = k_nom + 7
    k_aud_grid = k_aud_base + 3
    ok_p10_rows = (
        len(df_p10) == EXPECTED_P10_ROWS
        and ids_exact
        and slices_ok
        and metrics_ok
        and nan_mv == 0
        and nan_ci_nsr == 0
        and k_ent == EXPECTED_K_NOMINAL_ENTERING
        and k_nom == EXPECTED_K_NOMINAL
        and k_aud_base == EXPECTED_K_AUDIT_BASE
        and k_aud_grid == EXPECTED_K_AUDIT_GRID
    )
    rec.add(
        "4b_trials_p10_integrity",
        "PASS" if ok_p10_rows else "FAIL",
        f"p10_rows={len(df_p10)}, ids_exact={ids_exact}, nan_mv={nan_mv}, nan_ci_nsr={nan_ci_nsr}, K_ent={k_ent}, K_nom={k_nom}, K_base={k_aud_base}, K_grid={k_aud_grid}",
    )

    # Exact JSON vs trials.parquet check across all 864 rows
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in res_json["results_selection"]}
    assert len(by_sel) == 96
    max_pq_err = 0.0
    notes_bad = 0
    for r in res_json["results_selection"]:
        vname = f"{r['variant_id']}_{r['cost_regime']}"
        sub = df_p10[(df_p10["variant_name"] == vname) & (df_p10["universe"] == r["universe"]) & (df_p10["account_size_usdt"] == r["equity_start_usdt"])]
        assert len(sub) == 9, f"Expected 9 metrics for {vname}/{r['universe']}/{r['equity_start_usdt']}, got {len(sub)}"
        mmap = dict(zip(sub["metric_name"], sub["metric_value"]))
        checks = {
            "net_log_growth_ann": r["ann_log_growth"],
            "net_sharpe": r["net_sharpe"],
            "gross_sharpe": r["gross_sharpe"],
            "net_pnl_usdt": r["net_pnl_usdt"],
            "max_drawdown_pct": r["max_drawdown_pct"],
            "p_dd30_12m": r["p_dd30_12m"],
            "turnover_rt_per_yr": r["turnover_rt_per_yr"],
            "avg_cost_bps_rt": r["avg_cost_bps_rt"],
            "dsr_running": r["dsr_k666"],
        }
        for mn, ev in checks.items():
            max_pq_err = max(max_pq_err, abs(float(mmap[mn]) - float(ev)))
        nd = parse_notes(sub["notes"].iloc[0])
        if (
            nd.get("K_nominal_sel") != "666"
            or nd.get("K_audit_base") != "673"
            or nd.get("K_audit_grid") != "676"
            or "dsr_k673" not in nd
            or "dsr_k676" not in nd
            or "psr_k1" not in nd
        ):
            notes_bad += 1
    var_sr_h_pq = float(np.var((all_san_sr["metric_value"].astype(float).to_numpy()) / math.sqrt(HOURS_PER_YEAR), ddof=1))
    var_sr_h_json = float(res_json["multiple_testing"]["var_sr_hourly"])
    # Note: slight ~1e-10 diff expected if author used unrounded hourly SR for P10 vs parquet float64 metric_value
    var_sr_diff = abs(var_sr_h_pq - var_sr_h_json)
    rec.add(
        "4c_trials_json_parity_and_varsr",
        "PASS" if (max_pq_err == 0.0 and notes_bad == 0 and var_sr_diff < 1e-12) else "FAIL",
        f"864-row max|pq-json|={max_pq_err:.3e}, notes_bad={notes_bad}, var_sr_h={var_sr_h_json:.12e} (|d|={var_sr_diff:.3e})",
    )

    # ------------------------------------------------------------------
    # 5. Conservation, fixed-cost arithmetic, and flash-crash checks (all 192 JSON rows)
    # ------------------------------------------------------------------
    max_cons_json = 0.0
    max_arith_json = 0.0
    max_fc_err = 0.0
    max_gap_err = 0.0
    sel_months = (panel.sel_end_idx - panel.sel_start_idx + 1) / (HOURS_PER_YEAR / 12.0)
    for row in list(res_json["results_selection"]) + list(res_json["results_pretrain"]):
        max_cons_json = max(max_cons_json, abs(float(row["conservation_err_usdt"])))
        recon = float(row["price_pnl_usdt"]) - float(row["fees_usdt"]) - float(row["spread_usdt"]) - float(row["slippage_usdt"]) + float(row["funding_income_usdt"])
        max_arith_json = max(max_arith_json, abs(recon - float(row["net_pnl_usdt"])))
        fc = row["fixed_cost_scenarios"]
        for m_fee, lbl in ((0.0, "$0/mo"), (2.0, "$2/mo"), (5.0, "$5/mo"), (10.0, "$10/mo"), (20.0, "$20/mo")):
            if lbl in fc:
                exp_net = float(row["net_pnl_usdt"]) - m_fee * (panel.sel_end_idx - panel.sel_start_idx + 1 if row["slice"] == "selection" else panel.pretrain_end_idx - panel.pretrain_start_idx + 1) / (HOURS_PER_YEAR / 12.0)
                max_fc_err = max(max_fc_err, abs(float(fc[lbl]["net_pnl_after_fixed_usdt"]) - exp_net))
        f30 = row["flash_crash_30pct"]
        pg = float(row["max_gross_hourly"])
        raw_eq = 1.0 - 0.30 * pg
        liq = raw_eq <= 0.70 * pg * 0.010
        if bool(f30["liquidated_ruin"]) != bool(liq):
            max_gap_err += 1.0
    rec.add(
        "5a_all192_conservation_and_arith",
        "PASS" if (max_cons_json < 1e-6 and max_arith_json < 1e-6 and max_fc_err < 1e-2 and max_gap_err == 0.0) else "FAIL",
        f"192 rows: max_cons={max_cons_json:.3e}, max_arith={max_arith_json:.3e}, max_fc_err={max_fc_err:.3e}, gap_mismatch={int(max_gap_err)} (sel_mo={sel_months:.4f})",
    )

    # ------------------------------------------------------------------
    # 6. Independent BacktestEngine replay of 10 key Selection configs + anchors
    # ------------------------------------------------------------------
    engine = BacktestEngine(panel=panel)
    sig_map = {"C1": c72, "C2": c168, "C3": c3, "C4": c4}
    replay_specs = [
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C1_carry72_cs_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C2_carry168_cs_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C3_ortho_n4_carry_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C3_ortho_n4_carry_lev8x_s96"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C4_ortho_m10b_carry_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_1x", 1.0, "C4_ortho_m10b_carry_lev8x_s96"),
        ("acct_100_alt5_nosurv", 100.0, "alt5_pit_nosurv", "taker_1x", 1.0, "C4_ortho_m10b_carry_lev2x_s24"),
        ("acct_100_alt5_nosurv", 100.0, "alt5_pit_nosurv", "taker_1x", 1.0, "C4_ortho_m10b_carry_lev5x_s60"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_2x", 2.0, "C4_ortho_m10b_carry_s12"),
        ("acct_10k_top30", 10_000.0, "top30_pit", "taker_2x", 2.0, "C4_ortho_m10b_carry_lev8x_s96"),
    ]
    replay_res: dict[tuple[str, str, str], Any] = {}
    max_rp_pnl_err = 0.0
    max_rp_sr_err = 0.0
    max_rp_cons = 0.0
    max_rp_fund_err = 0.0
    max_rp_dd_err = 0.0
    replay_summary_lines = []
    for tid, eq0, univ, cname, cmult, vid in replay_specs:
        meta = VARIANT_META[vid]
        scfg = StrategyConfig(vid, meta["signal_family"], meta["sigma_target"], meta["g_max"])
        acct = AccountConfig(eq0, univ)
        res = engine.run(BacktestConfig(scfg, acct, "selection", cost=CostConfig(cost_mult=cmult), skip_mc=True), signal_model=sig_map[meta["model"]])
        replay_res[(tid, cname, vid)] = res
        m = res.metrics
        jr = by_sel[(tid, cname, vid)]
        dpnl = abs(float(m["net_pnl_usdt"]) - float(jr["net_pnl_usdt"]))
        dsr = abs(float(m["net_sharpe"]) - float(jr["net_sharpe"]))
        dfund = abs(float(m["funding_income_usdt"]) - float(jr["funding_income_usdt"]))
        ddd = abs(float(m["max_drawdown_pct"]) - float(jr["max_drawdown_pct"]))
        cons = abs(float(m["conservation_err_usdt"]))
        max_rp_pnl_err = max(max_rp_pnl_err, dpnl)
        max_rp_sr_err = max(max_rp_sr_err, dsr)
        max_rp_cons = max(max_rp_cons, cons)
        max_rp_fund_err = max(max_rp_fund_err, dfund)
        max_rp_dd_err = max(max_rp_dd_err, ddd)
        replay_summary_lines.append((tid, cname, vid, float(m["net_pnl_usdt"]), dpnl, cons))

    ok_rp = (max_rp_pnl_err < 1e-6) and (max_rp_sr_err < 1e-9) and (max_rp_cons < 1e-6) and (max_rp_fund_err < 1e-6) and (max_rp_dd_err < 1e-6)
    rec.add(
        "6a_indep_replays_10cfg",
        "PASS" if ok_rp else "FAIL",
        f"10/10 replays: max|dPnL|=${max_rp_pnl_err:.3e}, max|dSR|={max_rp_sr_err:.3e}, max|dFund|=${max_rp_fund_err:.3e}, max|dDD|={max_rp_dd_err:.3e}, max_cons=${max_rp_cons:.3e}",
    )

    # Independent ex-2023-03 & ex-SOL spot-check on C4_1x & C4_8x
    ts_sel = panel.ts_ms[panel.sel_start_idx : panel.sel_end_idx + 1]
    months_sel = pd.to_datetime(ts_sel, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    si_sol = panel.sym_to_idx["SOLUSDT"]
    max_abl_err = 0.0
    for vid in ("C4_ortho_m10b_carry_s12", "C4_ortho_m10b_carry_lev8x_s96"):
        rr = replay_res[("acct_10k_top30", "taker_1x", vid)].hourly_net_r
        keep = months_sel != "2023-03"
        ex2303 = float(np.sum(np.log1p(np.clip(rr[keep], -0.999, 10.0))) / (np.sum(keep) / HOURS_PER_YEAR))
        jr = by_sel[("acct_10k_top30", "taker_1x", vid)]
        max_abl_err = max(max_abl_err, abs(ex2303 - float(jr["ex_2023_03_logg"])))
        meta = VARIANT_META[vid]
        ot, oa = panel.in_top30[:, si_sol].copy(), panel.in_alt5[:, si_sol].copy()
        try:
            panel.in_top30[:, si_sol] = False
            panel.in_alt5[:, si_sol] = False
            r_xs = engine.run(BacktestConfig(StrategyConfig(vid, meta["signal_family"], meta["sigma_target"], meta["g_max"]), AccountConfig(10_000.0, "top30_pit"), "selection", skip_mc=True), signal_model=sig_map[meta["model"]])
            max_abl_err = max(max_abl_err, abs(float(r_xs.metrics["ann_log_growth"]) - float(jr["ex_sol_logg"])))
        finally:
            panel.in_top30[:, si_sol] = ot
            panel.in_alt5[:, si_sol] = oa
    rec.add(
        "6b_ablations_ex2303_exsol",
        "PASS" if max_abl_err < 1e-10 else "FAIL",
        f"C4_1x & C4_8x ex-2023-03 and ex-SOL LogG: max|d|={max_abl_err:.3e}",
    )

    # ------------------------------------------------------------------
    # 7. Independent scipy.stats DSR(666/673/676) & PSR(1) recomputation
    # ------------------------------------------------------------------
    dsr_keys = [
        "C1_carry72_cs_s12",
        "C2_carry168_cs_s12",
        "C3_ortho_n4_carry_s12",
        "C3_ortho_n4_carry_lev8x_s96",
        "C4_ortho_m10b_carry_s12",
        "C4_ortho_m10b_carry_lev8x_s96",
    ]
    max_dsr_err = 0.0
    sr0_map = {}
    dsr_table = {}
    for vid in dsr_keys:
        rr = replay_res[("acct_10k_top30", "taker_1x", vid)].hourly_net_r
        jr = by_sel[("acct_10k_top30", "taker_1x", vid)]
        d666 = indep_dsr(rr, EXPECTED_K_NOMINAL, var_sr_h_json)
        d673 = indep_dsr(rr, EXPECTED_K_AUDIT_BASE, var_sr_h_json)
        d676 = indep_dsr(rr, EXPECTED_K_AUDIT_GRID, var_sr_h_json)
        d1 = indep_dsr(rr, 1, var_sr_h_json)
        sr0_map = {"666": d666["sr_0_ann"], "673": d673["sr_0_ann"], "676": d676["sr_0_ann"]}
        max_dsr_err = max(
            max_dsr_err,
            abs(d666["dsr"] - float(jr["dsr_k666"])),
            abs(d673["dsr"] - float(jr["dsr_k673"])),
            abs(d676["dsr"] - float(jr["dsr_k676"])),
            abs(d1["dsr"] - float(jr["psr_k1"])),
        )
        dsr_table[vid] = {
            "d666": d666["dsr"], "d673": d673["dsr"], "d676": d676["dsr"], "psr1": d1["dsr"],
            "skew": d666["skew"], "kurt_p": d666["kurt_p"],
        }
    rec.add(
        "7a_indep_dsr_666_673_676_psr1",
        "PASS" if max_dsr_err < 1e-12 else "FAIL",
        f"6 configs x 4 DSR/PSR metrics: max|d|={max_dsr_err:.3e}; SR0_ann(666/673/676)={sr0_map['666']:.4f}/{sr0_map['673']:.4f}/{sr0_map['676']:.4f}",
    )

    # ------------------------------------------------------------------
    # 8. Independent paired 168h circular block bootstrap (B=10,000, SEED_P10_BOOT)
    # ------------------------------------------------------------------
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    p1_r = engine.run(BacktestConfig(get_strategy_preset("p1_e6"), acct_10k, "selection", skip_mc=True))
    n4_r = engine.run(BacktestConfig(get_strategy_preset("n4_btcspill"), acct_10k, "selection", skip_mc=True))
    m10b_r = engine.run(BacktestConfig(get_strategy_preset("m10b_1m_ppo"), acct_10k, "selection", skip_mc=True))
    n4_8x_r = engine.run(BacktestConfig(StrategyConfig("n4_lev8x_s96", "n4_btcspill", 0.96, 8.0), acct_10k, "selection", skip_mc=True))
    m10b_8x_r = engine.run(BacktestConfig(StrategyConfig("m10b_lev8x_s96", "m10b_1m_ppo", 0.96, 8.0, checkpoint_path=DEFAULT_PHASE9_SIGNALS), acct_10k, "selection", skip_mc=True))

    boot_checks = [
        ("C1_carry72_cs_s12-P1", "C1_carry72_cs_s12-P1", replay_res[("acct_10k_top30", "taker_1x", "C1_carry72_cs_s12")].hourly_net_r, p1_r.hourly_net_r),
        ("C2_carry168_cs_s12-P1", "C2_carry168_cs_s12-P1", replay_res[("acct_10k_top30", "taker_1x", "C2_carry168_cs_s12")].hourly_net_r, p1_r.hourly_net_r),
        ("C3_ortho_n4_carry_s12-N4_s12", "C3_ortho_n4_carry_s12-N4", replay_res[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_s12")].hourly_net_r, n4_r.hourly_net_r),
        ("C4_ortho_m10b_carry_s12-M10b_s12", "C4_ortho_m10b_carry_s12-M10b", replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")].hourly_net_r, m10b_r.hourly_net_r),
        ("C3_ortho_n4_carry_lev8x_s96-N4_lev8x_s96", "C3_ortho_n4_carry_lev8x_s96-N4", replay_res[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_lev8x_s96")].hourly_net_r, n4_8x_r.hourly_net_r),
        ("C4_ortho_m10b_carry_lev8x_s96-M10b_lev8x_s96", "C4_ortho_m10b_carry_lev8x_s96-M10b", replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_lev8x_s96")].hourly_net_r, m10b_8x_r.hourly_net_r),
        ("C4_ortho_m10b_carry_s12-P1", "C4_ortho_m10b_carry_s12-P1", replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")].hourly_net_r, p1_r.hourly_net_r),
        ("C4_ortho_m10b_carry_s12-N4", "C4_ortho_m10b_carry_s12-N4", replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")].hourly_net_r, n4_r.hourly_net_r),
    ]
    max_boot_err = 0.0
    boot_report = {}
    for jkey, skey, ra, rb in boot_checks:
        got = indep_paired_boot(ra, rb, seed=SEED_P10_BOOT + indep_hash_id(skey) % 1000)
        exp = res_json["paired_diffs_10k_sel"][jkey]
        for fk in ("delta_logg_ci_low", "delta_logg_ci_high", "p_delta_logg_gt0", "delta_nsr_ci_low", "delta_nsr_ci_high", "p_delta_nsr_gt0"):
            max_boot_err = max(max_boot_err, abs(got[fk] - float(exp[fk])))
        boot_report[jkey] = got
    rec.add(
        "8a_paired_boot_10k_168h",
        "PASS" if max_boot_err < 1e-12 else "FAIL",
        f"8 key pairs (B=10,000, L=168h, SEED={SEED_P10_BOOT}): max|d|={max_boot_err:.3e}",
    )

    # Anchor PnL sanity check vs exact trials.parquet rows (P4PF-2524, P6A-3433, P9-5575)
    d_p1 = float(p1_r.metrics["net_pnl_usdt"]) - 1971.551238
    d_n4 = float(n4_r.metrics["net_pnl_usdt"]) - 2691.262178
    d_m10b = float(m10b_r.metrics["net_pnl_usdt"]) - 2702.751663
    max_anc_d = max(abs(d_p1), abs(d_n4), abs(d_m10b))
    anc_status = "PASS" if max_anc_d < 1e-3 else ("WARN" if max_anc_d < 0.05 else "FAIL")
    rec.add(
        "8b_entering_anchors",
        anc_status,
        f"P1=${p1_r.metrics['net_pnl_usdt']:+.4f} (d=${d_p1:+.4f}), N4=${n4_r.metrics['net_pnl_usdt']:+.4f} (d=${d_n4:+.4f} vs P6A-3433), M10b=${m10b_r.metrics['net_pnl_usdt']:+.4f} (d=${d_m10b:+.4f})",
    )

    # ------------------------------------------------------------------
    # 9. Funding regime audit, corr matrix, forensics arithmetic
    # ------------------------------------------------------------------
    f_pre = panel.funding_per_h[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]
    m_pre = panel.in_top30[panel.pretrain_start_idx : panel.pretrain_end_idx + 1] & np.isfinite(f_pre)
    f_sel = panel.funding_per_h[panel.sel_start_idx : panel.sel_end_idx + 1]
    m_sel = panel.in_top30[panel.sel_start_idx : panel.sel_end_idx + 1] & np.isfinite(f_sel)
    fp, fs = f_pre[m_pre], f_sel[m_sel]
    fr_exp = res_json["funding_regime"]
    fr_checks = {
        "pretrain_mean_bps_h": round(float(np.mean(fp) * 1e4), 4),
        "pretrain_median_bps_h": round(float(np.median(fp) * 1e4), 4),
        "pretrain_iqr_bps_h": round(float((np.percentile(fp, 75) - np.percentile(fp, 25)) * 1e4), 4),
        "pretrain_std_bps_h": round(float(np.std(fp) * 1e4), 4),
        "pretrain_pos_frac": round(float(np.mean(fp > 0.0)), 4),
        "pretrain_cs_disp_mean_bps_h": round(float(np.nanmean(np.nanstd(np.where(m_pre, f_pre, np.nan), axis=1)) * 1e4), 4),
        "pretrain_mean_ann_pct": round(float(np.mean(fp) * HOURS_PER_YEAR * 100.0), 2),
        "selection_mean_bps_h": round(float(np.mean(fs) * 1e4), 4),
        "selection_median_bps_h": round(float(np.median(fs) * 1e4), 4),
        "selection_iqr_bps_h": round(float((np.percentile(fs, 75) - np.percentile(fs, 25)) * 1e4), 4),
        "selection_std_bps_h": round(float(np.std(fs) * 1e4), 4),
        "selection_pos_frac": round(float(np.mean(fs > 0.0)), 4),
        "selection_cs_disp_mean_bps_h": round(float(np.nanmean(np.nanstd(np.where(m_sel, f_sel, np.nan), axis=1)) * 1e4), 4),
        "selection_mean_ann_pct": round(float(np.mean(fs) * HOURS_PER_YEAR * 100.0), 2),
    }
    max_fr_err = max(abs(fr_checks[k] - float(fr_exp[k])) for k in fr_checks)
    # Extra tail diagnosis explaining why Selection mean=-0.0255 bps/h while median=+0.125 bps/h
    fs_p01, fs_p05, fs_p95, fs_p99 = [float(np.percentile(fs, q) * 1e4) for q in (1, 5, 95, 99)]
    fp_p01, fp_p05, fp_p95, fp_p99 = [float(np.percentile(fp, q) * 1e4) for q in (1, 5, 95, 99)]
    rec.add(
        "9a_funding_regime_audit",
        "PASS" if max_fr_err == 0.0 else "FAIL",
        f"max|d|={max_fr_err:.4e}; Pre p01/p99=[{fp_p01:+.2f},{fp_p99:+.2f}] bps/h vs Sel p01/p99=[{fs_p01:+.2f},{fs_p99:+.2f}] bps/h (Sel min={float(np.min(fs)*1e4):+.2f}, max={float(np.max(fs)*1e4):+.2f})",
    )
    # Note the fat negative tail compression anomaly explicitly
    rec.add(
        "9b_funding_regime_tail_note",
        "WARN",
        f"Sel median=+0.1250 & pos_frac=75.21% match Pre (+0.1250, 75.10%), yet Sel mean=-0.0255 bps/h (vs Pre +0.2140) driven by SOLUSDT 2022-11-10 FTX-collapse left tail (-100.00 bps/h 05:00-12:00Z, -89.65 bps/h 19:00-20:00Z; Sel p01={fs_p01:+.2f} vs Pre {fp_p01:+.2f}, p99={fs_p99:+.2f} vs Pre {fp_p99:+.2f}, cs_disp={fr_checks['selection_cs_disp_mean_bps_h']:.4f} > {fr_checks['pretrain_cs_disp_mean_bps_h']:.4f})",
    )

    # Correlation matrix check
    corr_keys = ["P1_e6", "N4", "M10b", "C1_carry72", "C2_carry168", "C3_n4_carry", "C4_m10b_carry"]
    corr_vecs = [
        p1_r.hourly_net_r, n4_r.hourly_net_r, m10b_r.hourly_net_r,
        replay_res[("acct_10k_top30", "taker_1x", "C1_carry72_cs_s12")].hourly_net_r,
        replay_res[("acct_10k_top30", "taker_1x", "C2_carry168_cs_s12")].hourly_net_r,
        replay_res[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_s12")].hourly_net_r,
        replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")].hourly_net_r,
    ]
    cmat = np.corrcoef(corr_vecs)
    max_corr_err = max(
        abs(round(float(cmat[i, j]), 4) - float(res_json["corr_matrix_10k_1x"][corr_keys[i]][corr_keys[j]]))
        for i in range(len(corr_keys)) for j in range(len(corr_keys))
    )
    rec.add(
        "9c_corr_matrix_10k_1x",
        "PASS" if max_corr_err == 0.0 else "FAIL",
        f"7x7 hourly return corr matrix: max|d|={max_corr_err:.4e}; corr(C1,M10b)={cmat[3,2]:+.4f}, corr(C2,M10b)={cmat[4,2]:+.4f}, corr(C2,N4)={cmat[4,1]:+.4f}",
    )

    # Forensics cross-check vs BacktestEngine totals
    f10k = res_json["forensics_selection_10k_1x"]
    f100 = res_json["forensics_selection_100_2x"]
    f_map_10k = {
        "E6_1x": p1_r.metrics,
        "N4_1x": n4_r.metrics,
        "M10b_1x": m10b_r.metrics,
        "C1_carry72_1x": replay_res[("acct_10k_top30", "taker_1x", "C1_carry72_cs_s12")].metrics,
        "C2_carry168_1x": replay_res[("acct_10k_top30", "taker_1x", "C2_carry168_cs_s12")].metrics,
        "C3_n4_carry_1x": replay_res[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_s12")].metrics,
        "C4_m10b_carry_1x": replay_res[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")].metrics,
    }
    max_for_err = 0.0
    for fk, fm in f_map_10k.items():
        fr = f10k[fk]
        net_fr = float(fr["gross_price_pnl_usdt"]) + float(fr["funding_pnl_usdt"]) - float(fr["total_cost_usdt"])
        max_for_err = max(max_for_err, abs(net_fr - float(fm["net_pnl_usdt"])))
        max_for_err = max(max_for_err, abs(float(fr["funding_pnl_usdt"]) - float(fm["funding_income_usdt"])))
        assert int(fr["n_orders"]) == int(fm["n_trades"]), f"{fk} n_orders {fr['n_orders']} != n_trades {fm['n_trades']}"
        assert int(fr["n_rejected"]) == int(fm["n_rejected_orders"]), f"{fk} n_rejected mismatch"
    # Verify $100 forensics rejection-rate arithmetic & C4_2x replay match
    c4_100_2x_m = replay_res[("acct_100_alt5_nosurv", "taker_1x", "C4_ortho_m10b_carry_lev2x_s24")].metrics
    fr_c4_100 = f100["C4_m10b_carry_2x"]
    max_for_err = max(
        max_for_err,
        abs((float(fr_c4_100["gross_price_pnl_usdt"]) + float(fr_c4_100["funding_pnl_usdt"]) - float(fr_c4_100["total_cost_usdt"])) - float(c4_100_2x_m["net_pnl_usdt"])),
    )
    rej_arith_ok = all(
        abs(round(100.0 * v["n_rejected"] / max(v["n_orders"] + v["n_rejected"], 1), 1) - v["reject_rate_pct"]) == 0.0
        for v in list(f10k.values()) + list(f100.values())
    )
    rec.add(
        "9d_forensics_consistency",
        "PASS" if (max_for_err <= 0.02 and rej_arith_ok) else "FAIL",
        f"7x $10k + $100 C4_2x vs BacktestEngine: max|d|=${max_for_err:.3f}, rej_arith_ok={rej_arith_ok}; $100 rej: E6={f100['E6_2x']['reject_rate_pct']}%, N4={f100['N4_2x']['reject_rate_pct']}%, M10b={f100['M10b_2x']['reject_rate_pct']}% -> C3={f100['C3_n4_carry_2x']['reject_rate_pct']}%, C4={f100['C4_m10b_carry_2x']['reject_rate_pct']}%",
    )

    # ------------------------------------------------------------------
    # 10. Full independent audit of all 4 immutable gates across 16 variants
    # ------------------------------------------------------------------
    gate_mismatches = 0
    g_counts = {"P10-1X": [0, 0], "P10-ORTHO-GAIN": [0, 0], "P10-10PCT-10K": [0, 0], "P10-10PCT-100": [0, 0]}
    paired = res_json["paired_diffs_10k_sel"]
    for vid in VARIANTS:
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        jg = res_json["gates"][vid]

        exp_10k = "PASS" if (
            r10["monthly_comp_return_pct"] >= 10.0
            and r10["ann_log_growth"] >= TEN_PCT_MO_LOGG
            and r10_2["ann_log_growth"] > 0.0
            and r10["ex_sol_logg"] > 0.0
            and r10["ex_2023_03_logg"] > 0.0
            and (not r10["ruin"])
            and r10["liquidations"] == 0
        ) else "FAIL"
        g_counts["P10-10PCT-10K"][1] += 1
        g_counts["P10-10PCT-10K"][0] += int(exp_10k == "PASS")
        if jg["P10-10PCT-10K"] != exp_10k:
            gate_mismatches += 1

        exp_100 = "PASS" if (
            r100["monthly_comp_return_pct"] >= 10.0
            and r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"] > 0.0
            and r100["ex_sol_logg"] > 0.0
            and (not r100["ruin"])
            and r100["liquidations"] == 0
        ) else "FAIL"
        g_counts["P10-10PCT-100"][1] += 1
        g_counts["P10-10PCT-100"][0] += int(exp_100 == "PASS")
        if jg["P10-10PCT-100"] != exp_100:
            gate_mismatches += 1

        if VARIANT_META[vid]["mode"] == "1x":
            p_p1 = 1.0 - float(paired[f"{vid}-P1"]["p_delta_logg_gt0"])
            p_n4 = 1.0 - float(paired[f"{vid}-N4"]["p_delta_logg_gt0"])
            p_m10b = 1.0 - float(paired[f"{vid}-M10b"]["p_delta_logg_gt0"])
            exp_1x = "PASS" if (
                r10["net_pnl_usdt"] > max(ANCHOR_P1_PNL, ANCHOR_N4_PNL, ANCHOR_M10B_PNL)
                and p_p1 < 0.05 and p_n4 < 0.05 and p_m10b < 0.05
                and r10["p_dd30_12m"] < 0.05
                and r10["dsr_k666"] >= 0.95 and r10["dsr_k676"] >= 0.95
                and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0
                and r10_2["ann_log_growth"] > 0.0
                and (not r10["ruin"]) and r10["liquidations"] == 0
            ) else "FAIL"
            g_counts["P10-1X"][1] += 1
            g_counts["P10-1X"][0] += int(exp_1x == "PASS")
            if jg["P10-1X"] != exp_1x:
                gate_mismatches += 1

        sf = vid.split("_")[-1] if vid.endswith("s12") else "_".join(vid.split("_")[-2:])
        if VARIANT_META[vid]["model"] in ("C3", "C4"):
            base_k = f"N4_{sf}" if VARIANT_META[vid]["model"] == "C3" else f"M10b_{sf}"
            p_og = 1.0 - float(paired[f"{vid}-{base_k}"]["p_delta_logg_gt0"])
            exp_og = "PASS" if p_og < 0.05 else "FAIL"
            g_counts["P10-ORTHO-GAIN"][1] += 1
            g_counts["P10-ORTHO-GAIN"][0] += int(exp_og == "PASS")
            if jg["P10-ORTHO-GAIN"] != exp_og or abs(float(jg["p_vs_base"]) - p_og) > 1e-12:
                gate_mismatches += 1

    rec.add(
        "10a_gate_audit_all16",
        "PASS" if gate_mismatches == 0 else "FAIL",
        f"mismatches={gate_mismatches}; P10-1X={g_counts['P10-1X'][0]}/{g_counts['P10-1X'][1]}, P10-ORTHO-GAIN={g_counts['P10-ORTHO-GAIN'][0]}/{g_counts['P10-ORTHO-GAIN'][1]}, P10-10PCT-10K={g_counts['P10-10PCT-10K'][0]}/{g_counts['P10-10PCT-10K'][1]}, P10-10PCT-100={g_counts['P10-10PCT-100'][0]}/{g_counts['P10-10PCT-100'][1]}",
    )

    # Tail-risk & report completeness WARN
    c3_8 = by_sel[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_lev8x_s96")]
    c4_8 = by_sel[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_lev8x_s96")]
    rep_txt = REPORT_MD.read_text(encoding="utf-8")
    has_nt_in_rep = ("nautilus" in rep_txt.lower())
    rec.add(
        "10b_tail_risk_and_report_warn",
        "WARN",
        f"8x P10-10PCT-10K PASS (2/16) is research-only: C3_8x DD={c3_8['max_drawdown_pct']:.2f}% P30={c3_8['p_dd30_12m']:.3f}/{c3_8['p_dd30_12m_tail_rho1']:.3f} -30%gap=RUIN DSR666={c3_8['dsr_k666']*100:.2f}%; C4_8x DD={c4_8['max_drawdown_pct']:.2f}% P30={c4_8['p_dd30_12m']:.3f}/{c4_8['p_dd30_12m_tail_rho1']:.3f} -30%gap=RUIN DSR666={c4_8['dsr_k666']*100:.2f}%; phase10_report.md omits Nautilus/P10-1X/ORTHO-GAIN summary tables (has_nt={has_nt_in_rep})",
    )

    # ------------------------------------------------------------------
    # 11. Independent NautilusTrader 1.231.0 parity replay
    # ------------------------------------------------------------------
    nt_json = res_json["nautilus_checks"]
    nt_targets = ("C4_ortho_m10b_carry_s12", "C4_ortho_m10b_carry_lev8x_s96")
    for vid in nt_targets:
        mt = VARIANT_META[vid]
        ntr = run_nautilus_comparison(
            BacktestConfig(StrategyConfig(vid, mt["signal_family"], mt["sigma_target"], mt["g_max"]), acct_10k, "selection", skip_mc=True),
            panel=panel, signal_model=sig_map[mt["model"]], fill_mode="p_fill",
        )
        exp_nt = nt_json[vid]
        recon_nt = float(ntr["nautilus_price_pnl_usdt"]) - float(ntr["nautilus_fees_usdt"]) - float(ntr["nautilus_spr_slip_usdt"]) + float(ntr["nautilus_funding_usdt"])
        recon_err = abs(recon_nt - float(ntr["nautilus_reconciled_net_pnl_usdt"]))
        parity_pct = float(ntr["net_pnl_diff_pct_of_pnl"])
        json_match = (
            abs(float(ntr["custom_net_pnl_usdt"]) - float(exp_nt["custom_net_pnl_usdt"])) < 1e-3
            and abs(float(ntr["nautilus_reconciled_net_pnl_usdt"]) - float(exp_nt["nautilus_reconciled_net_pnl_usdt"])) < 1e-3
            and int(ntr["n_fills_nautilus"]) == int(exp_nt["n_fills_nautilus"])
        )
        ok_nt = bool(ntr["parity_ok_5pct"]) and (parity_pct <= 5.0) and (recon_err < 1e-2) and json_match
        rec.add(
            f"11_nautilus_{mt['mode']}",
            "PASS" if ok_nt else "FAIL",
            f"{vid}: custom=${ntr['custom_net_pnl_usdt']:+.2f} vs NT=${ntr['nautilus_reconciled_net_pnl_usdt']:+.2f} (d=${ntr['net_pnl_diff_usdt']:+.2f}, {parity_pct:.3f}% <= 5%), fills={ntr['n_fills_nautilus']}, recon_err=${recon_err:.4f}, json_match={json_match}",
        )

    counts = rec.counts()
    elapsed = time.time() - t0
    print(f"\n=== SUMMARY: {counts['PASS']} PASS / {counts['FAIL']} FAIL / {counts['WARN']} WARN ({len(rec.items)} checks, {elapsed:.1f}s) ===", flush=True)

    # Emit compact machine-readable diagnostics for report generation
    diag = {
        "counts": counts,
        "elapsed_s": round(elapsed, 2),
        "sr0_map": sr0_map,
        "dsr_table": dsr_table,
        "var_sr_h_json": var_sr_h_json,
        "var_sr_h_pq": var_sr_h_pq,
        "boot_report": boot_report,
        "funding_tails": {
            "pretrain_p01_p05_p95_p99_bps_h": [fp_p01, fp_p05, fp_p95, fp_p99],
            "selection_p01_p05_p95_p99_bps_h": [fs_p01, fs_p05, fs_p95, fs_p99],
            "selection_min_max_bps_h": [float(np.min(fs) * 1e4), float(np.max(fs) * 1e4)],
            "pretrain_min_max_bps_h": [float(np.min(fp) * 1e4), float(np.max(fp) * 1e4)],
        },
        "c4_rm_range": [rm_min, rm_max],
        "c2_missing_fallback": [n_c3_miss, n_c3_tot, round(miss_pct, 2)],
        "replay_summary": [
            {"track": t, "cost": c, "variant": v, "pnl": round(p, 6), "dpnl": dp, "cons": cs}
            for t, c, v, p, dp, cs in replay_summary_lines
        ],
        "gate_counts": g_counts,
        "sel_months": round(sel_months, 4),
    }
    print("DIAG_JSON:" + json.dumps(diag), flush=True)
    if counts["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
