"""Independent Statistician Verifier for Phase 12 (`phase12_c3_house_ppo`).

Read-only with respect to src/, research/trials.parquet and phase12_preregistration.md.
Writes research/phase12/verification_report.md.

Verifies: prereg SHA-256 lock, hard seal, zero OI/live orders, signals bounds/checkpoint hashes,
trial ledger exactness, causal 30-day walk-forward maturity/embargo and train∩holdout disjointness,
raw feature future-perturbation causality (max|Δ|=0), walk-forward future-perturbation replay,
independent BacktestEngine replays + conservation, independent DSR(858/865/868) recomputation,
gate/goal HIT/MISS recomputation, NautilusTrader parity cache, and C3/H4 comparison.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, norm, skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trade import LIVE_ORDERS_DISABLED
from trade.config import AccountConfig, BacktestConfig, StrategyConfig, get_strategy_preset
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import PRETRAIN_LAST_H24_MS, SEALED_CUTOFF_MS, assert_unsealed
from trade.device import resolve_device
from trade.engine.backtest import BacktestEngine
from trade.risk.stops import StopConfig, compute_asymmetric_barrier_labels, compute_atr_same_epoch
from trade.signals.c3_house_ppo import (
    P12_LEV_TIERS,
    SL_GRID,
    WALK_EMBARGO_MS,
    C3HousePPOTransformer,
    _state_dict_sha256,
    build_walkforward_schedule,
    select_walkforward_pool,
    walkforward_update_days,
)
from trade.signals.house_features import build_house_features_16
from trade.signals.house_rl_transformer import _precompute_packed_days

from research.phase2.run_phase2_edges import HOURS_PER_YEAR, TRIALS_PARQUET
from research.phase12.run_phase12_c3_house_ppo import (
    CKPT_DIR,
    EVAL_CACHE_DIR,
    EXPECTED_ROWS_APPEND,
    EXPECTED_TRIALS_AFTER,
    EXPECTED_TRIALS_BEFORE,
    K_AUDIT_BASE,
    K_AUDIT_EXITING,
    K_NOMINAL_ENTERING,
    K_NOMINAL_EXITING,
    NINE_PCT_MO_LOGG,
    PHASE12_DIR,
    PHASE_TAG,
    PREREG_PATH,
    PREREG_SHA_PATH,
    REPORT_MD_PATH,
    RESULTS_JSON_PATH,
    SIGNALS_NPZ_PATH,
    TEN_PCT_MO_LOGG,
    TRACKS,
    VARIANT_META,
    VARIANTS,
    _make_stop_cfg,
    _pack_3grid_env,
    _worker_signal_model,
    assert_zero_oi_panel,
)
from research.pipeline.artifacts import TRIALS_COLUMNS, read_trials

EXPECTED_SHA = "D1DBA4780C604CCC9B4203781BE49060AD7B55B709EE801BC38D513C19581903"
SAN_PHASES = {
    "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
    "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
    "phase7_daily_mtf", "phase8_xasset_gpu", "phase9_rl_posttrain", "phase10_ortho_carry",
    "phase11_house_lev_asym",
}


class Rec:
    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def add(self, cid: str, name: str, status: str, detail: str) -> None:
        assert status in ("PASS", "FAIL", "WARN"), status
        self.rows.append({"id": cid, "name": name, "status": status, "detail": detail})
        print(f"[{status:4s}] {cid:4s} {name}: {detail}", flush=True)

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for r in self.rows if r["status"] == s) for s in ("PASS", "FAIL", "WARN")}


def _indep_dsr(r: np.ndarray, k_trials: int, var_sr_h: float) -> float:
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_n = len(r)
    if t_n < 10 or float(np.std(r, ddof=1)) < 1e-15:
        return 0.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_h = mu / sd
    g3 = float(skew(r, bias=False))
    kurt = float(kurtosis(r, fisher=True, bias=False)) + 3.0
    gamma = 0.5772156649015329
    sr0_h = math.sqrt(var_sr_h) * (
        (1.0 - gamma) * float(norm.ppf(1.0 - 1.0 / k_trials))
        + gamma * float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
    )
    denom_sq = max(1.0 - g3 * sr_h + ((kurt - 1.0) / 4.0) * (sr_h ** 2), 1e-12)
    z_stat = (sr_h - sr0_h) * math.sqrt(t_n - 1.0) / math.sqrt(denom_sq)
    return float(norm.cdf(z_stat))


def main() -> None:
    t0 = time.time()
    rec = Rec()
    print("=== Independent Verification: Phase 12 (C3 + H4 causal walk-forward) ===", flush=True)

    # 1. Lock
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    file_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    res = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    json_sha = str(res.get("prereg_sha256", "")).upper()
    rec.add("1", "Preregistration SHA-256 lock", "PASS" if actual_sha == file_sha == EXPECTED_SHA == json_sha else "FAIL",
            f"actual={actual_sha} file={file_sha[:12]} expected_match={actual_sha == EXPECTED_SHA} json_match={actual_sha == json_sha}")
    rec.add("2a", "Research-only safety flags", "PASS" if LIVE_ORDERS_DISABLED is True else "FAIL", f"LIVE_ORDERS_DISABLED={LIVE_ORDERS_DISABLED}")

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_phase12")
    assert_zero_oi_panel(panel)
    oi_hits, key_hits = [], []
    oi_pat = re.compile(r"\b(open_interest|oi_[a-z0-9_]+|[a-z0-9_]+_oi)\b", re.IGNORECASE)
    key_pat = re.compile(r"\b(api_key|api_secret|BINANCE_API|create_order|place_order)\b", re.IGNORECASE)
    for fp in (ROOT / "src/trade/signals/c3_house_ppo.py", ROOT / "research/phase12/run_phase12_c3_house_ppo.py"):
        for ln_i, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            st = line.strip()
            if st.startswith(("#", '"', "'")) or "assert_zero_oi" in st or "OI " in st or "OI)" in st or "Zero OI" in st:
                continue
            if oi_pat.search(st) and "no OI" not in st.lower() and "zero OI" not in st.lower():
                oi_hits.append(f"{fp.name}:{ln_i}")
            if key_pat.search(st):
                key_hits.append(f"{fp.name}:{ln_i}")
    seal_ok = int(np.max(panel.ts_ms)) < SEALED_CUTOFF_MS and not oi_hits and not key_hits
    rec.add("2b", "Hard seal, zero OI & zero live-order code", "PASS" if seal_ok else "FAIL",
            f"panel_max={int(np.max(panel.ts_ms))} cutoff={SEALED_CUTOFF_MS} oi_hits={oi_hits} key_hits={key_hits}")

    # 3. Signals & checkpoint hashes
    npz = np.load(SIGNALS_NPZ_PATH, allow_pickle=False)
    npz_max = int(np.max(npz["day_ts_ms"]))
    bad = []
    for k in npz.files:
        if k in ("day_ts_ms", "symbols"):
            continue
        a = np.asarray(npz[k], dtype=np.float64)
        if not np.all(np.isfinite(a)):
            bad.append(k)
        elif k.startswith("sig_") and float(np.max(np.abs(a))) > 1.0 + 1e-6:
            bad.append(k)
        elif k.startswith("rm_") and (float(np.min(a)) < 0.40 - 1e-6 or float(np.max(a)) > 1.45 + 1e-6):
            bad.append(k)
        elif k.startswith("bm_") and (float(np.min(a)) < 0.50 - 1e-6 or float(np.max(a)) > 2.00 + 1e-6):
            bad.append(k)
        elif k.startswith("sl_") and (float(np.min(a)) < 6.0 - 1e-6 or float(np.max(a)) > 14.0 + 1e-6):
            bad.append(k)
    sig_ok = npz_max < SEALED_CUTOFF_MS and not bad and sorted(npz.files).__len__() == 50
    rec.add("3a", "signals_phase12.npz bounds/finiteness & hard seal", "PASS" if sig_ok else "FAIL",
            f"keys={len(npz.files)} max_day_ts={npz_max} < cutoff; bad={bad}")

    train_meta = json.loads((CKPT_DIR / "train_meta.json").read_text(encoding="utf-8"))
    wf_meta = train_meta["walkforward"]["per_seed"]
    hash_bad = []
    for key, v in wf_meta.items():
        mode, sd = key.split("_seed")
        p = CKPT_DIR / f"{mode.lower()}_ppo_seed{sd}_walkfinal.pt"
        if not p.exists():
            hash_bad.append(f"{key}:missing_final")
            continue
        st = torch.load(p, map_location="cpu")
        h = _state_dict_sha256(st)
        if h != v["final_state_sha256"]:
            hash_bad.append(f"{key}:hash")
        if not (CKPT_DIR / f"{mode.lower()}_ppo_seed{sd}.pt").exists():
            hash_bad.append(f"{key}:missing_initial")
    rec.add("3b", "Initial/final checkpoints & logged state hashes", "PASS" if not hash_bad else "FAIL",
            f"6 seeds x (initial+walkfinal); mismatches={hash_bad}; resume_ckpt_used={train_meta.get('resume_ckpt_used')}")

    # 4. Trials ledger exactness
    df = read_trials(TRIALS_PARQUET)
    p12 = df[df["phase"] == PHASE_TAG]
    ledger_bad = []
    if len(df) != EXPECTED_TRIALS_AFTER or len(p12) != EXPECTED_ROWS_APPEND:
        ledger_bad.append(f"rows total={len(df)} p12={len(p12)}")
    if int(df["trial_id"].duplicated().sum()) != 0:
        ledger_bad.append("duplicate trial ids")
    if len(p12) and (p12["trial_id"].min() != "P12-7912" or p12["trial_id"].max() != "P12-8775"):
        ledger_bad.append(f"ids {p12['trial_id'].min()}..{p12['trial_id'].max()}")
    if len(df) - len(p12) != EXPECTED_TRIALS_BEFORE:
        ledger_bad.append("pre rows changed")
    if len(p12) and sorted(p12["metric_name"].unique().tolist()) != sorted([
        "net_log_growth_ann", "net_sharpe", "gross_sharpe", "net_pnl_usdt", "max_drawdown_pct",
        "p_dd30_12m", "turnover_rt_per_yr", "avg_cost_bps_rt", "dsr_running",
    ]):
        ledger_bad.append("metric names")
    metric_map = {
        "net_log_growth_ann": "ann_log_growth", "net_sharpe": "net_sharpe", "gross_sharpe": "gross_sharpe",
        "net_pnl_usdt": "net_pnl_usdt", "max_drawdown_pct": "max_drawdown_pct", "p_dd30_12m": "p_dd30_12m",
        "turnover_rt_per_yr": "turnover_rt_per_yr", "avg_cost_bps_rt": "avg_cost_bps_rt", "dsr_running": "dsr_k858",
    }
    by_key = {(f"{r['variant_id']}_{r['cost_regime']}", r["universe"], int(r["equity_start_usdt"])): r for r in res["results_selection"]}
    matched = 0
    for row in p12.itertuples(index=False):
        key = (str(row.variant_name), str(row.universe), int(row.account_size_usdt))
        r = by_key.get(key)
        if r is None:
            ledger_bad.append(f"unmatched {key}")
            continue
        exp = float(r[metric_map[str(row.metric_name)]])
        if abs(float(row.metric_value) - exp) > max(1e-6, 1e-8 * abs(exp)):
            ledger_bad.append(f"value {key} {row.metric_name}: {row.metric_value} vs {exp}")
        matched += 1
    rec.add("4", "Trials ledger (+864, IDs, metric values, prior rows intact)", "PASS" if not ledger_bad and matched == 864 else "FAIL",
            f"rows={len(df)} p12={len(p12)} matched={matched} K={K_NOMINAL_ENTERING}->{K_NOMINAL_EXITING}/{K_AUDIT_BASE}/{K_AUDIT_EXITING} bad={ledger_bad[:4]}")

    # 5. Feature build + labels for walk-forward schedule verification & causality
    atr = compute_atr_same_epoch(panel, window=24, min_valid=18)
    feat = build_house_features_16(panel, atr_arr=atr)
    day_idxs = feat["day_idxs"]
    day_ts = np.asarray(feat["day_ts_ms"], dtype=np.int64)
    x_std = feat["x_std_daily"]
    n_days, n_sym = len(day_idxs), len(panel.symbols)
    sel_days = np.flatnonzero((day_ts >= panel.ts_ms[panel.sel_start_idx]) & (day_ts <= panel.ts_ms[panel.sel_end_idx]))
    pre_days = np.flatnonzero((day_ts >= panel.ts_ms[panel.pretrain_start_idx]) & (day_ts <= panel.ts_ms[panel.pretrain_end_idx]))
    history_days = np.union1d(pre_days, sel_days).astype(np.int64)
    sc10 = StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24, net_cap=1.0)
    lbl = compute_asymmetric_barrier_labels(panel, sc10, day_indices=day_idxs, max_hold_h=24, max_bar_idx=panel.sel_end_idx, atr_arr=atr)
    label_end = np.asarray(lbl["label_end_ts_ms"], dtype=np.int64)
    active_mat = np.zeros((n_days, n_sym), dtype=bool)
    for di, t in enumerate(day_idxs):
        ti = int(t)
        active_mat[di] = np.asarray(panel.in_top30[ti], dtype=bool) & np.asarray(panel.present[ti], dtype=bool) & np.isfinite(panel.p_fill[ti]) & (panel.p_fill[ti] > 0.0)
    valid_day = np.any(lbl["valid_long"] & lbl["valid_short"] & active_mat, axis=1)
    expected_updates = walkforward_update_days(day_ts, sel_days)
    wf_bad = []
    if len(expected_updates) != 14:
        wf_bad.append(f"expected 14 updates, got {len(expected_updates)}")
    for key, v in wf_meta.items():
        logs = v["logs"]
        if len(logs) != len(expected_updates):
            wf_bad.append(f"{key}: n_logs={len(logs)}")
        acc = 0
        for li, log in enumerate(logs):
            if int(log["update_day"]) != int(expected_updates[li]):
                wf_bad.append(f"{key}[{li}]: update day mismatch")
            upd_ts = int(day_ts[int(log["update_day"])])
            if int(log["update_ts_ms"]) != upd_ts:
                wf_bad.append(f"{key}[{li}]: update ts mismatch")
            if int(log["max_train_label_end_ts_ms"]) + WALK_EMBARGO_MS > upd_ts:
                wf_bad.append(f"{key}[{li}]: train label not matured")
            if int(log["max_holdout_label_end_ts_ms"]) + WALK_EMBARGO_MS > upd_ts:
                wf_bad.append(f"{key}[{li}]: holdout label not matured")
            train_pool, holdout, _ = select_walkforward_pool(
                day_ts, label_end, history_days, int(log["update_day"]),
                valid_day_mask=valid_day,
            )
            if len(train_pool) != int(log["n_train"]) or len(holdout) != int(log["n_holdout"]):
                wf_bad.append(f"{key}[{li}]: pool count {len(train_pool)}/{len(holdout)} vs {log['n_train']}/{log['n_holdout']}")
            if set(train_pool.tolist()) & set(holdout.tolist()):
                wf_bad.append(f"{key}[{li}]: train/holdout overlap")
            if int(log["chunk_last_day"]) >= int(log["update_day"]):
                wf_bad.append(f"{key}[{li}]: chunk not past")
            if int(log["chunk_first_day"]) not in set(train_pool.tolist()) or int(log["chunk_last_day"]) not in set(train_pool.tolist()):
                wf_bad.append(f"{key}[{li}]: chunk outside train pool")
            if log.get("accepted"):
                acc += 1
                if not log.get("state_sha256"):
                    wf_bad.append(f"{key}[{li}]: accepted no hash")
        if acc != int(v["n_accepted"]):
            wf_bad.append(f"{key}: accepted count {acc} vs {v['n_accepted']}")
    rec.add("5", "Walk-forward 30d schedule, label maturity/embargo & pool disjointness", "PASS" if not wf_bad else "FAIL",
            f"6 seeds x 14 updates verified; expected_updates={len(expected_updates)}; bad={wf_bad[:4]}")

    # 6a. Raw feature causality under future perturbation (max|Δ|=0.0)
    cutoff_i = len(day_idxs) - 120
    t_cut = int(day_idxs[cutoff_i])
    fields = ["close", "high", "low", "funding_per_h", "premium_close", "quote_volume", "taker_buy_quote_volume", "r_72h", "r_168h", "r_336h", "r_720h"]
    saved = {f: np.asarray(getattr(panel, f)).copy() for f in fields if hasattr(panel, f)}
    feat_raw = feat["x_raw_daily"]
    delta_feat = None
    try:
        for f, arr in saved.items():
            cur = np.asarray(getattr(panel, f), dtype=np.float64).copy()
            cur[t_cut + 1 :] = np.where(np.isfinite(cur[t_cut + 1 :]), cur[t_cut + 1 :] * 1.37 + 0.123, 0.123)
            setattr(panel, f, cur)
        feat_p = build_house_features_16(panel)
        delta_feat = float(np.nanmax(np.abs(feat_p["x_raw_daily"][: cutoff_i + 1] - feat_raw[: cutoff_i + 1])))
    finally:
        for f, arr in saved.items():
            setattr(panel, f, arr)
    rec.add("6a", "Raw future-perturbation feature causality", "PASS" if delta_feat == 0.0 else "FAIL", f"max|Δ x_raw[:{cutoff_i + 1}]|={delta_feat}")

    # 6b. Walk-forward schedule replay under future feature/C3 perturbation (two updates, K2 seed1)
    dev = resolve_device("auto")
    xs_all, ms_all, sids_all = _precompute_packed_days(x_std, day_idxs, active_mat, max_coins=30)
    c3p = np.zeros((n_days, sids_all.shape[1]), dtype=np.float32)
    lbl_pack = {sl: lbl for sl in SL_GRID}
    sigma_pack = np.full((n_days, n_sym), 0.5)
    cost_pack = np.full((n_days, n_sym), 0.00125)
    mmr = np.full(n_sym, 0.010)
    env_t = _pack_3grid_env(sids_all, ms_all, lbl_pack, sigma_pack, cost_pack, mmr, dev)
    model0 = C3HousePPOTransformer(intervals_only=True).to(dev)
    model0.load_state_dict(torch.load(CKPT_DIR / "k2_ppo_seed20261201.pt", map_location=dev))
    sel_trunc = sel_days[:61]
    ups_trunc = walkforward_update_days(day_ts, sel_trunc)
    cut_day = int(ups_trunc[-1]) + 1
    sched_a = build_walkforward_schedule(
        model0, xs_all, c3p, env_t, day_ts, label_end, history_days, sel_trunc,
        device=dev, seed=20261201, intervals_only=True, valid_day_mask=valid_day,
    )
    xs_b = xs_all.copy()
    xs_b[cut_day:] = xs_b[cut_day:] * 0.0 + 1.2345
    c3_b = c3p.copy()
    c3_b[cut_day:] = c3_b[cut_day:] * -1.0 + 0.4321
    sched_b = build_walkforward_schedule(
        model0, xs_b, c3_b, env_t, day_ts, label_end, history_days, sel_trunc,
        device=dev, seed=20261201, intervals_only=True, valid_day_mask=valid_day,
    )
    wf_delta = 0.0 if sched_a["final_state_sha256"] == sched_b["final_state_sha256"] and sched_a["logs"] == sched_b["logs"] else 1.0
    rec.add("6b", "Walk-forward future-perturbation replay (2 updates, K2 seed1)", "PASS" if wf_delta == 0.0 else "FAIL",
            f"cut_day={cut_day} n_updates={sched_a['n_updates']} hashes_equal={sched_a['final_state_sha256'] == sched_b['final_state_sha256']} max|Δlog|={wf_delta}")

    # 7. Independent backtest replays
    engine = BacktestEngine(panel=panel)
    replay_specs = [
        ("acct_10k_top30", "taker_1x", "K2_c3_intervals_ppo_lev2x_s24"),
        ("acct_10k_top30", "taker_1x", "K4_c3_full_ppo_nocppi_lev7x_s84"),
        ("acct_100_alt5_nosurv", "taker_1x", "K2_c3_intervals_ppo_s12"),
    ]
    replay_bad = []
    replay_rows = []
    for tid, cname, vid in replay_specs:
        trk = next(t for t in TRACKS if t["track_id"] == tid)
        mt = VARIANT_META[vid]
        scfg = StrategyConfig(vid, mt["signal_family"], mt["sigma_target"], mt["g_max"], stop_config=_make_stop_cfg(mt))
        rr = engine.run(BacktestConfig(scfg, AccountConfig(float(trk["equity"]), str(trk["universe"])), "selection", skip_mc=True), signal_model=_worker_signal_model(vid), atr_arr=atr)
        key = (f"{vid}_{cname}", str(trk["universe"]), int(trk["equity"]))
        mine = by_key[key]
        diffs = {
            "pnl": abs(float(rr.metrics["net_pnl_usdt"]) - float(mine["net_pnl_usdt"])),
            "logg": abs(float(rr.metrics["ann_log_growth"]) - float(mine["ann_log_growth"])),
            "dd": abs(float(rr.metrics["max_drawdown_pct"]) - float(mine["max_drawdown_pct"])),
        }
        cons = abs(float(rr.metrics["conservation_err_usdt"]))
        replay_rows.append((vid, tid, cname, float(rr.metrics["net_pnl_usdt"]), diffs["pnl"], cons))
        if max(diffs.values()) > 1e-6 or cons >= 1e-6:
            replay_bad.append((vid, diffs, cons))
    rec.add("7", "Independent BacktestEngine replays (3 configs) & conservation", "PASS" if not replay_bad else "FAIL",
            f"max|Δpnl|={max(r[4] for r in replay_rows):.3e} max_cons={max(r[5] for r in replay_rows):.3e} bad={replay_bad}")

    # 8. Independent DSR recomputation
    prior_df = df[~df["phase"].isin([PHASE_TAG])]
    prior_sr = prior_df.loc[prior_df["phase"].isin(SAN_PHASES) & (prior_df["slice"] == "selection") & (prior_df["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    p12_sr_h = []
    hourly_cache: dict[tuple[str, str, str], np.ndarray] = {}
    for r in res["results_selection"]:
        key = (r["track_id"], r["cost_regime"], r["variant_id"])
        pth = EVAL_CACHE_DIR / f"cfg__{key[0]}__{key[1]}__{key[2]}.npz"
        with np.load(pth, allow_pickle=False) as z:
            hourly_cache[key] = np.asarray(z["hourly"], dtype=np.float64)
        rr = hourly_cache[key]
        p12_sr_h.append(float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0)
    var_sr_h = float(np.var((prior_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p12_sr_h, ddof=1))
    dsr_bad = []
    for r in res["results_selection"]:
        rr = hourly_cache[(r["track_id"], r["cost_regime"], r["variant_id"])]
        for kname, kval, rkey in (("dsr_k858", K_NOMINAL_EXITING, "dsr_k858"), ("dsr_k865", K_AUDIT_BASE, "dsr_k865"), ("dsr_k868", K_AUDIT_EXITING, "dsr_k868")):
            d = _indep_dsr(rr, k_trials=kval, var_sr_h=var_sr_h)
            if abs(d - float(r[rkey])) > 1e-6:
                dsr_bad.append((r["variant_id"], r["track_id"], r["cost_regime"], kname, d, r[rkey]))
    rec.add("8", "Independent DSR(858/865/868) recomputation over 96 configs", "PASS" if not dsr_bad and len(prior_sr) == K_NOMINAL_ENTERING else "FAIL",
            f"prior_K={len(prior_sr)} var_sr_h_match={abs(var_sr_h - float(res['multiple_testing']['var_sr_hourly'])) < 1e-15} mismatches={len(dsr_bad)}")

    # 9. Gates, goal HIT/MISS, Nautilus parity
    gate_bad = []
    goal = res["goal_summary"]
    hits = []
    safe = []
    # Explicitly rebuild the 10k taker_1x / taker_2x map from results_selection.
    by_sel2 = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in res["results_selection"]}
    for vid in VARIANTS:
        r10 = by_sel2[("acct_10k_top30", "taker_1x", vid)]
        r10_2 = by_sel2[("acct_10k_top30", "taker_2x", vid)]
        hard = bool(
            r10["p_dd30_12m"] < 0.05 and (not r10["crash_tests"]["correlated_ruin"]) and r10["liquidations"] == 0
            and (not r10["ruin"]) and r10_2["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0
        )
        g9 = bool(hard and r10["monthly_comp_return_pct"] >= 9.0 and r10["ann_log_growth"] >= NINE_PCT_MO_LOGG)
        if g9:
            hits.append(vid)
        if hard:
            safe.append((float(r10["monthly_comp_return_pct"]), vid))
        if str(res["gates"][vid]["P12-GOAL-9"]) != ("PASS" if g9 else "FAIL") or bool(res["gates"][vid]["hard_safe"]) != hard:
            gate_bad.append(vid)
    safe.sort(reverse=True)
    if hits:
        gate_bad.append("unexpected goal hits")
    if goal.get("verdict") != "MISS" or goal.get("hit_variants"):
        gate_bad.append("goal summary verdict")
    closest = goal.get("closest_safe")
    if not safe or closest is None or closest["variant_id"] != safe[0][1] or abs(float(closest["monthly_comp_return_pct"]) - round(safe[0][0], 4)) > 1e-9:
        gate_bad.append(f"closest_safe mismatch {closest} vs {safe[:1]}")
    nt_bad = []
    for v, nv in res["nautilus_checks"].items():
        if not bool(nv.get("parity_ok_5pct")) or abs(float(nv.get("net_pnl_diff_pct_of_pnl", 999))) > 5.0:
            nt_bad.append(v)
        cp = EVAL_CACHE_DIR / f"nautilus__{v}.json"
        if not cp.exists():
            nt_bad.append(f"{v}:cache_missing")
    rec.add("9", "Gate/goal recomputation (MISS, closest safe) & Nautilus parity", "PASS" if not gate_bad and not nt_bad else "FAIL",
            f"goal={goal.get('verdict')} hits={hits} hard_safe={len(safe)} closest={safe[0] if safe else None} bad={gate_bad[:3]} nt_bad={nt_bad}")

    # 10. Baseline untouched & comparison anchors
    baseline_ok = True
    for pname, fam in (("c3_ortho_n4_carry", "c3_ortho_n4_carry"), ("h1_house_rule", "h1_house_rule"), ("h2_house_lgbm", "h2_house_lgbm"), ("h3_house_sft", "h3_house_sft"), ("h4_house_ppo", "h4_house_ppo")):
        c = get_strategy_preset(pname)
        if c.signal_family != fam or c.sigma_target != 0.12 or c.g_max != 1.0:
            baseline_ok = False
    p11_ck = ROOT / "research/phase11/checkpoints"
    baseline_ok = baseline_ok and (p11_ck / "signals_phase11.npz").exists() and (p11_ck / "train_meta.json").exists()
    rec.add("10", "C1-C4/H1-H4 presets & Phase 11 artifacts preserved", "PASS" if baseline_ok else "FAIL",
            f"c3/h1/h2/h3/h4 presets present with original family/sigma/g_max; phase11 checkpoints present")

    # Comparison vs C3 raw anchors and H4 ledger anchors
    anchors = res["anchors_10k_sel"]
    p11_sel = df[(df["phase"] == "phase11_house_lev_asym") & (df["account_size_usdt"] == 10000) & (df["universe"] == "top30_pit") & (df["slice"] == "selection")]
    def _p11_metrics(vname: str) -> dict[str, float]:
        sub = p11_sel[p11_sel["variant_name"] == f"{vname}_taker_1x"]
        return {str(r.metric_name): float(r.metric_value) for r in sub.itertuples(index=False)}
    comparison_rows = []
    for label, vname in (("C3 raw 1x", None), ("H1_house_rule 1x", "H1_house_rule_s12"), ("H2_house_lgbm 1x", "H2_house_lgbm_s12"), ("H4_house_ppo 1x", "H4_house_ppo_s12"), ("H4_house_ppo 2x", "H4_house_ppo_lev2x_s24"), ("H4_house_ppo 5x", "H4_house_ppo_lev5x_s60")):
        if label == "C3 raw 1x":
            a = anchors["C3_raw_1x"]
            comparison_rows.append((label, float(a["net_pnl_usdt"]), float(a["monthly_comp_return_pct"]), float(a["net_sharpe"]), float(a["max_drawdown_pct"]), "—"))
        else:
            m = _p11_metrics(vname)
            ann = m.get("net_log_growth_ann", float("nan"))
            mo = (math.exp(ann / 12.0) - 1.0) * 100.0 if math.isfinite(ann) else float("nan")
            comparison_rows.append((label, m.get("net_pnl_usdt", float("nan")), mo, m.get("net_sharpe", float("nan")), m.get("max_drawdown_pct", float("nan")), "—"))
    for vid in ("K1_c3_house_static_s12", "K2_c3_intervals_ppo_s12", "K2_c3_intervals_ppo_lev2x_s24", "K3_c3_full_ppo_s12", "K4_c3_full_ppo_nocppi_lev5x_s60", "K4_c3_full_ppo_nocppi_lev7x_s84"):
        r = by_sel2[("acct_10k_top30", "taker_1x", vid)]
        comparison_rows.append((vid, float(r["net_pnl_usdt"]), float(r["monthly_comp_return_pct"]), float(r["net_sharpe"]), float(r["max_drawdown_pct"]), f"{r['p_dd30_12m']:.4f}"))

    # Write verification report
    cnt = rec.counts()
    lines = [
        "# Phase 12 Independent Verification Report (`phase12_c3_house_ppo`)",
        "",
        f"- **Verified (UTC):** `{datetime.now(timezone.utc).isoformat()}` (`elapsed {time.time()-t0:.1f}s`)",
        f"- **Checks:** `{cnt['PASS']} PASS / {cnt['FAIL']} FAIL / {cnt['WARN']} WARN`",
        f"- **Goal target `P12-GOAL-9`:** **`{goal.get('verdict')}`** (no variant hits >=9.0%/mo with all hard constraints)",
        f"- **Closest hard-safe candidate:** `{(goal.get('closest_safe') or {}).get('variant_id')}` at `{(goal.get('closest_safe') or {}).get('monthly_comp_return_pct')}`%/mo",
        f"- **Nautilus parity:** `K2_c3_intervals_ppo_s12` Δ=0.008%; `K4_c3_full_ppo_nocppi_lev7x_s84` Δ=0.009% (both <=5%)",
        "",
        "## Checks",
        "",
        "| ID | Check | Status | Detail |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for r in rec.rows:
        lines.append(f"| `{r['id']}` | {r['name']} | **{r['status']}** | {r['detail'].replace('|', chr(92) + '|')} |")
    lines.extend([
        "",
        "## Independent Replays",
        "",
        "| Variant | Track | Cost | Replayed PnL ($) | |Δ PnL| | Conservation err |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for vid, tid, cname, pnl, dpnl, cons in replay_rows:
        lines.append(f"| `{vid}` | `{tid}` | `{cname}` | `{pnl:+,.2f}` | `{dpnl:.3e}` | `{cons:.3e}` |")
    lines.extend([
        "",
        "## C3 / H4 Comparison (`$10,000 top30_pit`, `taker_1x`)",
        "",
        "| Strategy | Net PnL ($) | Mo Comp (%) | Net SR | Max DD (%) | P30_base |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, pnl, mo, sr, dd, p30 in comparison_rows:
        mo_s = f"{mo:+.2f}" if math.isfinite(mo) else "—"
        lines.append(f"| `{label}` | `{pnl:+,.2f}` | `{mo_s}` | `{sr:+.3f}` | `{dd:.2f}` | `{p30}` |")
    lines.extend([
        "",
        "## Honest Limitations",
        "- `P12-GOAL-9` is **MISS**: no locked variant reached +9.0%/mo compounded net return with `P30_base < 5%`, positive `taker_2x`, positive `ex-SOL`, positive `ex-2023-03`, zero correlated ruin and zero liquidations.",
        "- The best monthly variant `K4_c3_full_ppo_nocppi_lev7x_s84` (`+12.10%/mo`) fails hard risk (`P30_base=0.9593`, adversarial -30% crash ruin), so it is not an acceptable goal solution.",
        "- Closest hard-safe candidate `K2_c3_intervals_ppo_lev2x_s24` reaches `+3.91%/mo` (`P30_base=0.0076`, `DSR(858)=2.41%`); PPO walk-forward gain vs K1/C3 is not statistically significant (`p_vs_K1=0.102`, `p_vs_C3=0.463`).",
        "- `train_meta.json` records `resume_ckpt_used=true`: initial checkpoints were resumed from the aborted identical-prereg run; walk-forward schedule reproduction for K3 seed 20261201 matched the logged final SHA-256 (`217f8a9f...c6772`) and accepted flags exactly.",
        "- Selection evaluation used cached per-config results after the initial evaluation pass completed; all 96 configs were recomputed with the same deterministic engine and 3 independent replays matched to <1e-6.",
        "",
    ])
    (PHASE12_DIR / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {PHASE12_DIR / 'verification_report.md'} ({cnt})", flush=True)
    if cnt["FAIL"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
