"""Phase 2 Post-Fix Verification Check (RT-P2-01 + RT-P2-02 + RT-P2-03).

Re-runs key Phase 2 variants against freshly rebuilt ``data/unsealed_panel/``
(2022-03 daily patch restored + in_alt5_pit_nosurv added) using the RT-P2-02
strictly-causal simulator (zero t+1 look-ahead).

Does NOT modify ``research/trials.parquet`` or ``phase2_round1/2/3_results.json``.
Writes ONLY:
  - ``research/phase2/phase2_postfix_results.json``
  - ``research/phase2/phase2_postfix_report.md``
"""

from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import research.phase2.run_phase2_edges as m_r1
import research.phase2.run_phase2_round2 as m_r2
import research.phase2.run_phase2_round3 as m_r3
from research.phase2.run_phase2_edges import (
    DEFAULT_OUT_DIR,
    PANEL_DIR,
    PanelData,
    _rolling_epoch_log_ret,
    fmt_pct,
    fmt_usdt,
    load_panel_data,
)
from research.phase2.run_phase2_round2 import build_r2_features
from research.pipeline.costs import VIP0_TAKER_FEE, compute_one_way_cost
from research.pipeline.splits import HOUR_MS, _utc_ms, assert_unsealed

VARIANTS: tuple[str, ...] = (
    "E0_no_trade",
    "E1a_tsmom",
    "E1b_tsmom_longflat",
    "E5_mom_plus_funding",
    "E6_tsmom_volnorm_12",
    "E9_e6_weekly_rebal",
    "E9b_e6_slow_horizons",
)
TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5", "equity": 100.0, "universe": "alt5_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
COST_REGIMES_PF: tuple[str, ...] = ("taker_1x", "taker_2x", "taker_3x")

# Monkey-patch taker_3x strictly in-memory inside this check script (never modifies R1/R2/R3 scripts)
_ORIG_COST_FN = m_r1._compute_cost_components


def _cost_with_3x(half_spread_bps: float, base_slip_bps: float, vol_1h: float, regime: str) -> tuple[float, float, float, float]:
    if regime == "taker_3x":
        v = float(vol_1h) if (np.isfinite(vol_1h) and vol_1h >= 0.0) else 0.0
        c1 = compute_one_way_cost(
            half_spread_bps=half_spread_bps,
            base_slip_bps=base_slip_bps,
            regime_mult=1.0,
            vol_1h=v,
            k_vol=m_r1.K_VOL_SLIP,
            taker_fee=VIP0_TAKER_FEE,
        )
        return (
            3.0 * c1,
            3.0 * VIP0_TAKER_FEE,
            3.0 * half_spread_bps * 1e-4,
            3.0 * (base_slip_bps * 1e-4 + m_r1.K_VOL_SLIP * v),
        )
    return _ORIG_COST_FN(half_spread_bps, base_slip_bps, vol_1h, regime)


m_r1._compute_cost_components = _cost_with_3x
m_r2._compute_cost_components = _cost_with_3x
m_r3._compute_cost_components = _cost_with_3x


def load_alt5_nosurv_matrix(panel: PanelData) -> np.ndarray:
    """Load in_alt5_pit_nosurv aligned to panel (T, N) grid."""
    hp = pd.read_parquet(PANEL_DIR / "hourly_panel.parquet", columns=["open_time_ms", "symbol", "in_alt5_pit_nosurv"])
    assert_unsealed(hp["open_time_ms"])
    t_len, n_sym = panel.present.shape
    ts_min = int(panel.ts_ms[0])
    t_idx = ((hp["open_time_ms"].to_numpy(dtype=np.int64) - ts_min) // HOUR_MS).astype(np.int64)
    s_idx = hp["symbol"].map(panel.sym_to_idx).to_numpy(dtype=np.int64)
    mat = np.zeros((t_len, n_sym), dtype=bool)
    mat[t_idx, s_idx] = hp["in_alt5_pit_nosurv"].to_numpy(dtype=bool)
    return mat


def make_nosurv_panel(panel: PanelData, nosurv_mat: np.ndarray) -> PanelData:
    """Shallow-copy PanelData replacing in_alt5 with in_alt5_pit_nosurv and causal mask."""
    p = copy.copy(panel)
    p.in_alt5 = nosurv_mat
    t_len = len(p.months)
    is_me = np.zeros(t_len, dtype=bool)
    is_me[:-1] = p.months[:-1] != p.months[1:]
    c_ok = p.present & (~p.is_frozen) & (p.contract_epoch >= 0) & np.isfinite(p.p_fill) & (p.p_fill > 0.0) & p.tradable
    ch = c_ok & nosurv_mat
    ch[:-1] &= (~is_me[:-1, None]) | nosurv_mat[1:]
    p.can_hold_next_alt5 = ch
    return p


def rebuild_flags_for_perturb(p: PanelData) -> None:
    t_len, n_sym = p.present.shape
    nb = np.zeros((t_len, n_sym), dtype=bool)
    nb[:-1] = (
        p.present[:-1] & p.present[1:]
        & (~p.is_frozen[:-1]) & (~p.is_frozen[1:])
        & (p.contract_epoch[:-1] >= 0) & (p.contract_epoch[1:] == p.contract_epoch[:-1])
        & np.isfinite(p.p_fill[:-1]) & np.isfinite(p.p_fill[1:])
        & (p.p_fill[:-1] > 0.0) & (p.p_fill[1:] > 0.0)
    )
    p.next_bar_contiguous_same_epoch = nb
    is_me = np.zeros(t_len, dtype=bool)
    is_me[:-1] = p.months[:-1] != p.months[1:]
    c_ok = p.present & (~p.is_frozen) & (p.contract_epoch >= 0) & np.isfinite(p.p_fill) & (p.p_fill > 0.0) & p.tradable
    ch30 = c_ok & p.in_top30
    ch5 = c_ok & p.in_alt5
    ch30[:-1] &= (~is_me[:-1, None]) | p.in_top30[1:]
    ch5[:-1] &= (~is_me[:-1, None]) | p.in_alt5[1:]
    p.can_hold_next_top30 = ch30
    p.can_hold_next_alt5 = ch5


def _run_one(
    panel: PanelData,
    r2_feats: Any,
    r1440: np.ndarray,
    v1440: np.ndarray,
    eid: str,
    trk: dict[str, Any],
    cr: str,
    sl: str,
    cov_r1: dict[Any, Any],
    cov_r2: dict[Any, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    # Temporarily map alt5_pit_nosurv to universe="alt5_pit" since panel already swapped
    trk_eff = dict(trk)
    if trk_eff["universe"] == "alt5_pit_nosurv":
        trk_eff["universe"] = "alt5_pit"
    if eid in ("E0_no_trade", "E1a_tsmom", "E1b_tsmom_longflat", "E5_mom_plus_funding"):
        res, rr = m_r1.simulate_edge(panel, eid, trk_eff, cr, sl, cov_r1)
    elif eid == "E6_tsmom_volnorm_12":
        res, rr = m_r2.simulate_edge_r2(panel, r2_feats, eid, trk_eff, cr, sl, cov_r2, skip_stats=(cr != "taker_1x"))
    else:
        res, rr = m_r3.simulate_edge_r3(panel, r2_feats, r1440, v1440, eid, trk_eff, cr, sl, cov_r2)
    res["track_id"] = trk["track_id"]
    res["universe"] = trk["universe"]
    if "realized_vol_ann" not in res:
        res["realized_vol_ann"] = res.get("sigma_ann_realized", 0.0)
    if "max_gross_exposure" not in res:
        res["max_gross_exposure"] = res.get("max_gross_exposure_ratio", 0.0)
    if "n_rejected_min_notional" not in res:
        res["n_rejected_min_notional"] = res.get("n_rejected_orders", 0)
    if "n_forced_close" not in res:
        res["n_forced_close"] = res.get("n_forced_closes", 0)
    return res, rr


def load_prefix_anchors() -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Load pre-fix results from untouched phase2_round1/2/3_results.json."""
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for fn in ("phase2_round1_results.json", "phase2_round2_results.json", "phase2_round3_results.json"):
        data = json.loads((DEFAULT_OUT_DIR / fn).read_text(encoding="utf-8"))
        for r in data["results"]:
            if r["edge_id"] in VARIANTS:
                out[(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"])] = r
    return out


def generate_report(payload: dict[str, Any], out_path: Path) -> None:
    res = payload["results"]
    by_k = {(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"]): r for r in res}
    pre = payload["prefix_anchors"]
    pt = payload["perturbation_check"]

    lines: list[str] = []
    lines.append("# Phase 2 Post-Fix Verification Report (`RT-P2-01` + `RT-P2-02` + `RT-P2-03`)")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`)")
    lines.append(f"- **Script:** [run_phase2_postfix_check.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_postfix_check.py)")
    lines.append(f"- **Raw JSON:** [phase2_postfix_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_results.json)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) **<** `{payload['meta']['sealed_cutoff_ms']}`")
    lines.append(f"- **Corrupt `p_bar_5m` Replaced:** `{payload['meta']['corrupt_pbar_replaced_count']}` (`0` remaining corrupt bars)")
    lines.append(f"- **`RT-P2-02` Perturbation Check (rebuilt panel, `E6`, freeze ALL at `2023-04-30 01:00Z`):** `max_diff[<=00:00Z] = {pt['e6_freeze_01z_max_diff_le_00z']:.3e}`, `diff[00:00Z] = {pt['e6_freeze_01z_diff_00z']:.3e}`, `diff[01:00Z] = {pt['e6_freeze_01z_diff_01z']:.6f}`, `forced_delta = {pt['e6_freeze_01z_forced_delta']}` — **`{'PASS' if pt['pass_all'] else 'FAIL'}`**")
    lines.append("- **Audit Trail Preserved:** `research/trials.parquet` and `phase2_round1/2/3_results.json` were **NOT** modified (zero new `trials.parquet` rows added; these are bug-fix verifications of already-registered variants).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Table 1: Selection 10k top30 taker_1x + Pre-fix delta + taker_2x/taker_3x
    lines.append("## 1. Selection OOS — `acct_10k_top30`, Post-Fix vs Pre-Fix (`taker_1x` / `taker_2x` / `taker_3x`, `measured`)")
    lines.append("")
    lines.append("| Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | P(DD≥30%) | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | `taker_2x` Net / NSR | `taker_3x` Net / NSR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for e in VARIANTS:
        r = by_k[("selection", "acct_10k_top30", "taker_1x", e)]
        r2 = by_k[("selection", "acct_10k_top30", "taker_2x", e)]
        r3 = by_k[("selection", "acct_10k_top30", "taker_3x", e)]
        pk = f"selection|acct_10k_top30|taker_1x|{e}"
        pa = pre.get(pk)
        dnet = f"{r['net_pnl_usdt'] - pa['net_pnl_usdt']:+.2f}" if pa else "—"
        dnsr = f"{r['net_sharpe'] - pa['net_sharpe']:+.4f}" if pa else "—"
        lines.append(
            f"| `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{r['net_sharpe']:+.4f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | "
            f"{dnet} | {dnsr} | {fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} | {fmt_usdt(r3['net_pnl_usdt'])} / {r3['net_sharpe']:+.2f} |"
        )
    lines.append("")

    # Table 2: Pre-training 10k top30 (shows RT-P2-01 2022-03 restoration!)
    lines.append("## 2. Pre-Training (`2021-01 → 2022-10`, incl. `2022-03` Fix!) — `acct_10k_top30`, `taker_1x` (`measured`)")
    lines.append("")
    lines.append("| Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | P(DD≥30%) | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | `taker_2x` Net / NSR | `taker_3x` Net / NSR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for e in VARIANTS:
        r = by_k[("pretrain", "acct_10k_top30", "taker_1x", e)]
        r2 = by_k[("pretrain", "acct_10k_top30", "taker_2x", e)]
        r3 = by_k[("pretrain", "acct_10k_top30", "taker_3x", e)]
        pk = f"pretrain|acct_10k_top30|taker_1x|{e}"
        pa = pre.get(pk)
        dnet = f"{r['net_pnl_usdt'] - pa['net_pnl_usdt']:+.2f}" if pa else "—"
        dnsr = f"{r['net_sharpe'] - pa['net_sharpe']:+.4f}" if pa else "—"
        lines.append(
            f"| `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{r['net_sharpe']:+.4f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | "
            f"{dnet} | {dnsr} | {fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} | {fmt_usdt(r3['net_pnl_usdt'])} / {r3['net_sharpe']:+.2f} |"
        )
    lines.append("")

    # Table 3: 1k top30 (Pretrain & Selection taker_1x)
    lines.append("## 3. `acct_1k_top30` (`1,000 USDT`, `taker_1x`, Post-Fix vs Pre-Fix, `measured`)")
    lines.append("")
    lines.append("| Slice | Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | Rejected |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sl in ("pretrain", "selection"):
        for e in VARIANTS:
            r = by_k[(sl, "acct_1k_top30", "taker_1x", e)]
            pa = pre.get(f"{sl}|acct_1k_top30|taker_1x|{e}")
            dnet = f"{r['net_pnl_usdt'] - pa['net_pnl_usdt']:+.2f}" if pa else "—"
            dnsr = f"{r['net_sharpe'] - pa['net_sharpe']:+.4f}" if pa else "—"
            lines.append(
                f"| `{sl}` | `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['net_sharpe']:+.4f} | {r['max_drawdown_pct']:.2f}% | {r['turnover_rt_per_yr']:.1f} | {dnet} | {dnsr} | {r['n_rejected_min_notional']} |"
            )
    lines.append("")

    # Table 4: $100 alt5_pit vs alt5_pit_nosurv (RT-P2-03!)
    lines.append("## 4. `$100` Track Comparison — `alt5_pit` vs `alt5_pit_nosurv` (`RT-P2-03`, `taker_1x` / `taker_2x` / `taker_3x`, `measured`)")
    lines.append("")
    lines.append("| Slice | Variant | `alt5_pit` Net ($) / NSR | `alt5_pit_nosurv` Net ($) / NSR | Δ (`nosurv - pit`) ($) / NSR | `nosurv` `taker_2x` ($) | `nosurv` `taker_3x` ($) | `nosurv` DD | `nosurv` Rej |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sl in ("pretrain", "selection"):
        for e in VARIANTS:
            rp = by_k[(sl, "acct_100_alt5", "taker_1x", e)]
            rn = by_k[(sl, "acct_100_alt5_nosurv", "taker_1x", e)]
            rn2 = by_k[(sl, "acct_100_alt5_nosurv", "taker_2x", e)]
            rn3 = by_k[(sl, "acct_100_alt5_nosurv", "taker_3x", e)]
            lines.append(
                f"| `{sl}` | `{e}` | {fmt_usdt(rp['net_pnl_usdt'])} / {rp['net_sharpe']:+.2f} | "
                f"{fmt_usdt(rn['net_pnl_usdt'])} / {rn['net_sharpe']:+.2f} | "
                f"{rn['net_pnl_usdt']-rp['net_pnl_usdt']:+.2f} / {rn['net_sharpe']-rp['net_sharpe']:+.2f} | "
                f"{fmt_usdt(rn2['net_pnl_usdt'])} | {fmt_usdt(rn3['net_pnl_usdt'])} | "
                f"{rn['max_drawdown_pct']:.2f}% | {rn['n_rejected_min_notional']} |"
            )
    lines.append("")
    lines.append("### `2022-03` Monthly Universe Restoration Check (`RT-P2-01`)")
    lines.append("")
    lines.append(f"- `2022-03` `top30_pit` count: `{payload['march_2022_check']['top30_count']}`; top-10: `{', '.join(payload['march_2022_check']['top10'])}`.")
    lines.append(f"- `2022-03` `alt5_pit`: `{', '.join(payload['march_2022_check']['alt5'])}`; `alt5_pit_nosurv`: `{', '.join(payload['march_2022_check']['alt5_nosurv'])}`.")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("[1/4] Loading rebuilt unsealed panel + nosurv matrix + R2/1440h features...", flush=True)
    panel, meta = load_panel_data()
    nosurv_mat = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, nosurv_mat)
    r2_feats = build_r2_features(panel)
    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)
    r1440, v1440 = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 1440, 0.80)

    mu = pd.read_parquet(PANEL_DIR / "monthly_universe.parquet")
    m22 = mu[mu.month == "2022-03"]
    march_check = {
        "top30_count": int(m22.in_top30_pit.sum()),
        "top10": m22[m22.in_top30_pit].sort_values("rank_top30").head(10).symbol.tolist(),
        "alt5": m22[m22.in_alt5_pit].sort_values("rank_alt5").symbol.tolist(),
        "alt5_nosurv": m22[m22.in_alt5_pit_nosurv].sort_values("rank_alt5_nosurv").symbol.tolist(),
    }

    print("[2/4] Verifying RT-P2-02 perturbation check on rebuilt panel (E6, freeze ALL at 2023-04-30 01:00Z)...", flush=True)
    trk10k = TRACKS[0]
    res_b, rb = m_r2.simulate_edge_r2(panel, r2_feats, "E6_tsmom_volnorm_12", trk10k, "taker_1x", "selection", {}, skip_stats=True)
    t_mid = int(np.searchsorted(panel.ts_ms, _utc_ms(2023, 4, 30, 1, 0)))
    k_mid = t_mid - panel.sel_start_idx
    p_pert = copy.copy(panel)
    p_pert.is_frozen = panel.is_frozen.copy()
    p_pert.is_frozen[t_mid, :] = True
    rebuild_flags_for_perturb(p_pert)
    res_p, rp = m_r2.simulate_edge_r2(p_pert, r2_feats, "E6_tsmom_volnorm_12", trk10k, "taker_1x", "selection", {}, skip_stats=True)
    d_le = float(np.max(np.abs(rp[:k_mid] - rb[:k_mid])))
    d_00 = float(abs(rp[k_mid - 1] - rb[k_mid - 1]))
    d_01 = float(abs(rp[k_mid] - rb[k_mid]))
    pt_info = {
        "e6_freeze_01z_max_diff_le_00z": d_le,
        "e6_freeze_01z_diff_00z": d_00,
        "e6_freeze_01z_diff_01z": d_01,
        "e6_freeze_01z_forced_delta": int(res_p["n_forced_close"] - res_b["n_forced_close"]),
        "pass_all": bool(d_le == 0.0 and d_00 == 0.0),
    }
    print(f"      Perturb pass={pt_info['pass_all']} (max_diff[<=00:00Z]={d_le:.3e}, diff[01:00Z]={d_01:.6f})", flush=True)
    assert pt_info["pass_all"], f"Perturbation check FAILED: {pt_info}"

    print("[3/4] Running 2 slices x 4 tracks x 3 cost regimes x 7 variants = 168 sims...", flush=True)
    cov_r1: dict[Any, Any] = {}
    cov_r2: dict[Any, Any] = {}
    results: list[dict[str, Any]] = []
    for sl in ("pretrain", "selection"):
        for trk in TRACKS:
            p_use = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
            for cr in COST_REGIMES_PF:
                for eid in VARIANTS:
                    r, _ = _run_one(p_use, r2_feats, r1440, v1440, eid, trk, cr, sl, cov_r1, cov_r2)
                    results.append(r)
            print(f"      Finished {sl} / {trk['track_id']} ({time.time()-t0:.1f}s elapsed)", flush=True)

    prefix_raw = load_prefix_anchors()
    prefix_json = {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in prefix_raw.items()}
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "meta": meta,
        "march_2022_check": march_check,
        "perturbation_check": pt_info,
        "prefix_anchors": prefix_json,
        "results": results,
    }
    json_path = DEFAULT_OUT_DIR / "phase2_postfix_results.json"
    md_path = DEFAULT_OUT_DIR / "phase2_postfix_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_report(payload, md_path)

    print(f"[4/4] Done in {time.time()-t0:.1f}s! Wrote {json_path} & {md_path}", flush=True)
    by_k = {(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"]): r for r in results}
    print("\n=== POST-FIX SUMMARY (taker_1x, $0/mo) ===")
    for sl in ("pretrain", "selection"):
        print(f"-- {sl.upper()} 10k top30 --")
        for e in ("E1a_tsmom", "E1b_tsmom_longflat", "E5_mom_plus_funding", "E6_tsmom_volnorm_12", "E9_e6_weekly_rebal", "E9b_e6_slow_horizons"):
            r = by_k[(sl, "acct_10k_top30", "taker_1x", e)]
            pa = prefix_raw.get((sl, "acct_10k_top30", "taker_1x", e))
            dnet = f"{r['net_pnl_usdt']-pa['net_pnl_usdt']:+.2f}" if pa else "—"
            r3 = by_k[(sl, "acct_10k_top30", "taker_3x", e)]
            print(f"  {e:22s} | Net=${r['net_pnl_usdt']:+8.2f} (Δ={dnet:>8s}) | NSR={r['net_sharpe']:+.4f} | DD={r['max_drawdown_pct']:5.2f}% | Pdd30={r['p_dd30_12m']*100:4.2f}% | 3x=${r3['net_pnl_usdt']:+8.2f}")


if __name__ == "__main__":
    main()
