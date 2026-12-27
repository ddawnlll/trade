"""Frozen candidate rerun evidence (Selection, rebuilt panel, deterministic).

Runs the 4 frozen candidates (C3 1x/2x, K1 1x/2x) with MC P30 (skip_mc=False),
ex-2023-03, ex-SOL (Phase 12 method) and -30% crash tests (Phase 11 function
replicated). Writes frozen_candidate_results.json. No new variants: these are
the exact presets listed in CANDIDATE_CARD.md, frozen before this run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def _crash_tests_30pct(max_gross_hourly: float, max_abs_net_hourly: float, g_max: float,
                       mmr_alt: float = 0.010, liq_fee: float = 0.005) -> dict[str, Any]:
    net_loss = -0.30 * float(max_abs_net_hourly)
    raw_eq_corr = 1.0 + net_loss
    mm_corr = 0.70 * float(max_gross_hourly) * mmr_alt
    liq_corr = raw_eq_corr <= mm_corr
    adv_loss = -0.30 * float(max_gross_hourly)
    raw_eq_adv = 1.0 + adv_loss
    mm_adv = 0.70 * float(max_gross_hourly) * mmr_alt
    liq_adv = raw_eq_adv <= mm_adv
    return {
        "peak_gross_ratio": round(float(max_gross_hourly), 4),
        "peak_abs_net_ratio": round(float(max_abs_net_hourly), 4),
        "g_max": float(g_max),
        "correlated_shock_loss_pct": round(net_loss * 100.0, 2),
        "correlated_ruin": bool(liq_corr),
        "adversarial_shock_loss_pct": round(adv_loss * 100.0, 2),
        "adversarial_ruin": bool(liq_adv),
    }


def main() -> dict:
    from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import assert_unsealed
    from trade.engine.backtest import BacktestEngine, build_signal_model
    from research.phase7.run_phase7_models import observe_w_pre

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "frozen_candidate_rerun")
    acct = AccountConfig(10_000.0, "top30_pit")
    names = ["c3_ortho_n4_carry", "c3_ortho_n4_carry_2x", "k1_c3_house_static", "k1_c3_house_static_2x"]
    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    si = panel.sym_to_idx["SOLUSDT"]
    ts_sl = panel.ts_ms[s_idx: e_idx + 1]
    months = np.array([time.strftime("%Y-%m", time.gmtime(int(x) / 1000)) for x in ts_sl])
    out: dict[str, Any] = {}
    for name in names:
        cfg = BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=False)
        with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
            res = BacktestEngine(panel=panel).run(cfg)
        max_net = 0.0
        for _h, w in w_pre_list:
            if len(w):
                max_net = max(max_net, abs(float(np.sum(w))))
        m = res.metrics
        rr = np.clip(res.hourly_net_r[months != "2023-03"], -0.999, 10.0)
        ex23 = float(np.sum(np.log1p(rr)) / max(len(rr) / 8760.0, 1e-12))
        ot, oa = panel.in_top30[:, si].copy(), panel.in_alt5[:, si].copy()
        try:
            panel.in_top30[:, si] = False
            panel.in_alt5[:, si] = False
            r_ex = BacktestEngine(panel=panel).run(
                BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=True))
            ex_sol = float(r_ex.metrics["ann_log_growth"])
        finally:
            panel.in_top30[:, si] = ot
            panel.in_alt5[:, si] = oa
        crash = _crash_tests_30pct(float(m["max_gross_hourly"]), float(max_net), float(cfg.strategy.g_max))
        rec = {
            "net_pnl_usdt": float(m["net_pnl_usdt"]),
            "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
            "ann_log_growth": float(m["ann_log_growth"]),
            "net_sharpe": float(m["net_sharpe"]),
            "max_drawdown_pct": float(m["max_drawdown_pct"]),
            "p_dd30_12m": float(m["p_dd30_12m"]) if np.isfinite(m.get("p_dd30_12m", np.nan)) else None,
            "liquidations": int(m.get("liquidations", 0)),
            "ruin": bool(m.get("ruin", False)),
            "ex_2023_03_ann_logg": ex23,
            "ex_sol_logg": ex_sol,
            "crash_tests": crash,
            "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
            "conservation_err_usdt": float(m["conservation_err_usdt"]),
            "n_trades": int(m["n_trades"]),
        }
        out[name] = rec
        print(f"{name}: PnL={rec['net_pnl_usdt']:+.2f} Mo={rec['monthly_comp_return_pct']:+.2f}% SR={rec['net_sharpe']:.2f} "
              f"DD={rec['max_drawdown_pct']:.1f}% P30={rec['p_dd30_12m']} exSOL={ex_sol:+.4f} ex23={ex23:+.4f}", flush=True)
    results = {"variants": out, "panel_max_open_time_ms": int(panel.ts_ms.max()),
               "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p = ROOT / "research/phase_final_candidate/frozen_candidate_results.json"
    p.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("WROTE", p)
    return results


if __name__ == "__main__":
    main()
