"""Phase 14 Looped extras (auditor fix): ex-SOL ann LogG + correlated/adversarial -30% crash tests.

Methods replicate Phase 12 exactly:
  ex-SOL: rerun Selection with SOLUSDT universe membership zeroed (in_top30/in_alt5 col),
          return ann_log_growth.
  crash : _crash_tests_30pct(max_gross_hourly, max_abs_net_hourly, g_max) with max_abs_net
          from observe_w_pre held weights (Phase 7 observer, Phase 12 usage).
Gate v2: monthly>=10% AND P30<5% AND ex2023>0 AND exSOL>0 AND not correlated_ruin
         AND liquidations==0 AND not ruin. (P30 carried from looped_backtest_results.json.)
"""

from __future__ import annotations

import json
import sys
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
        "correlated_eq_after_frac": round(0.0 if liq_corr else max(raw_eq_corr, 0.0), 4),
        "correlated_ruin": bool(liq_corr),
        "correlated_breaker_bypassed": bool(raw_eq_corr < 0.75),
        "adversarial_shock_loss_pct": round(adv_loss * 100.0, 2),
        "adversarial_eq_after_frac": round(0.0 if liq_adv else max(raw_eq_adv, 0.0), 4),
        "adversarial_ruin": bool(liq_adv),
        "adversarial_breaker_bypassed": bool(raw_eq_adv < 0.75),
        "liq_clearance_fee_est_frac": round(0.70 * float(max_gross_hourly) * liq_fee, 4),
    }


def main() -> dict:
    from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import BacktestEngine, build_signal_model
    from research.phase7.run_phase7_models import observe_w_pre

    panel = load_unsealed_panel()
    acct = AccountConfig(10_000.0, "top30_pit")
    base = json.loads((ROOT / "research/phase14/looped_backtest_results.json").read_text())
    variants = ["k1_c3_house_static", "k1_c3_house_static_2x", "looped10m_sft",
                "looped10m_sft_2x", "looped10m_rl", "looped10m_rl_2x"]
    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    si = panel.sym_to_idx["SOLUSDT"]
    for name in variants:
        cfg = BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=True)
        smod = build_signal_model(cfg.strategy)
        with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
            res = BacktestEngine(panel=panel).run(cfg, signal_model=smod)
        max_net = 0.0
        for _h, w in w_pre_list:
            if len(w):
                max_net = max(max_net, abs(float(np.sum(w))))
        m = res.metrics
        crash = _crash_tests_30pct(float(m["max_gross_hourly"]), float(max_net), float(cfg.strategy.g_max))
        # ex-SOL rerun
        ot, oa = panel.in_top30[:, si].copy(), panel.in_alt5[:, si].copy()
        try:
            panel.in_top30[:, si] = False
            panel.in_alt5[:, si] = False
            r_ex = BacktestEngine(panel=panel).run(
                BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=True),
                signal_model=build_signal_model(cfg.strategy))
            ex_sol = float(r_ex.metrics["ann_log_growth"])
        finally:
            panel.in_top30[:, si] = ot
            panel.in_alt5[:, si] = oa
        v = base["variants"][name]
        v["ex_sol_logg"] = ex_sol
        v["liquidations"] = int(m.get("liquidations", 0))
        v["crash_tests"] = crash
        v["gate_10pct_safe_v2"] = bool(
            v["monthly_comp_return_pct"] >= 10.0 and (v["p_dd30_12m"] or 1) < 0.05
            and v["ex_2023_03_ann_logg"] > 0 and ex_sol > 0
            and not crash["correlated_ruin"] and v["liquidations"] == 0 and not v["ruin"])
        print(f"{name}: exSOL={ex_sol:+.4f} liq={v['liquidations']} corr_ruin={crash['correlated_ruin']} "
              f"adv_ruin={crash['adversarial_ruin']} peakNet={crash['peak_abs_net_ratio']} gate_v2={v['gate_10pct_safe_v2']}", flush=True)
    base["any_gate_pass_v2"] = bool(any(v["gate_10pct_safe_v2"] for v in base["variants"].values()))
    out = ROOT / "research/phase14/looped_backtest_results.json"
    out.write_text(json.dumps(base, indent=1, default=str), encoding="utf-8")
    print("WROTE", out, "any_gate_pass_v2=", base["any_gate_pass_v2"])
    return base


if __name__ == "__main__":
    main()
