"""Phase 15 Step 3 experiment (prereg-locked): band widening + sliced rebalance + size slippage.

Base = Step 2 chosen operating point (2x, CPPI off). Variants V0..V3 as locked in
phase15_step3_preregistration.md. Pretrain screen -> chosen variant Selection once
(+ taker_2x stress scenarios on chosen and V0).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from trade.config import AccountConfig, BacktestConfig, CostConfig, StrategyConfig  # noqa: E402
from trade.data.panel import load_unsealed_panel  # noqa: E402
from trade.data.splits import assert_unsealed  # noqa: E402
from trade.engine.backtest import BacktestEngine  # noqa: E402
from trade.risk.stops import StopConfig  # noqa: E402

VARIANTS = {
    "V0_base": dict(kappa_b=4.0, exec_slice_frac=1.0, size_slip_coef=0.0),
    "V1_band": dict(kappa_b=12.0, exec_slice_frac=1.0, size_slip_coef=0.0),
    "V2_band_slice": dict(kappa_b=12.0, exec_slice_frac=0.5, size_slip_coef=0.0),
    "V3_band_slice_size": dict(kappa_b=12.0, exec_slice_frac=0.5, size_slip_coef=1.0),
}


def make_cfg(vname: str, slice_name: str, *, cost_mult: float = 1.0, skip_mc: bool = False) -> BacktestConfig:
    v = VARIANTS[vname]
    scfg = StrategyConfig(
        name=f"k1v2_{vname}_2x",
        signal_family="k1_c3_house_static",
        sigma_target=0.24,
        g_max=2.0,
        kappa_b=v["kappa_b"],
        exec_slice_frac=v["exec_slice_frac"],
        stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
                               cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5),
    )
    cost = CostConfig(cost_mult=cost_mult, size_slip_coef=v["size_slip_coef"], size_slip_ref_usdt=100_000.0)
    return BacktestConfig(strategy=scfg, account=AccountConfig(10_000.0, "top30_pit"),
                          slice_name=slice_name, cost=cost, skip_mc=skip_mc)


def summarize(res) -> dict:
    m = res.metrics
    fees = float(m.get("fees_usdt", 0.0)); spr = float(m.get("spread_usdt", 0.0)); slp = float(m.get("slippage_usdt", 0.0))
    price_pnl = float(m.get("price_pnl_usdt", 0.0))
    total_cost = fees + spr + slp
    return {
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "net_sharpe": float(m["net_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": float(m["p_dd30_12m"]) if np.isfinite(m.get("p_dd30_12m", np.nan)) else None,
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "fees_usdt": fees, "spread_usdt": spr, "slippage_usdt": slp,
        "total_cost_usdt": total_cost, "price_pnl_usdt": price_pnl,
        "cost_share_of_price_pnl": float(total_cost / price_pnl) if price_pnl > 0 else None,
    }


def main() -> dict:
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase15_step3_band")
    eng = BacktestEngine(panel=panel)
    screen: dict[str, dict] = {}
    for vname in VARIANTS:
        res = eng.run(make_cfg(vname, "pretrain", skip_mc=False))
        s = summarize(res)
        screen[vname] = s
        print(f"PRE {vname:18s} PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% SR={s['net_sharpe']:.2f} "
              f"P30={s['p_dd30_12m']} cost={s['total_cost_usdt']:.0f} share={s['cost_share_of_price_pnl']}", flush=True)
    v0_share_pre = screen["V0_base"]["cost_share_of_price_pnl"]
    cands = [(k, v) for k, v in screen.items() if k != "V0_base"
             and (v["p_dd30_12m"] or 1.0) < 0.05
             and v["cost_share_of_price_pnl"] is not None and v0_share_pre is not None
             and v["cost_share_of_price_pnl"] < v0_share_pre]
    if cands:
        chosen = max(cands, key=lambda kv: kv[1]["ann_log_growth"])[0]
    else:
        chosen = "V0_base"
    print("CHOSEN", chosen, flush=True)
    selection: dict[str, dict] = {}
    for label, vname, cmult, skip in [
        ("chosen_taker1x", chosen, 1.0, False),
        ("chosen_taker2x_stress", chosen, 2.0, True),
        ("V0_taker1x", "V0_base", 1.0, True),
        ("V0_taker2x_stress", "V0_base", 2.0, True),
    ]:
        res = eng.run(make_cfg(vname, "selection", cost_mult=cmult, skip_mc=skip))
        s = summarize(res)
        selection[label] = {"variant": vname, **s}
        print(f"SEL {label:22s} PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% SR={s['net_sharpe']:.2f} "
              f"cost={s['total_cost_usdt']:.0f} share={s['cost_share_of_price_pnl']}", flush=True)
    cs_chosen = selection["chosen_taker1x"]["cost_share_of_price_pnl"]
    cs_v0 = selection["V0_taker1x"]["cost_share_of_price_pnl"]
    done_ok = bool(cs_chosen is not None and cs_v0 is not None and cs_chosen < cs_v0
                   and selection["chosen_taker2x_stress"]["monthly_comp_return_pct"] > 0)
    results = {"pretrain_screen": screen, "chosen": chosen, "selection": selection,
               "step3_done_criteria": bool(done_ok)}
    out = ROOT / "research/phase15/phase15_step3_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("DONE_OK", done_ok, "WROTE", out)
    return results


if __name__ == "__main__":
    main()
