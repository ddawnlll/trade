"""Phase 15 Step 4 experiment (prereg-locked): funding-adaptive carry weight.

Base execution = Step 3 chosen V2 (2x, kappa_b=12, slice 0.5, CPPI off, net_cap 1.5).
Signals: BASE fixed 0.50/0.50 blend; A1 thr=p50 (0.000406); A2 thr=p75 (0.000957),
both boosting carry weight to 0.75 when daily funding magnitude >= threshold.
Choice (locked): among A1/A2 with Pretrain Sharpe > BASE, max ann_log_growth;
none -> rule rejected, no Selection look. Selection ann_log_growth compared to
Step 3 V2 selection value from phase15_step3_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from trade.config import AccountConfig, BacktestConfig, StrategyConfig  # noqa: E402
from trade.data.panel import load_unsealed_panel  # noqa: E402
from trade.data.splits import assert_unsealed  # noqa: E402
from trade.engine.backtest import BacktestEngine  # noqa: E402
from trade.risk.stops import StopConfig  # noqa: E402
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal, CrossSectionalCarrySignal, OrthogonalTrendCarrySignal  # noqa: E402
from trade.signals.n4_btcspill import N4BTCSpilloverSignal  # noqa: E402

THR_P50 = 0.000406
THR_P75 = 0.000957


def make_cfg(name: str, slice_name: str) -> BacktestConfig:
    scfg = StrategyConfig(
        name=f"k1v2_{name}_2x",
        signal_family="k1_c3_house_static",
        sigma_target=0.24,
        g_max=2.0,
        kappa_b=12.0,
        exec_slice_frac=0.5,
        stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
                               cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5),
    )
    return BacktestConfig(strategy=scfg, account=AccountConfig(10_000.0, "top30_pit"),
                          slice_name=slice_name, skip_mc=False)


def make_signal(vname: str):
    trend = N4BTCSpilloverSignal()
    carry = CrossSectionalCarrySignal(window_h=168)
    if vname == "BASE":
        return OrthogonalTrendCarrySignal(trend, carry, name="base_fixed50")
    thr = THR_P50 if vname == "A1_thr_p50" else THR_P75
    return AdaptiveCarryTrendSignal(trend, carry, fund_threshold_daily=thr, base_w_carry=0.50,
                                    boosted_w_carry=0.75, name=f"adaptive_{vname}")


def summarize(res) -> dict:
    m = res.metrics
    return {
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "net_sharpe": float(m["net_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": float(m["p_dd30_12m"]) if np.isfinite(m.get("p_dd30_12m", np.nan)) else None,
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
    }


def main() -> dict:
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase15_step4_carry")
    eng = BacktestEngine(panel=panel)
    screen: dict[str, dict] = {}
    for vname in ["BASE", "A1_thr_p50", "A2_thr_p75"]:
        res = eng.run(make_cfg(vname, "pretrain"), signal_model=make_signal(vname))
        s = summarize(res)
        screen[vname] = s
        print(f"PRE {vname:12s} PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% SR={s['net_sharpe']:.3f} "
              f"P30={s['p_dd30_12m']} turn={s['turnover_rt_per_yr']:.1f}", flush=True)
    base_sr = screen["BASE"]["net_sharpe"]
    cands = [(k, v) for k, v in screen.items() if k != "BASE" and v["net_sharpe"] > base_sr]
    chosen = max(cands, key=lambda kv: kv[1]["ann_log_growth"])[0] if cands else None
    print("CHOSEN", chosen, flush=True)
    selection: dict[str, dict] = {}
    step3 = json.loads((ROOT / "research/phase15/phase15_step3_results.json").read_text())
    v2_sel_logg = float(step3["selection"]["chosen_taker1x"]["ann_log_growth"])
    done_ok = False
    if chosen is not None:
        res = eng.run(make_cfg(chosen, "selection"), signal_model=make_signal(chosen))
        s = summarize(res)
        selection[chosen] = s
        print(f"SEL {chosen:12s} PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% SR={s['net_sharpe']:.3f} "
              f"P30={s['p_dd30_12m']} ann_logg={s['ann_log_growth']:.4f} vs_step3v2={v2_sel_logg:.4f}", flush=True)
        done_ok = bool(s["ann_log_growth"] >= v2_sel_logg)
    results = {"pretrain_screen": screen, "chosen": chosen, "selection": selection,
               "step3_v2_selection_ann_log_growth": v2_sel_logg,
               "step4_done_criteria": bool(done_ok)}
    out = ROOT / "research/phase15/phase15_step4_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("DONE_OK", done_ok, "WROTE", out)
    return results


if __name__ == "__main__":
    main()
