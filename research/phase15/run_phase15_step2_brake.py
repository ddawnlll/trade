"""Phase 15 Step 2: leverage-scaled CPPI brake comparison (prereg-locked).

Pretrain screen: lev {2, 2.5, 3} x arms {A fixed, B vol-scaled, C off} on K1 signal.
Selection rule (locked): per lev, max ann_log_growth among arms with Pretrain P30<0.05
(fallback: min P30). Selection evaluated once for the 3 chosen configs only.
"""

from __future__ import annotations

import json
import sys
import time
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

LEVS = [2.0, 2.5, 3.0]
ARMS = {
    "A_fixed": dict(cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35),
    "B_scaled": None,  # per-lev below
    "C_off": dict(cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0),
}


def arm_params(arm: str, lev: float) -> dict:
    if arm == "B_scaled":
        return dict(cppi_dd_start=0.08 * lev, cppi_dd_limit=min(0.35 * lev, 0.95), cppi_floor=0.35)
    return dict(ARMS[arm])


def make_cfg(arm: str, lev: float, slice_name: str, skip_mc: bool) -> BacktestConfig:
    p = arm_params(arm, lev)
    scfg = StrategyConfig(
        name=f"k1v2_{arm}_{lev}x",
        signal_family="k1_c3_house_static",
        sigma_target=0.12 * lev,
        g_max=lev,
        stop_config=StopConfig(sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
                               net_cap=1.5, **p),
    )
    return BacktestConfig(strategy=scfg, account=AccountConfig(10_000.0, "top30_pit"),
                          slice_name=slice_name, skip_mc=skip_mc)


def summarize(res, panel, slice_name: str, dd_start: float) -> dict:
    m = res.metrics
    s_idx = panel.pretrain_start_idx if slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if slice_name == "pretrain" else panel.sel_end_idx
    eq = np.asarray(res.equity_curve, dtype=np.float64)
    day_mask = panel.is_day_00[s_idx: e_idx + 1]
    eq_d = eq[day_mask] if len(eq) == (e_idx - s_idx + 1) else eq[::24]
    peak = np.maximum.accumulate(eq_d)
    dd = 1.0 - eq_d / np.maximum(peak, 1e-12)
    brake_frac = float(np.mean(dd > (dd_start + 1e-12))) if len(dd) else float("nan")
    realized_vol = float(np.std(res.hourly_net_r) * np.sqrt(8760.0) * 100.0)
    return {
        "net_pnl_usdt": float(m["net_pnl_usdt"]),
        "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]),
        "net_sharpe": float(m["net_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]),
        "p_dd30_12m": float(m["p_dd30_12m"]) if np.isfinite(m.get("p_dd30_12m", np.nan)) else None,
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
        "brake_day_fraction_equity_proxy": brake_frac,
        "realized_vol_ann_pct": realized_vol,
        "liquidations": int(m.get("liquidations", 0)),
        "ruin": bool(m.get("ruin", False)),
    }


def main() -> dict:
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase15_step2_brake")
    eng = BacktestEngine(panel=panel)
    screen: dict[str, dict] = {}
    for lev in LEVS:
        for arm in ARMS:
            cfg = make_cfg(arm, lev, "pretrain", skip_mc=False)
            res = eng.run(cfg)
            s = summarize(res, panel, "pretrain", float(cfg.strategy.stop_config.cppi_dd_start))
            screen[f"{arm}_{lev}x"] = {"lev": lev, "arm": arm, **arm_params(arm, lev), **s}
            print(f"PRE {arm:8s} {lev}x PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% "
                  f"SR={s['net_sharpe']:.2f} DD={s['max_drawdown_pct']:.1f}% P30={s['p_dd30_12m']} "
                  f"brake={s['brake_day_fraction_equity_proxy']:.0%} vol={s['realized_vol_ann_pct']:.1f}%", flush=True)
    chosen: dict[str, str] = {}
    for lev in LEVS:
        cands = [(k, v) for k, v in screen.items() if v["lev"] == lev]
        ok = [(k, v) for k, v in cands if (v["p_dd30_12m"] or 1.0) < 0.05]
        if ok:
            chosen[str(lev)] = max(ok, key=lambda kv: kv[1]["ann_log_growth"])[0]
        else:
            chosen[str(lev)] = min(cands, key=lambda kv: ((kv[1]["p_dd30_12m"] or 9), -kv[1]["ann_log_growth"]))[0]
    selection: dict[str, dict] = {}
    for lev in LEVS:
        key = chosen[str(lev)]
        arm = screen[key]["arm"]
        cfg = make_cfg(arm, lev, "selection", skip_mc=False)
        res = eng.run(cfg)
        s = summarize(res, panel, "selection", float(cfg.strategy.stop_config.cppi_dd_start))
        selection[key] = {"lev": lev, "arm": arm, **arm_params(arm, lev), **s}
        print(f"SEL {key:16s} PnL={s['net_pnl_usdt']:+.0f} Mo={s['monthly_comp_return_pct']:+.2f}% "
              f"SR={s['net_sharpe']:.2f} DD={s['max_drawdown_pct']:.1f}% P30={s['p_dd30_12m']} "
              f"brake={s['brake_day_fraction_equity_proxy']:.0%} vol={s['realized_vol_ann_pct']:.1f}%", flush=True)
    done_ok = all((v["p_dd30_12m"] or 1) < 0.05 for v in selection.values()) and \
        all((screen[chosen[str(l)]]["p_dd30_12m"] or 1) < 0.05 for l in LEVS)
    results = {"pretrain_screen": screen, "chosen": chosen, "selection_chosen": selection,
               "step2_done_criteria_p30_lt5_both_periods": bool(done_ok)}
    out = ROOT / "research/phase15/phase15_step2_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("CHOSEN", chosen, "DONE_OK", done_ok, "WROTE", out)
    return results


if __name__ == "__main__":
    main()
