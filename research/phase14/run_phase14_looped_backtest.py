"""Phase 14 Looped-10M backtest evaluation on Selection (rebuilt panel).

Runs K1 anchors + looped10m_sft/rl presets (1x/2x) at $10k top30_pit taker_1x,
with MC P30 (engine metrics, skip_mc=False). Gate: >=+10%/mo compounded AND
P30<5% AND ex-2023-03 ann LogG>0 (ex-SOL not computed in this phase; noted).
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

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset  # noqa: E402
from trade.data.panel import load_unsealed_panel  # noqa: E402
from trade.data.splits import assert_unsealed  # noqa: E402
from trade.engine.backtest import BacktestEngine  # noqa: E402


def _ex2023(res, panel) -> float:
    ts = panel.ts_ms[panel.sel_start_idx: panel.sel_end_idx + 1]
    months = np.array([time.strftime("%Y-%m", time.gmtime(int(x) / 1000)) for x in ts])
    rr = np.clip(res.hourly_net_r[months != "2023-03"], -0.999, 10.0)
    return float(np.sum(np.log1p(rr)) / max(len(rr) / 8760.0, 1e-12))


def main() -> dict:
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase14_looped_backtest")
    eng = BacktestEngine(panel=panel)
    acct = AccountConfig(10_000.0, "top30_pit")
    names = ["k1_c3_house_static", "k1_c3_house_static_2x",
             "looped10m_sft", "looped10m_sft_2x", "looped10m_rl", "looped10m_rl_2x"]
    out: dict[str, dict] = {}
    hourly: dict[str, np.ndarray] = {}
    for name in names:
        cfg = BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=False)
        res = eng.run(cfg)
        m = {k: res.metrics.get(k) for k in
             ["net_pnl_usdt", "monthly_comp_return_pct", "ann_log_growth", "net_sharpe",
              "max_drawdown_pct", "p_dd30_12m", "ruin", "conservation_err_usdt", "n_trades", "turnover_rt_per_yr"]}
        m = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()}
        m["ex_2023_03_ann_logg"] = _ex2023(res, panel)
        m["gate_10pct_safe"] = bool(m["monthly_comp_return_pct"] >= 10.0 and (m["p_dd30_12m"] or 1) < 0.05
                                     and m["ex_2023_03_ann_logg"] > 0)
        out[name] = m
        hourly[name] = res.hourly_net_r
        print(f"{name}: PnL={m['net_pnl_usdt']:+.2f} Mo={m['monthly_comp_return_pct']:+.2f}% SR={m['net_sharpe']:.2f} "
              f"DD={m['max_drawdown_pct']:.1f}% P30={m['p_dd30_12m']} ex23={m['ex_2023_03_ann_logg']:+.3f} gate={m['gate_10pct_safe']}", flush=True)
    # paired/improvement vs corresponding K1 anchor
    comp: dict[str, Any] = {}
    for name, anchor in [("looped10m_sft", "k1_c3_house_static"), ("looped10m_sft_2x", "k1_c3_house_static_2x"),
                         ("looped10m_rl", "k1_c3_house_static"), ("looped10m_rl_2x", "k1_c3_house_static_2x")]:
        d_pp = float(out[name]["monthly_comp_return_pct"] - out[anchor]["monthly_comp_return_pct"])
        a = float(out[anchor]["monthly_comp_return_pct"])
        rel = float(d_pp / a * 100.0) if a not in (0.0, float("inf")) else float("nan")
        diff_h = hourly[name] - hourly[anchor]
        comp[name] = {"vs_anchor": anchor, "monthly_pp_diff": d_pp, "monthly_rel_pct": rel,
                      "ann_logg_diff": float(out[name]["ann_log_growth"] - out[anchor]["ann_log_growth"]),
                      "mean_hourly_diff": float(np.mean(diff_h))}
    results = {"variants": out, "comparisons_vs_k1": comp,
               "any_gate_pass": bool(any(v["gate_10pct_safe"] for v in out.values()))}
    p = ROOT / "research/phase14/looped_backtest_results.json"
    p.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("WROTE", p)
    return results


if __name__ == "__main__":
    main()
