"""Issue #17 runner: risk tiers from the frozen K1 v2 daily returns.

Usage (from the work folder, on Modal via ``python``):
    PYTHONPATH=src:. python research/phase18/run_risk_tiers.py \
        --panel-dir data/panel_v3 \
        --out research/phase18/risk_tiers_2022_2024.json \
        [--skip-engine] [--n-paths 10000]

Outputs measured numbers only (JSON).  Report only: no live/paper setting
is read or changed; the engine layer is a research-only preset clone.
Nothing dated >= 2025-01-01 is read (the Phase 17 raw series ends
2024-12-31; the panel guard refuses >= 2025-01-01).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase18 import risk_tiers as rt  # noqa: E402
from research.phase18.exam import baseline_from_phase17_raw, stitched  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-dir", type=Path, default=Path("data/panel_v3"))
    ap.add_argument("--raw17", type=Path, default=Path("research/phase17/walkforward_raw_results.json"))
    ap.add_argument("--out", type=Path, default=Path("research/phase18/risk_tiers_2022_2024.json"))
    ap.add_argument("--n-paths", type=int, default=rt.BOOT_N_PATHS)
    ap.add_argument("--skip-engine", action="store_true", help="bootstrap only (engine layer needs the panel)")
    args = ap.parse_args(argv)

    t0 = time.time()
    base = baseline_from_phase17_raw(args.raw17)
    hourly_1x = stitched(base.yearly_1x)
    hourly_2x = stitched(base.yearly_2x)
    daily_1x = rt.daily_log_returns(hourly_1x)
    daily_2x = rt.daily_log_returns(hourly_2x)
    base_vol = rt.realised_annual_vol_daily(daily_1x)
    specs = rt.tier_specs(base_vol)

    engine_out: dict | None = None
    gross_by_tier: dict[float, float] = {}
    if not args.skip_engine:
        from trade.data.panel import load_unsealed_panel

        print(f"[risk-tiers] loading panel_v3 from {args.panel_dir} ...", flush=True)
        panel = load_unsealed_panel(args.panel_dir, split_version="v3")
        print(
            f"[risk-tiers] panel T={len(panel.ts_ms)} N={len(panel.symbols)} "
            f"({time.time()-t0:.0f}s); max ts={int(panel.ts_ms.max())} < 1735689600000",
            flush=True,
        )
        engine_out = rt.run_engine_tiers(panel, specs)
        for key, tier in engine_out["tiers"].items():
            v = float(tier["vol_target"])
            # Achieved peak gross is the conservative liquidation input;
            # fall back to the cap only if the engine never traded.
            gross_by_tier[v] = float(tier["max_gross_hourly_achieved"] or tier["g_max_cap"])
        print(f"[risk-tiers] engine tiers done ({time.time()-t0:.0f}s)", flush=True)
    else:
        gross_by_tier = {s.vol_target: float(s.g_max) for s in specs}
        print("[risk-tiers] --skip-engine: bootstrap layer uses tier caps as gross", flush=True)

    rows = rt.sharpe_stress_table(daily_1x, gross_by_tier=gross_by_tier, n_paths=args.n_paths, seed=rt.BOOT_SEED)
    cost2x_rows = rt.sharpe_stress_table(daily_2x, gross_by_tier=gross_by_tier, n_paths=args.n_paths, seed=rt.BOOT_SEED)

    out = {
        "issue": 17,
        "preset_base": "k1v2_adaptive_carry_2x",
        "account_usdt": 10_000.0,
        "universe": "top30_pit",
        "panel_split_version": "v3",
        "sealed_cutoff": "2025-01-01 00:00:00Z (no data >= cutoff was read)",
        "base_series": {
            "source": "research/phase17/walkforward_raw_results.json (V2_E2_off test_2022/2023/2024, hourly net r)",
            "n_hours": int(len(hourly_1x)),
            "n_days": int(len(daily_1x)),
            "daily_ann_vol_sqrt365": float(base_vol),
            "daily_sharpe_sqrt365": float(rt.annualised_sharpe_daily(daily_1x)),
            "daily_sharpe_sqrt365_cost2x": float(rt.annualised_sharpe_daily(daily_2x)),
            "hourly_sharpe_sqrt8760_ref": 1.4880458191662016,
        },
        "bootstrap_protocol": {
            "method": "circular block bootstrap of daily log returns",
            "block_days": rt.BOOT_BLOCK_DAYS,
            "n_paths": int(args.n_paths),
            "seed": rt.BOOT_SEED,
            "horizon_days": rt.HORIZON_DAYS,
            "mmr_blend": rt.MMR_BLEND,
            "sharpe_stress_frac": rt.SHARPE_STRESS_FRAC,
            "gross_source": "engine achieved max_gross_hourly (fallback: tier g_max cap)" if not args.skip_engine else "tier g_max cap (--skip-engine)",
            "breaker_in_bootstrap": "not modelled (disclosed); engine layer breaker disabled by design",
        },
        "cost1x": rows,
        "cost2x_sensitivity": cost2x_rows,
        "engine_layer": engine_out,
        "report_only": True,
        "runtime_s": float(time.time() - t0),
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[risk-tiers] wrote {args.out} ({time.time()-t0:.0f}s)", flush=True)
    # Compact console table (measured values only).
    for r in rows:
        b, s = r["base"], r["sharpe_minus25pct"]
        print(
            f"vol={r['vol_target']:.0%} gross={r['gross_used']:.2f} "
            f"med={b['median_return_pct']:.1f}% medDD={b['median_max_dd_pct']:.1f}% "
            f"P50={b['p_dd50_pct']:.2f}% Pliq={b['p_ruin_liq_pct']:.2f}% "
            f"| stress med={s['median_return_pct']:.1f}% P50={s['p_dd50_pct']:.2f}% Pliq={s['p_ruin_liq_pct']:.2f}%",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
