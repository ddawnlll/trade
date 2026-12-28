"""Run the Phase 18 LightGBM comparator (issue #9) across the three exam rounds.

Usage (from the work folder):
    PYTHONPATH=src:. /home/quant/venv/bin/python research/phase18/run_lgbm_rounds.py \
        --minute-root /home/quant/data/phase18_1m \
        --oi-root /home/quant/data/phase18_metrics \
        --panel-dir data/panel_v3 \
        --out research/phase18/lgbm_results.json

Protocol (locked in ``research/phase18/lgbm.py``): frozen K1 v2 decision
stack (engine, costs, universe, account) reused unchanged; only the daily
signal comes from LightGBM.  Both branches (OI closed / OI open) are run for
every round; trial accounting is written into the JSON (one ``run_round``
call = one trial) so the total can be transcribed into
``research/phase18/trial_ledger.md``.

Research only: no orders, no keys, nothing dated >= 2025-01-01; outputs are
metrics + yearly hourly-return series (npz), side by side with the frozen
K1 v2 baseline stitched Sharpe (1.4880 ref, recomputed here on the same
panel via ``run_k1v2_baseline``).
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

from trade.data.panel import load_unsealed_panel  # noqa: E402

from research.phase18 import lgbm  # noqa: E402
from research.phase18.exam import (  # noqa: E402
    K1V2_STITCHED_SHARPE_REF,
    ROUNDS,
    annualized_sharpe,
    run_k1v2_baseline,
    stitched,
)


def _finite_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-dir", type=Path, default=Path("data/panel_v3"))
    ap.add_argument("--minute-root", type=Path, default=Path("/home/quant/data/phase18_1m"))
    ap.add_argument("--oi-root", type=Path, default=Path("/home/quant/data/phase18_metrics"))
    ap.add_argument("--out", type=Path, default=Path("research/phase18/lgbm_results.json"))
    ap.add_argument("--npz-out", type=Path, default=Path("research/phase18/lgbm_hourly.npz"))
    ap.add_argument("--rounds", type=str, default="1,2,3", help="comma list of round indices")
    ap.add_argument("--branches", type=str, default="no_oi,with_oi", help="comma list: no_oi,with_oi")
    ap.add_argument("--skip-baseline", action="store_true", help="reuse saved baseline if present")
    args = ap.parse_args(argv)

    round_idx = [int(x) for x in args.rounds.split(",") if x.strip()]
    branches = [x.strip() for x in args.branches.split(",") if x.strip()]
    use_oi_map = {"no_oi": False, "with_oi": True}

    t0 = time.time()
    print(f"[lgbm] loading panel_v3 from {args.panel_dir} ...", flush=True)
    panel = load_unsealed_panel(args.panel_dir, split_version="v3")
    print(f"[lgbm] panel T={len(panel.ts_ms)} N={len(panel.symbols)} "
          f"({time.time()-t0:.0f}s); max ts={int(panel.ts_ms.max())} < 1735689600000", flush=True)

    # ---- frozen K1 v2 baseline (same panel, same engine) ------------------- #
    baseline_path = args.out.with_name("k1v2_baseline_2022_2024.json")
    if args.skip_baseline and baseline_path.exists():
        base = run_k1v2_baseline(panel)
        print("[lgbm] baseline recomputed (skip_baseline ignored for series)", flush=True)
    else:
        base = run_k1v2_baseline(panel)
    base_stitched = stitched(base.yearly_1x)
    base_sharpe = float(annualized_sharpe(base_stitched))
    print(f"[lgbm] K1 v2 stitched Sharpe={base_sharpe:.6f} "
          f"(ref {K1V2_STITCHED_SHARPE_REF:.6f}, diff={base_sharpe-K1V2_STITCHED_SHARPE_REF:+.2e})", flush=True)

    results: dict[str, Any] = {
        "issue": 9,
        "protocol": "exam.ROUNDS (3 rounds, 7-day gap); inner selection last 6mo of train; "
                    "frozen K1 v2 engine/costs; LightGBM signal only",
        "baseline": {
            "preset": "k1v2_adaptive_carry_2x",
            "stitched_sharpe_1x": base_sharpe,
            "stitched_sharpe_2x_cost": float(annualized_sharpe(stitched(base.yearly_2x))),
            "reference_sharpe_phase17": K1V2_STITCHED_SHARPE_REF,
            "per_year_sharpe_1x": {str(y): _finite_float(annualized_sharpe(base.yearly_1x[y])) for y in base.yearly_1x},
        },
        "n_trials": 0,
        "branches": {},
    }
    hourly_store: dict[str, np.ndarray] = {}
    for y in (2022, 2023, 2024):
        hourly_store[f"k1v2_{y}_1x"] = base.yearly_1x[y]
        hourly_store[f"k1v2_{y}_2x"] = base.yearly_2x[y]

    trial_no = 0
    for br in branches:
        use_oi = use_oi_map[br]
        results["branches"][br] = {"use_oi": use_oi, "rounds": {}}
        print(f"[lgbm] branch={br}: assembling features ...", flush=True)
        feats = lgbm._assemble_features(
            panel, minute_root=args.minute_root,
            oi_root=args.oi_root if use_oi else None, use_oi=use_oi,
        )
        for rnd in ROUNDS:
            if rnd.index not in round_idx:
                continue
            trial_no += 1
            print(f"[lgbm] branch={br} round={rnd.index} test={rnd.test_year} "
                  f"(trial {trial_no}) ...", flush=True)
            tr0 = time.time()
            res = lgbm.run_round(
                panel, rnd,
                minute_root=args.minute_root,
                oi_root=args.oi_root if use_oi else None,
                use_oi=use_oi,
                features=feats,
            )
            summ = lgbm.summarize_result(res)
            summ["trial"] = trial_no
            summ["seconds"] = round(float(time.time() - tr0), 1)
            results["branches"][br]["rounds"][str(rnd.test_year)] = summ
            hourly_store[f"lgbm_{br}_{rnd.test_year}_1x"] = res.hourly_net_r_1x
            hourly_store[f"lgbm_{br}_{rnd.test_year}_2x"] = res.hourly_net_r_2x
            print(f"[lgbm]   sharpe1x={summ['sharpe_1x']:.4f} "
                  f"sharpe2x={summ['sharpe_2x_cost']:.4f} "
                  f"maxdd={summ['max_dd_pct_1x']:.2f}% liq={summ['liquidations_1x']} "
                  f"({summ['seconds']}s)", flush=True)

        # stitched branch summary
        yearly = {int(y): hourly_store[f"lgbm_{br}_{y}_1x"] for y in (2022, 2023, 2024)
                  if f"lgbm_{br}_{y}_1x" in hourly_store}
        if len(yearly) == 3:
            from research.phase18.exam import summarize_stitched
            s = summarize_stitched(stitched(yearly))
            results["branches"][br]["stitched"] = {
                "sharpe_1x": _finite_float(s["net_sharpe"]),
                "max_dd_pct": _finite_float(s["max_drawdown_pct"]),
                "monthly_comp_pct": _finite_float(s["monthly_comp_return_pct"]),
            }

    results["n_trials"] = trial_no
    results["wall_seconds"] = round(float(time.time() - t0), 1)
    results["inputs"] = {
        "panel_dir": str(args.panel_dir),
        "minute_root": str(args.minute_root),
        "oi_root": str(args.oi_root),
        "panel_max_ts_ms": int(panel.ts_ms.max()),
        "sealed_cutoff_ms": lgbm.SEALED_CUTOFF_MS,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    np.savez_compressed(args.npz_out, **hourly_store)
    print(f"[lgbm] wrote {args.out} and {args.npz_out}; trials={trial_no}; "
          f"wall={results['wall_seconds']}s", flush=True)
    print(json.dumps({
        "baseline_stitched_sharpe": base_sharpe,
        "branches": {
            br: results["branches"][br].get("stitched") for br in branches
        },
        "n_trials": trial_no,
    }, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
