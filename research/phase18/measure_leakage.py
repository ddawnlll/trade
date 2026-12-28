"""Run every Phase 18 leakage probe and write the JSON summary (issue #8).

Usage (from the repo root, no secrets, no network, no GPU)::

    /home/quant/venv/bin/python research/phase18/measure_leakage.py

Probes:
  * A1  hourly-panel Phase 7 features (x12) -- future perturbation, cut in the
        selection window; past must stay bit-identical.
  * A2  same for build_house_features_16.
  * B   same perturbation with the cut *inside* the fit window: past outputs
        stay identical while the scaler (whose fit window includes rows after
        the cut) MUST move -- the sensitivity control for probe C.
  * C   the Phase 7 body scaler (mean/std, fit_end_ms) under future-only and
        inner scrambles.
  * D   K2-100M causal masks: corrupt the future halves of the chunk/day/event
        axes; early day/event representations must not move.
  * E   OI publication lag: a value stamped at t is invisible at t, visible at
        t + 5min (grid built by align_to_grid).
  * F   the planted-effect shuffle placebo (machinery self-check).

Output: ``research/phase18/leakage_summary.json`` plus a short stdout table.
Run time is dominated by the panel builds (each build makes several passes
over ~25k hours x 330 symbols); expect a few minutes on an idle machine and
limit BLAS threads if other work is running.
"""

from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from research.phase18.leakage import (  # noqa: E402
    SEALED_CUTOFF_MS,
    LeakageProbeError,
    ScalerFitRecord,
    scaler_fit_window,
    shuffle_breaks_superiority,
)

ATTRS = ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
         "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
         "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720")


def perturb_after(panel, cut_idx: int, factor: float = 5.0, offset: float = 123.0):
    pp = copy.copy(panel)
    for attr in ATTRS:
        arr = getattr(panel, attr).copy()
        arr[cut_idx + 1:] = arr[cut_idx + 1:] * factor + offset
        setattr(pp, attr, arr)
    return pp


def scramble_rows(panel, idx: np.ndarray, factor: float, offset: float):
    pp = copy.copy(panel)
    for attr in ("close", "quote_volume", "taker_buy_quote_volume", "premium_close",
                 "funding_per_h", "r_1h", "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720"):
        arr = getattr(panel, attr).copy()
        arr[idx] = arr[idx] * factor + offset
        setattr(pp, attr, arr)
    return pp


def equal_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def main() -> dict:
    from trade.data.panel import load_unsealed_panel
    from trade.signals.factors import build_daily_features_12
    from trade.signals.house_features import build_house_features_16

    summary: dict = {
        "issue": 8,
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
        "panel": "panel_v3 (unsealed < 2025-01-01); feature builders probed on the v1 slice",
        "notes": [],
    }
    panel = load_unsealed_panel(REPO / "data" / "unsealed_panel", split_version="v1")
    cut_t = int(panel.sel_start_idx + 24 * 60)
    while not panel.is_day_00[cut_t]:
        cut_t += 1
    cut_ms = int(panel.ts_ms[cut_t])
    print(f"[panel] {panel.ts_ms.shape} hours, pretrain_end={panel.ts_ms[panel.pretrain_end_idx]}, cut={cut_ms}", flush=True)

    pp = perturb_after(panel, cut_t)
    t0 = time.time()
    a12 = build_daily_features_12(panel, assert_ofi_centered=False)
    b12 = build_daily_features_12(pp, assert_ofi_centered=False)
    day = a12["day_idxs"]
    m = day <= cut_t
    xa, xb = a12["x_raw_daily"][m], b12["x_raw_daily"][m]
    eq = equal_mask(xa, xb)
    m2 = day > cut_t
    x, y = a12["x_raw_daily"][m2], b12["x_raw_daily"][m2]
    eq2 = equal_mask(x, y)
    summary["A1_body12_future_invariance"] = {
        "cut_idx": int(cut_t), "cut_ms": cut_ms,
        "equal_frac_le_cut": float(eq.mean()), "n_bad_le_cut": int((~eq).sum()),
        "std_maxdiff_le_cut": float(np.max(np.abs(
            a12["x_std_daily"][m].astype(np.float64) - b12["x_std_daily"][m].astype(np.float64)))),
        "equal_frac_gt_cut_sanity": float(eq2.mean()),
        "scaler_identical": bool(a12["scaler"]["mean"] == b12["scaler"]["mean"]
                                 and a12["scaler"]["std"] == b12["scaler"]["std"]),
        "build_seconds_x2": round(time.time() - t0, 1),
    }
    print("A1", summary["A1_body12_future_invariance"], flush=True)
    del b12
    gc.collect()

    t0 = time.time()
    a16 = build_house_features_16(panel, assert_ofi_centered=False)
    b16 = build_house_features_16(pp, assert_ofi_centered=False)
    xa, xb = a16["x_raw_daily"][m], b16["x_raw_daily"][m]
    eq = equal_mask(xa, xb)
    summary["A2_house16_future_invariance"] = {
        "equal_frac_le_cut": float(eq.mean()), "n_bad_le_cut": int((~eq).sum()),
        "std_maxdiff_le_cut": float(np.max(np.abs(
            a16["x_std_daily"][m].astype(np.float64) - b16["x_std_daily"][m].astype(np.float64)))),
        "build_seconds_x2": round(time.time() - t0, 1),
    }
    print("A2", summary["A2_house16_future_invariance"], flush=True)
    del b16, pp
    gc.collect()

    # B: cut INSIDE the fit window. Past outputs stay identical; the scaler
    # (fit on rows up to fit_end, which includes rows after the cut) MUST move
    # -- this is the sensitivity control for the C probes below.
    base = a12
    fit_end = int(base["scaler"]["fit_end_ms"])
    fit_end_idx = int(np.flatnonzero(panel.ts_ms <= fit_end)[-1])
    cut_b = int(panel.pretrain_start_idx + 24 * 90)
    while not panel.is_day_00[cut_b]:
        cut_b += 1
    pb = perturb_after(panel, cut_b)
    t0 = time.time()
    bb = build_daily_features_12(pb, assert_ofi_centered=False)
    mb = base["day_idxs"] <= cut_b
    xa, xb = base["x_raw_daily"][mb], bb["x_raw_daily"][mb]
    eqb = equal_mask(xa, xb)
    moves = (base["scaler"]["mean"] != bb["scaler"]["mean"]) or (base["scaler"]["std"] != bb["scaler"]["std"])
    summary["B_inside_fit_sensitivity_control"] = {
        "cut_idx": int(cut_b), "cut_ms": int(panel.ts_ms[cut_b]),
        "fit_end_ms": fit_end, "fit_end_idx": fit_end_idx,
        "past_equal_frac": float(eqb.mean()), "past_n_bad": int((~eqb).sum()),
        "scaler_moves": bool(moves),
        "build_seconds": round(time.time() - t0, 1),
    }
    print("B", summary["B_inside_fit_sensitivity_control"], flush=True)
    del bb, pb
    gc.collect()

    # C: scaler discipline on the production panel.
    train_end_ms = int(panel.ts_ms[panel.pretrain_end_idx])
    window_ok = scaler_fit_window(
        ScalerFitRecord("body12", int(base["day_ts_ms"][0]), fit_end, {}), train_end_ms=train_end_ms
    )
    idx_future = np.flatnonzero(panel.ts_ms > fit_end)
    ps = scramble_rows(panel, idx_future, 7.0, 456.0)
    s12 = build_daily_features_12(ps, assert_ofi_centered=False)
    future_unchanged = (s12["scaler"]["mean"] == base["scaler"]["mean"]
                        and s12["scaler"]["std"] == base["scaler"]["std"])
    del ps, s12
    gc.collect()
    idx_pre = np.flatnonzero(
        (panel.ts_ms > panel.ts_ms[panel.pretrain_start_idx]) & (panel.ts_ms <= fit_end)
    )
    pq = scramble_rows(panel, idx_pre, 7.0, 456.0)
    q12 = build_daily_features_12(pq, assert_ofi_centered=False)
    inner_moves = (q12["scaler"]["mean"] != base["scaler"]["mean"]) or (q12["scaler"]["std"] != base["scaler"]["std"])
    del pq, q12
    gc.collect()
    summary["C_body12_scaler"] = {
        "fit_slice": base["scaler"].get("fit_slice"),
        "fit_end_ms": fit_end, "fit_end_idx": fit_end_idx,
        "train_end_ms": train_end_ms,
        "window_ok": bool(window_ok),
        "future_scramble_unchanged": bool(future_unchanged),
        "inner_scramble_moves_control": bool(inner_moves),
    }
    print("C", summary["C_body12_scaler"], flush=True)

    # D: K2 causal masks.
    import torch
    from trade.signals.k2_100m import build_k2_model

    torch.manual_seed(20261227)
    model = build_k2_model("6m").eval()
    B, N, T, K, D = 1, 2, 2, 4, 8
    g = torch.Generator().manual_seed(20261227)
    chunk_x = torch.randn(B, N, T, K, 16, generator=g)
    chunk_obs = torch.ones(B, N, T, K, dtype=torch.bool)
    day_x = torch.randn(B, N, D, 12, generator=g)
    day_obs = torch.ones(B, N, D, dtype=torch.bool)
    event_x = torch.randn(B, D, 8, generator=g)
    event_obs = torch.ones(B, D, dtype=torch.bool)

    def run(cx, dx, ex):
        with torch.no_grad():
            out = model(cx, chunk_obs, dx, day_obs, ex, event_obs)
        return out["z_day"], out["event_states"]

    z1, e1 = run(chunk_x, day_x, event_x)
    cx2, dx2, ex2 = chunk_x.clone(), day_x.clone(), event_x.clone()
    cx2[:, :, :, K // 2:] = 999.0
    dx2[:, :, D // 2:] = 999.0
    ex2[:, D // 2:] = 999.0
    z2, e2 = run(cx2, dx2, ex2)
    summary["D_k2_causal_masks"] = {
        "z_day_early_maxdiff": float((z1[:, : D // 2] - z2[:, : D // 2]).abs().max().item()),
        "event_early_maxdiff": float((e1[:, : D // 2] - e2[:, : D // 2]).abs().max().item()),
        "z_day_late_maxdiff_sanity": float((z1[:, D // 2:] - z2[:, D // 2:]).abs().max().item()),
    }
    print("D", summary["D_k2_causal_masks"], flush=True)

    # E: OI publication lag.
    import pandas as pd
    from trade.data.open_interest import align_to_grid

    step = 300_000
    t0_oi = 1672531200000
    df = pd.DataFrame({
        "create_time_ms": [t0_oi, t0_oi + step, t0_oi + 2 * step],
        "sum_open_interest": [1.0, 2.0, 3.0],
        "sum_open_interest_value": [10.0, 20.0, 30.0],
        "count_toptrader_long_short_ratio": [1.1, 1.2, 1.3],
        "sum_toptrader_long_short_ratio": [1.0, 1.0, 1.0],
        "count_long_short_ratio": [0.9, 0.9, 0.9],
        "sum_taker_long_short_vol_ratio": [1.0, 1.0, 1.0],
    })
    grid = align_to_grid(df, t0_oi, t0_oi + 4 * step)
    got = grid["sum_open_interest"].to_numpy(dtype=np.float64)
    summary["E_open_interest_lag"] = {
        "visible_at_own_stamp": bool(np.isfinite(got[0])),
        "grid_values": [None if not np.isfinite(v) else float(v) for v in got],
        "obs_times": [int(v) for v in grid["obs_time_ms"].to_numpy()[:4]],
    }
    print("E", summary["E_open_interest_lag"], flush=True)

    # F: planted-effect shuffle placebo.
    rng = np.random.default_rng(8)
    n = 480
    frame = pd.DataFrame({
        "ts_ms": 1609459200000 + np.arange(n, dtype=np.int64) * 3_600_000,
        "close": 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n))),
        "quote_volume": rng.uniform(100.0, 1000.0, n),
    })
    try:
        summary["F_shuffle_planted"] = shuffle_breaks_superiority(
            frame, ts_col="ts_ms", signal_col="close", target_col="planted_target"
        )
    except LeakageProbeError as exc:
        summary["F_shuffle_planted"] = {"error": str(exc)}
    print("F", summary["F_shuffle_planted"], flush=True)

    verdicts = {
        "A1_future_invariance": summary["A1_body12_future_invariance"]["equal_frac_le_cut"] == 1.0,
        "A2_future_invariance": summary["A2_house16_future_invariance"]["equal_frac_le_cut"] == 1.0,
        "C_scaler_window_and_future": bool(
            summary["C_body12_scaler"]["window_ok"]
            and summary["C_body12_scaler"]["future_scramble_unchanged"]
            and summary["C_body12_scaler"]["inner_scramble_moves_control"]
        ),
        "D_k2_causal": summary["D_k2_causal_masks"]["z_day_early_maxdiff"] == 0.0
                         and summary["D_k2_causal_masks"]["event_early_maxdiff"] == 0.0,
        "E_oi_lag": summary["E_open_interest_lag"]["visible_at_own_stamp"] is False,
        "F_shuffle_planted": "error" not in summary["F_shuffle_planted"],
    }
    summary["verdicts"] = verdicts
    summary["all_passed"] = bool(all(verdicts.values()))
    out = REPO / "research" / "phase18" / "leakage_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[summary] all_passed={summary['all_passed']} verdicts={verdicts}")
    print(f"[summary] wrote {out}")
    return summary


if __name__ == "__main__":
    main()
