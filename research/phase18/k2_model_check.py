"""Measure the issue #10 acceptance numbers for the K2 model code (prints a small report).

Usage (from the repository root)::

    PYTHONPATH=src python research/phase18/k2_model_check.py

Reads only the unsealed hourly panel that is already in ``data/unsealed_panel`` (all timestamps
< 2025-01-01); no downloads, no training, no sealed data.
"""

from __future__ import annotations

import numpy as np
import torch

from trade.signals.k2_100m import (
    EXPECTED_DECISION_PARAMS,
    SIZE_NAMES,
    K2DecisionLayer,
    build_k2_model,
    parameter_report,
)


def _tiny(seed: int = 7, B: int = 1, N: int = 2, T: int = 2, K: int = 2, D: int = 4) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "chunk_x": torch.randn(B, N, T, K, 16, generator=g),
        "chunk_obs": torch.ones(B, N, T, K, dtype=torch.bool),
        "day_x": torch.randn(B, N, D, 12, generator=g),
        "day_obs": torch.ones(B, N, D, dtype=torch.bool),
        "event_x": torch.randn(B, D, 8, generator=g),
        "event_obs": torch.ones(B, D, dtype=torch.bool),
    }


def _md(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def main() -> None:
    print("== parameter counts (body = transformer blocks; input/output/decision additional) ==")
    for size in SIZE_NAMES:
        model = build_k2_model(size)
        rep = parameter_report(model)
        ax = rep["body_by_axis"]
        print(
            f"  {size:>4}: body={rep['body']:>11,}  "
            f"(time {ax['time']:,} | day {ax['day']:,} | cross {ax['cross']:,} | event {ax['event']:,})  "
            f"input={rep['input']:,}  output={rep['output']:,}  decision={rep['decision']:,}  "
            f"total={rep['total']:,}"
        )
        del model

    print("== causality on the 100m model (tiny windows; perturb the future, compare the past) ==")
    torch.manual_seed(20261228)
    model = build_k2_model("100m").eval()
    inp = _tiny(7)
    with torch.no_grad():
        base = model(**inp, return_states=True)
    a = _tiny(7)
    a["chunk_x"][:, :, 1] = torch.randn_like(a["chunk_x"][:, :, 1]) * 50.0
    a["chunk_obs"][:, :, 1] = ~a["chunk_obs"][:, :, 1]
    b = _tiny(7)
    b["day_x"][:, :, 2:] = torch.randn_like(b["day_x"][:, :, 2:]) * 50.0
    c = _tiny(7)
    c["event_x"][:, 2:] = torch.randn_like(c["event_x"][:, 2:]) * 50.0
    with torch.no_grad():
        oa, ob, oc = model(**a, return_states=True), model(**b, return_states=True), model(**c, return_states=True)
        ds0, tok0 = model.body.encode_time(inp["chunk_x"], inp["chunk_obs"])
        ds1, tok1 = model.body.encode_time(a["chunk_x"], a["chunk_obs"])
    K = inp["chunk_x"].shape[3]
    print(f"  time tokens  past (pos < K) max|d|={_md(tok0[:, :, :K], tok1[:, :, :K]):.3e}  changed (pos >= K)={_md(tok0[:, :, K:], tok1[:, :, K:]):.3e}")
    print(f"  day summary  past (day 0)  max|d|={_md(ds0[:, :, :1], ds1[:, :, :1]):.3e}  changed (day 1)={_md(ds0[:, :, 1:], ds1[:, :, 1:]):.3e}")
    print(f"  chunk future: day_states<3={_md(base['day_states'][:, :, :3], oa['day_states'][:, :, :3]):.3e}  z_day<3={_md(base['z_day'][:, :3], oa['z_day'][:, :3]):.3e}  changed z_day[3]={_md(base['z_day'][:, 3], oa['z_day'][:, 3]):.3e}")
    print(f"  day future:   day_states<2={_md(base['day_states'][:, :, :2], ob['day_states'][:, :, :2]):.3e}  z_day<2={_md(base['z_day'][:, :2], ob['z_day'][:, :2]):.3e}  changed z_day[2:]={_md(base['z_day'][:, 2:], ob['z_day'][:, 2:]):.3e}")
    print(f"  event future: event_states<2={_md(base['event_states'][:, :2], oc['event_states'][:, :2]):.3e}  z_day<2={_md(base['z_day'][:, :2], oc['z_day'][:, :2]):.3e}  changed z_day[3]={_md(base['z_day'][:, 3], oc['z_day'][:, 3]):.3e}")

    print("== coin-order permutation on the 100m model (5 slots, slot 4 inactive, perm=[3,0,4,1,2]) ==")
    inp5 = _tiny(21, B=1, N=5, T=2, K=2, D=3)
    inp5["day_obs"][0, 4, :] = False
    perm = torch.tensor([3, 0, 4, 1, 2])
    p5 = {
        "chunk_x": inp5["chunk_x"][:, perm], "chunk_obs": inp5["chunk_obs"][:, perm],
        "day_x": inp5["day_x"][:, perm], "day_obs": inp5["day_obs"][:, perm],
        "event_x": inp5["event_x"], "event_obs": inp5["event_obs"],
    }
    with torch.no_grad():
        o1 = model(**inp5)
        o2 = model(**p5)
    print(f"  z_day={_md(o1['z_day'][:, :, perm], o2['z_day']):.3e}  pretrain={_md(o1['pretrain'][:, :, perm], o2['pretrain']):.3e}  "
          f"rank={_md(o1['rank'][:, :, perm], o2['rank']):.3e}")

    print("== untrained decision layer vs K1 v2 target weights ==")
    dec = K2DecisionLayer(768).eval()
    print(f"  decision layer params = {EXPECTED_DECISION_PARAMS['100m']:,} (< 200,000), seed-determined synthetic weights below")
    g = torch.Generator().manual_seed(11)
    z = torch.randn(2, 8, 768, generator=g)
    w = torch.randn(2, 8, generator=g) * 0.5
    mask = torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        out = dec(z, w, coin_mask=mask)
    print(f"  synthetic w_k1: max|w_out - w_k1| = {_md(out['weights'], w):.3e}, coin_mult[0]={float(out['coin_mult'][0,0]):.9f}, port_mult={float(out['port_mult'][0]):.9f}")

    from trade.config import get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import build_signal_model
    from trade.portfolio.covariance import estimate_shrunk_covariance_ann
    from trade.portfolio.sizing import vol_norm_weights
    from trade.risk.stops import enforce_net_beta_cap

    panel = load_unsealed_panel()
    strat = get_strategy_preset("k1v2_adaptive_carry_2x")
    sig_model = build_signal_model(strat)
    lo = panel.sel_start_idx + 24 * 60
    days = np.flatnonzero(panel.is_day_00[lo:]) + lo
    for ti in (0, len(days) // 2, len(days) - 1):
        t = int(days[ti])
        assert int(panel.ts_ms[t]) < 1_735_689_600_000
        u_mask = panel.in_top30[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        sig_out = sig_model.signal_at(panel, t, np.flatnonzero(u_mask), panel.can_hold_next_top30)
        e_idxs = np.asarray(sig_out.idxs, dtype=np.int64)
        cov = estimate_shrunk_covariance_ann(
            panel.r_1h[max(0, t - 719) : t + 1, e_idxs],
            lambda_cov=strat.lambda_cov, sigma_ann_floor=strat.sigma_ann_floor,
        )
        w_k1 = vol_norm_weights(np.asarray(sig_out.signals, dtype=np.float64), sig_out.sigma_ann, cov, strat.sigma_target, strat.g_max)
        w_k1 = enforce_net_beta_cap(w_k1, strat.stop_config.net_cap, strat.g_max)
        zr = torch.randn(1, w_k1.size, 768, generator=torch.Generator().manual_seed(1000 + ti))
        k1 = torch.tensor(w_k1, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out_r = dec(zr, k1, coin_mask=torch.ones(1, w_k1.size, dtype=torch.bool))
        print(f"  real K1 v2 t={t} ({w_k1.size} coins, gross={float(np.abs(w_k1).sum()):.4f}): max|w_out - w_k1| = {_md(out_r['weights'], k1):.3e}")


if __name__ == "__main__":
    main()
