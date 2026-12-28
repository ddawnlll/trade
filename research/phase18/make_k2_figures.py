"""Generate the issue #10 figures under ``research/phase18/figures/`` from measured numbers.

Usage (from the repository root)::

    PYTHONPATH=src python research/phase18/make_k2_figures.py

Every plotted value is computed here by running the model code in this checkout (no numbers
are typed in by hand).  Reads only the unsealed hourly panel already in ``data/unsealed_panel``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k2_model_check import _md, _tiny  # noqa: E402

from trade.signals.k2_100m import SIZE_NAMES, K2DecisionLayer, build_k2_model, parameter_report  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, GREEN, AMBER, GREY = "#34495e", "#1f77b4", "#2e8b57", "#d29922", "#8b949e"


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path, f"({path.stat().st_size / 1024:.0f} KB)")


def params_figure() -> None:
    reports = {}
    for size in SIZE_NAMES:
        m = build_k2_model(size)
        reports[size] = parameter_report(m)
        del m
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    rep = reports["100m"]
    axes_names = ["time (8 blocks)", "day (2 blocks)", "cross-coin (3 blocks)", "event (1 block)"]
    vals = [rep["body_by_axis"][k] / 1e6 for k in ("time", "day", "cross", "event")]
    bars = ax1.bar(axes_names, vals, color=[NAVY, TEAL, GREEN, AMBER], width=0.62)
    for b, key in zip(bars, ("time", "day", "cross", "event")):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{rep['body_by_axis'][key]:,}",
                 ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, 66)
    ax1.set_ylabel("parameters (millions)")
    ax1.set_title("K2-100M body = 14 blocks, measured", fontsize=11, loc="left", fontweight="bold")
    ax1.tick_params(axis="x", labelrotation=18, labelsize=8.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)

    sizes = list(SIZE_NAMES)
    body = [reports[s]["body"] / 1e6 for s in sizes]
    bars2 = ax2.bar(sizes, body, color=[GREY, TEAL, NAVY], width=0.55)
    for b, s in zip(bars2, sizes):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{reports[s]['body']:,}",
                 ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("body parameters (millions)")
    ax2.set_title("one code: 6M / 25M / 100M bodies, measured", fontsize=11, loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.03,
             f"100m extras: input encoders {rep['input']:,} | output heads {rep['output']:,} | "
             f"decision layer {rep['decision']:,} (< 200,000) | model total {rep['total']:,}",
             fontsize=8.5, color="#57606a")
    fig.tight_layout()
    _save(fig, "issue-10-params.png")


def identity_figure() -> None:
    dec = K2DecisionLayer(768).eval()
    labels, diffs = [], []
    g = torch.Generator().manual_seed(11)
    z = torch.randn(2, 8, 768, generator=g)
    w = torch.randn(2, 8, generator=g) * 0.5
    mask = torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        out = dec(z, w, coin_mask=mask)
    labels.append("synthetic\nw_k1")
    diffs.append(_md(out["weights"], w))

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
        w_k1 = vol_norm_weights(np.asarray(sig_out.signals, dtype=np.float64), sig_out.sigma_ann, cov,
                                strat.sigma_target, strat.g_max)
        w_k1 = enforce_net_beta_cap(w_k1, strat.stop_config.net_cap, strat.g_max)
        k1 = torch.tensor(w_k1, dtype=torch.float32).unsqueeze(0)
        zr = torch.randn(1, w_k1.size, 768, generator=torch.Generator().manual_seed(1000 + ti))
        with torch.no_grad():
            out_r = dec(zr, k1, coin_mask=torch.ones(1, w_k1.size, dtype=torch.bool))
        import datetime as _dt
        day = _dt.datetime.fromtimestamp(int(panel.ts_ms[t]) / 1000, tz=_dt.timezone.utc).strftime("%Y-%m-%d")
        labels.append(f"K1 v2\n{day}")
        diffs.append(_md(out_r["weights"], k1))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.bar(labels, diffs, color=[TEAL, NAVY, NAVY, NAVY], width=0.6)
    ax.set_yscale("log")
    ax.axhline(1e-6, color=AMBER, ls="--", lw=1.5)
    ax.text(len(labels) - 0.45, 1.15e-6, "acceptance 1e-6", color=AMBER, fontsize=9, ha="right")
    for b, v in zip(bars, diffs):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.5, f"{v:.2e}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(1e-9, 5e-6)
    ax.set_ylabel("max |w_out - w_K1v2|  (log scale)")
    ax.set_title("Untrained decision layer reproduces K1 v2 weights, measured", fontsize=11, loc="left",
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "issue-10-identity.png")


def permutation_figure() -> None:
    torch.manual_seed(20261228)
    model = build_k2_model("100m").eval()
    inp = _tiny(21, B=1, N=5, T=2, K=2, D=3)
    inp["day_obs"][0, 4, :] = False
    perm = torch.tensor([3, 0, 4, 1, 2])
    p = {
        "chunk_x": inp["chunk_x"][:, perm], "chunk_obs": inp["chunk_obs"][:, perm],
        "day_x": inp["day_x"][:, perm], "day_obs": inp["day_obs"][:, perm],
        "event_x": inp["event_x"], "event_obs": inp["event_obs"],
    }
    with torch.no_grad():
        k1 = torch.randn(1, 5, generator=torch.Generator().manual_seed(22)) * 0.4
        k1[0, 4] = 0.0
        a = model(**inp, k1_weights=k1)
        b = model(**p, k1_weights=k1[:, perm])
    vals = [
        _md(a["z_day"][:, :, perm], b["z_day"]),
        _md(a["pretrain"][:, :, perm], b["pretrain"]),
        _md(a["rank"][:, :, perm], b["rank"]),
        _md(a["decision"]["weights"][:, perm], b["decision"]["weights"]),
    ]
    names = ["z_day", "pretrain", "rank", "decision weights"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    floor = 1e-9
    bars = ax.bar(names, [max(v, floor) for v in vals], color=[NAVY, TEAL, GREEN, AMBER], width=0.58)
    ax.set_yscale("log")
    ax.axhline(1e-5, color="#c0392b", ls="--", lw=1.5)
    ax.text(3.45, 1.15e-5, "test tolerance 1e-5", color="#c0392b", fontsize=9, ha="right")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, max(v, floor) * 1.6, f"{v:.2e}",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(floor, 5e-5)
    ax.set_ylabel("max |f(perm(x)) - perm(f(x))|  (log scale)")
    ax.set_title("Coin-order permutation, 100M model (5 slots, 1 inactive), measured", fontsize=10.5,
                 loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "issue-10-permutation.png")


if __name__ == "__main__":
    params_figure()
    identity_figure()
    permutation_figure()
