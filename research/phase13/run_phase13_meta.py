"""Phase 13 — Trade-episode meta-labeling on the K1 (C3 + wide stop + CPPI) anchor.

Venue-agnostic runner (local debug / Modal final run produce identical, deterministic results):
  1. Reproduce K1 anchor on Pre-train + Selection (record fills + recorded daily signals).
  2. Reconstruct episodes from fill_events (gross via fill-price telescoping, funding via
     per-coin cumulative settlement series, costs from fill extra_cost) and reconcile vs engine PnL.
  3. Train meta-models (logistic / HistGBM) on Pre-train episodes (80/20 chronological, 3d purge):
     predict P(net episode PnL > 0). Threshold chosen on internal Val only.
  4. Pretrain screen: gated K1 must beat anchor ann_log_growth on Pre-train, else KILL (no Selection look).
  5. If screen passes: gated Selection at 1x/2x vs K1 anchors (paired hourly diffs).

Locked by research/phase13/phase13_preregistration.md (SHA-256). Zero OI, final slice sealed.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset  # noqa: E402
from trade.data.panel import load_unsealed_panel  # noqa: E402
from trade.data.splits import assert_unsealed  # noqa: E402
from trade.engine.backtest import BacktestEngine, build_signal_model  # noqa: E402
from trade.signals.factors import build_daily_features_12  # noqa: E402

SEED = 20261211
FEATURE_NAMES = [
    "s_base", "abs_s", "flip_flag", "prev20_mean_netr", "funding_per_h", "premium_close",
    "sigma_720", "tier_half_spread_bps", "hour_of_day",
    "core_s_E6", "core_s_BTC_E6", "core_s_ofi_z", "core_s_prem_slope", "core_s_crowd_damp", "core_s_vol_regime",
]
CKPT_DIR = ROOT / "research" / "phase13" / "checkpoints"


class RecordingWrapper:
    """Delegate to a base signal model while recording every (bar, coin) signal value."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.name = getattr(base, "name", "recording")
        self.record: dict[int, dict[int, float]] = {}

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray):
        out = self.base.signal_at(panel, t, u_idxs, can_hold_all)
        m = {int(g): float(s) for g, s in zip(out.idxs, out.signals)}
        self.record[int(t)] = m
        return out


def _cum_funding(panel: Any) -> np.ndarray:
    """Per-coin cumulative funding coefficient sum_t settle*rate*mark_close (nan->0)."""
    fr = np.where(panel.funding_settles & np.isfinite(panel.funding_event_rate), panel.funding_event_rate, 0.0)
    mc = np.where(np.isfinite(panel.mark_close), panel.mark_close, 0.0)
    return np.cumsum(fr * mc, axis=0)


def reconstruct_episodes(panel: Any, fills: list[tuple], end_bar: int) -> list[dict[str, Any]]:
    ts_to_bar = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    cum_f = _cum_funding(panel)
    n_sym = len(panel.symbols)
    qty = np.zeros(n_sym)
    last_px = np.full(n_sym, np.nan)
    last_bar = np.full(n_sym, -1, dtype=np.int64)
    open_ep: dict[int, dict[str, Any]] = {}
    closed: list[dict[str, Any]] = []

    def _close(g: int, exit_bar: int, exit_px: float, open_at_end: bool = False) -> None:
        ep = open_ep.pop(g)
        ep["exit_bar"] = int(exit_bar)
        ep["exit_px"] = float(exit_px)
        ep["open_at_end"] = bool(open_at_end)
        ep["net_usdt"] = ep["gross"] + ep["fund"] - ep["cost"]
        ep["net_r"] = float(np.clip(ep["net_usdt"] / max(ep["entry_notional"], 1e-9), -1.0, 1.0))
        closed.append(ep)

    for ts_ns, g_np, px, new_qty, cost in fills:
        g = int(g_np)
        t_ms = int(ts_ns) // 1_000_000
        tbar = ts_to_bar.get(t_ms)
        if tbar is None:
            continue
        old_q = float(qty[g])
        if g in open_ep and np.isfinite(last_px[g]):
            open_ep[g]["gross"] += old_q * (float(px) - float(last_px[g]))
            open_ep[g]["fund"] -= old_q * float(cum_f[tbar, g] - cum_f[last_bar[g], g]) if last_bar[g] >= 0 else 0.0
        dq = float(new_qty) - old_q
        if abs(dq) > 1e-12:
            if g in open_ep and old_q != 0.0 and float(new_qty) * old_q < 0.0:
                close_frac = min(abs(old_q) / abs(dq), 1.0)
                open_ep[g]["cost"] += float(cost) * close_frac
                _close(g, tbar, float(px))
                open_ep[g] = {"coin": g, "entry_bar": int(tbar), "entry_px": float(px),
                              "entry_notional": abs(float(new_qty)) * float(px),
                              "direction": float(np.sign(new_qty)), "gross": 0.0, "fund": 0.0,
                              "cost": float(cost) * (1.0 - close_frac)}
            elif float(new_qty) == 0.0 and g in open_ep:
                open_ep[g]["cost"] += float(cost)
                _close(g, tbar, float(px))
            elif old_q == 0.0:
                open_ep[g] = {"coin": g, "entry_bar": int(tbar), "entry_px": float(px),
                              "entry_notional": abs(float(new_qty)) * float(px),
                              "direction": float(np.sign(new_qty)), "gross": 0.0, "fund": 0.0,
                              "cost": float(cost)}
            elif g in open_ep:
                open_ep[g]["cost"] += float(cost)
        qty[g] = float(new_qty)
        last_px[g] = float(px)
        last_bar[g] = int(tbar)
    for g, ep in list(open_ep.items()):
        if np.isfinite(last_px[g]) and last_bar[g] >= 0:
            ep["gross"] += float(qty[g]) * (float(panel.p_fill[end_bar, g]) - float(last_px[g])) \
                if np.isfinite(panel.p_fill[end_bar, g]) else 0.0
            ep["fund"] -= float(qty[g]) * float(cum_f[end_bar, g] - cum_f[last_bar[g], g])
        _close(g, end_bar, float(panel.p_fill[end_bar, g]) if np.isfinite(panel.p_fill[end_bar, g]) else float(last_px[g]), open_at_end=True)
    closed.sort(key=lambda e: (e["entry_bar"], e["coin"]))
    return closed


def _prev_stats(episodes_sorted: list[dict[str, Any]], g: int, entry_bar: int) -> tuple[float, float, float]:
    """(prev20 mean net_r of episodes closed before entry_bar, flip_flag vs prev episode direction, has_prev)."""
    prev_closed = [e for e in episodes_sorted if e["coin"] == g and e["exit_bar"] < entry_bar]
    if not prev_closed:
        return float("nan"), 0.0, 0.0
    last20 = prev_closed[-20:]
    prev_dir = float(last20[-1]["direction"])
    return float(np.mean([e["net_r"] for e in last20])), prev_dir, 1.0


def episode_features(panel, daily, rec, episodes_sorted, ep) -> np.ndarray:
    g = int(ep["coin"]); t = int(ep["entry_bar"])
    ts_to_day = daily["_ts_to_day"]
    drow = ts_to_day.get(int(panel.ts_ms[t]))
    core = daily["x_core_daily"][drow, g] if drow is not None else np.full(8, np.nan)
    s_base = rec.get(t, {}).get(g, float("nan"))
    prev20, prev_dir, _ = _prev_stats(episodes_sorted, g, t)
    flip = 1.0 if (np.isfinite(prev_dir) and prev_dir != 0.0 and float(ep["direction"]) != prev_dir) else 0.0
    tier_hs = float(panel.tier_half_spread_bps[t, g]) if hasattr(panel, "tier_half_spread_bps") else float("nan")
    vals = [
        s_base, abs(s_base) if np.isfinite(s_base) else float("nan"), flip, prev20,
        float(panel.funding_per_h[t, g]), float(panel.premium_close[t, g]), float(panel.sigma_720[t, g]),
        tier_hs, float((int(panel.ts_ms[t]) // 3_600_000) % 24),
        float(core[0]), float(core[1]), float(core[4]), float(core[5]), float(core[6]), float(core[7]),
    ]
    return np.asarray(vals, dtype=np.float64)


def _metrics_subset(res: Any) -> dict[str, Any]:
    m = res.metrics
    keys = ["net_pnl_usdt", "monthly_comp_return_pct", "ann_log_growth", "net_sharpe",
            "max_drawdown_pct", "ruin", "p_dd30_12m", "conservation_err_usdt", "n_trades"]
    out = {k: (float(m[k]) if isinstance(m.get(k), (int, float, np.floating)) else m.get(k)) for k in keys if k in m}
    out["ok"] = True
    return out


def _summarize(res: Any) -> dict[str, Any]:
    return _metrics_subset(res)


def main() -> dict[str, Any]:
    t0 = time.time()
    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase13_meta")
    daily = build_daily_features_12(panel, assert_ofi_centered=False)
    daily["_ts_to_day"] = {int(ts): i for i, ts in enumerate(daily["day_ts_ms"])}
    engine = BacktestEngine(panel=panel)
    acct10k = AccountConfig(10_000.0, "top30_pit")
    k1_cfg = get_strategy_preset("k1_c3_house_static")
    wrapper = RecordingWrapper(build_signal_model(k1_cfg))

    results: dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "feature_names": FEATURE_NAMES}
    anchors: dict[str, Any] = {}
    all_episodes: list[dict[str, Any]] = []
    anchor_runs: dict[str, Any] = {}
    for slice_name, preset_name in [("pretrain", "k1_c3_house_static"), ("selection", "k1_c3_house_static"),
                                    ("selection2x", "k1_c3_house_static_2x")]:
        sl = "pretrain" if slice_name == "pretrain" else "selection"
        cfg = BacktestConfig(strategy=get_strategy_preset(preset_name), account=acct10k, slice_name=sl, skip_mc=True)
        res = engine.run(cfg, signal_model=wrapper, record_fills=True)
        anchor_runs[slice_name] = res
        anchors[slice_name] = _summarize(res)
        if slice_name in ("pretrain", "selection"):
            end_bar = panel.pretrain_end_idx if sl == "pretrain" else panel.sel_end_idx
            eps = reconstruct_episodes(panel, res.fill_events or [], int(end_bar))
            for e in eps:
                e["slice"] = sl
            all_episodes.extend(eps)
            recon_net = float(sum(e["net_usdt"] for e in eps))
            results[f"recon_{sl}"] = {"episode_net_sum": recon_net,
                                      "engine_net_pnl": float(res.metrics["net_pnl_usdt"]),
                                      "diff": recon_net - float(res.metrics["net_pnl_usdt"]),
                                      "n_episodes": len(eps), "n_open_at_end": int(sum(e["open_at_end"] for e in eps))}
    results["anchors"] = anchors
    all_episodes.sort(key=lambda e: (e["entry_bar"], e["coin"]))

    # ---- episode dataset (pretrain, closed only) ----
    pre_eps = [e for e in all_episodes if e["slice"] == "pretrain" and not e["open_at_end"]]
    X = np.array([episode_features(panel, daily, wrapper.record, all_episodes, e) for e in pre_eps])
    y = np.array([1.0 if e["net_usdt"] > 0 else 0.0 for e in pre_eps])
    netr = np.array([e["net_r"] for e in pre_eps])
    nets = np.array([e["net_usdt"] for e in pre_eps])
    entry_ts = np.array([int(panel.ts_ms[e["entry_bar"]]) for e in pre_eps], dtype=np.int64)
    order = np.argsort(entry_ts, kind="stable")
    X, y, netr, nets, entry_ts = X[order], y[order], netr[order], nets[order], entry_ts[order]
    pre_eps = [pre_eps[i] for i in order]
    n = len(pre_eps)
    cut = int(0.80 * n)
    purge_end = entry_ts[cut - 1] + 3 * 86_400_000 if cut > 0 else 0
    tr_mask = np.arange(n) < cut
    va_mask = entry_ts > purge_end
    results["dataset"] = {"n_pretrain_episodes_closed": int(n), "n_train": int(tr_mask.sum()), "n_val": int(va_mask.sum())}

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr

    models = {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=1000, C=1.0)),
        "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                              l2_regularization=1.0, early_stopping=False, random_state=SEED),
    }
    trained: dict[str, Any] = {}
    for name, mdl in models.items():
        mdl.fit(X[tr_mask], y[tr_mask])
        p_tr = mdl.predict_proba(X[tr_mask])[:, 1]
        p_va = mdl.predict_proba(X[va_mask])[:, 1] if va_mask.sum() > 0 else np.array([])
        rho = float(spearmanr(p_va, netr[va_mask]).statistic) if len(p_va) > 3 else float("nan")
        best_thr, best_sum = 0.50, -np.inf
        for thr in (0.40, 0.50, 0.60):
            s = float(nets[va_mask][p_va >= thr].sum()) if len(p_va) else -np.inf
            if s >= best_sum:
                best_sum, best_thr = s, thr
        gate_frac = float(np.mean(p_va >= best_thr)) if len(p_va) else 0.0
        killed = bool((not np.isfinite(rho)) or rho <= 0.0 or gate_frac < 0.10 or gate_frac > 0.95)
        trained[name] = {"model": mdl, "thr": float(best_thr), "val_spearman": rho, "gate_frac_val": gate_frac,
                         "killed_at_val": killed,
                         "train_logloss": float(log_loss(y[tr_mask], np.clip(p_tr, 1e-9, 1 - 1e-9))),
                         "val_logloss": float(log_loss(y[va_mask], np.clip(p_va, 1e-9, 1 - 1e-9))) if len(p_va) else None,
                         "val_brier": float(brier_score_loss(y[va_mask], p_va)) if len(p_va) else None,
                         "val_auc": float(roc_auc_score(y[va_mask], p_va)) if len(p_va) and len(np.unique(y[va_mask])) > 1 else None,
                         "val_gated_net_sum": float(best_sum) if np.isfinite(best_sum) else None,
                         "val_anchor_net_sum": float(nets[va_mask].sum())}
    results["meta_val"] = {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in trained.items()}

    # ---- gate probability matrices over all recorded days (pretrain+selection) ----
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    day_ts = daily["day_ts_ms"]
    ts_to_day = daily["_ts_to_day"]
    rec_entries = [(t, g, s) for t, m in sorted(wrapper.record.items()) for g, s in m.items()]
    # feature rows for recorded entries (anchor-history features, causal)
    fake_eps = []
    # reuse episode_features by constructing pseudo-episodes with direction=sign(s)
    pseudo = [{"coin": g, "entry_bar": t, "direction": float(np.sign(s)) if s != 0 else 1.0} for (t, g, s) in rec_entries]
    Xall = np.array([episode_features(panel, daily, wrapper.record, all_episodes, e) for e in pseudo]) if pseudo else np.zeros((0, len(FEATURE_NAMES)))
    survivors: dict[str, str] = {}
    for name, info in trained.items():
        if info["killed_at_val"]:
            continue
        prob = np.full((len(day_ts), len(panel.symbols)), np.nan)
        if len(pseudo):
            p_all = info["model"].predict_proba(Xall)[:, 1]
            for (t, g, _s), p in zip(rec_entries, p_all):
                drow = ts_to_day.get(int(panel.ts_ms[t]))
                if drow is not None:
                    prob[drow, g] = float(p)
        out_path = CKPT_DIR / f"gate_{name}.npz"
        np.savez_compressed(out_path, prob=prob, day_ts_ms=np.asarray(day_ts, dtype=np.int64),
                            symbols=np.asarray(panel.symbols), thr=np.array([info["thr"]]))
        survivors[name] = str(out_path)
    results["gate_survivors"] = survivors

    # ---- pretrain screen then (conditionally) selection ----
    preset_of = {"logreg": "meta13_logreg", "hgb": "meta13_hgb"}
    screen: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    anchor_pre_logg = float(anchors["pretrain"]["ann_log_growth"])
    for name in survivors:
        cfg_pre = BacktestConfig(strategy=get_strategy_preset(preset_of[name]), account=acct10k,
                                 slice_name="pretrain", skip_mc=True)
        res_pre = engine.run(cfg_pre)
        gated_logg = float(res_pre.metrics["ann_log_growth"])
        passed = bool(gated_logg > anchor_pre_logg)
        screen[name] = {"pretrain_gated": _summarize(res_pre), "anchor_ann_log_growth": anchor_pre_logg,
                        "pass": passed}
        if passed:
            for lev, suffix in [(1.0, ""), (2.0, "_2x")]:
                pname = preset_of[name] + suffix
                cfg = BacktestConfig(strategy=get_strategy_preset(pname), account=acct10k,
                                     slice_name="selection", skip_mc=False)
                res = engine.run(cfg)
                m = _summarize(res)
                # ex-2023-03 ann log growth (Phase 10 formula)
                ts_sl = panel.ts_ms[panel.sel_start_idx: panel.sel_end_idx + 1]
                months = np.array([time.strftime("%Y-%m", time.gmtime(int(ts) / 1000)) for ts in ts_sl])
                rr = np.clip(res.hourly_net_r[months != "2023-03"], -0.999, 10.0)
                m["ex_2023_03_ann_logg"] = float(np.sum(np.log1p(rr)) / max(len(rr) / 8760.0, 1e-12))
                selection[pname] = m
    results["pretrain_screen"] = screen
    results["selection_gated"] = selection
    results["elapsed_s"] = round(time.time() - t0, 1)
    out_json = ROOT / "research" / "phase13" / "phase13_results.json"
    out_json.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"anchors": anchors, "dataset": results["dataset"], "meta_val": results["meta_val"],
                      "screen_pass": {k: v["pass"] for k, v in screen.items()},
                      "selection": selection, "elapsed_s": results["elapsed_s"]}, indent=1, default=str))
    return results


if __name__ == "__main__":
    main()
