"""Phase 15 Step 6: spot-perp basis arbitrage candidate (prereg-locked).

Basis = perp_close/spot_close - 1 (hourly). Daily 00:00Z signal from causal 168h
rolling z-score: z>=thr -> short perp + long spot; z<=-thr -> long perp + short spot.
Equal weight across active coins. Costs: spot 10bp + perp 5bp per side turnover
plus spot half-spread 2bp and perp panel tier half-spread. Funding P&L on perp leg
from panel funding_per_h. Threshold chosen on Pretrain by Sharpe; Selection once.
Advance: Selection Sharpe>=1 AND corr with K1v2 daily returns <0.60.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SPOT_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
             "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
THRESHOLDS = [1.0, 1.5, 2.0]
SEALED_CUTOFF_MS = 1702857600000


def read_spot_close(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0].decode("utf-8", "ignore")
    if "open_time" in first:
        df = pd.read_csv(io.BytesIO(raw), usecols=["open_time", "close"])
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None, names=SPOT_COLS, usecols=["open_time", "close"])
    ot = df["open_time"].to_numpy(dtype=np.int64)
    cl = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    keep = ot < SEALED_CUTOFF_MS
    return ot[keep], cl[keep]


def sharpe_ann(daily: np.ndarray) -> float:
    d = daily[np.isfinite(daily)]
    if len(d) < 50 or float(np.std(d)) == 0.0:
        return float("nan")
    return float(np.mean(d) / np.std(d) * np.sqrt(365.0))


def main() -> dict:
    t0 = time.time()
    from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import assert_unsealed
    from trade.engine.backtest import BacktestEngine

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase15_step6_basis")
    T, N = panel.close.shape
    ts = panel.ts_ms.astype(np.int64)
    ts_to_row = {int(x): i for i, x in enumerate(ts)}

    # --- spot close matrix (T,N), coverage logged ---
    spot = np.full((T, N), np.nan, dtype=np.float64)
    coverage: list[dict] = []
    uni = pd.read_parquet(ROOT / "data/unsealed_panel/monthly_universe.parquet")
    member_pairs = sorted(set(zip(uni.loc[uni["in_top30_pit"], "symbol"].tolist(),
                                   uni.loc[uni["in_top30_pit"], "month"].tolist())))
    for sym, ym in member_pairs:
        g = panel.sym_to_idx.get(sym)
        p = ROOT / f"data/cache/spot1h/{sym}/{sym}-1h-{ym}.zip"
        if g is None or not p.exists():
            coverage.append({"sym": sym, "month": ym, "status": "missing_file"})
            continue
        ot, cl = read_spot_close(p)
        rows = np.array([ts_to_row.get(int(x), -1) for x in ot], dtype=np.int64)
        ok = (rows >= 0) & np.isfinite(cl) & (cl > 0)
        spot[rows[ok], g] = cl[ok]
    n_cov_pairs = len(member_pairs) - len(coverage)
    print(f"spot coverage pairs ok={n_cov_pairs}/{len(member_pairs)}", flush=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        basis = np.where(np.isfinite(spot) & (spot > 0) & np.isfinite(panel.close), panel.close / spot - 1.0, np.nan)
    # rolling 168h z (causal, inclusive)
    basis_s = pd.DataFrame(basis)
    roll_mean = basis_s.rolling(168, min_periods=100).mean().to_numpy()
    roll_std = basis_s.rolling(168, min_periods=100).std(ddof=1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        zmat = np.where(roll_std > 1e-12, (basis - roll_mean) / roll_std, np.nan)

    day_rows = np.flatnonzero(panel.is_day_00)
    tier_med = float(np.nanmedian(panel.tier_half_spread_bps))

    def daily_series(thr: float, day_subset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (day_ts_array, daily_net_return) for given threshold over day rows subset."""
        rets: list[float] = []
        tss: list[int] = []
        prev_spot_w = np.zeros(N)
        prev_perp_w = np.zeros(N)
        for t in day_rows:
            if t not in day_subset:
                # still need position tracking across subset boundary: only iterate subset days in order
                continue
            if t + 24 >= T:
                continue
            u = np.flatnonzero(panel.in_top30[t] & panel.present[t] & np.isfinite(zmat[t]) & np.isfinite(spot[t]) & np.isfinite(spot[t + 24])
                               & np.isfinite(panel.close[t]) & np.isfinite(panel.close[t + 24])
                               & (panel.contract_epoch[t] == panel.contract_epoch[t + 24]) & (panel.contract_epoch[t] >= 0))
            if len(u) == 0:
                rets.append(0.0); tss.append(int(ts[t])); prev_spot_w[:] = 0; prev_perp_w[:] = 0
                continue
            z = zmat[t, u]
            spot_pos = np.where(z >= thr, 1.0, np.where(z <= -thr, -1.0, 0.0))
            perp_pos = -spot_pos
            active = spot_pos != 0.0
            if not active.any():
                # turnover cost to flat
                dw_spot = np.abs(prev_spot_w); dw_perp = np.abs(prev_perp_w)
                tier = panel.tier_half_spread_bps[t]
                tier = np.where(np.isfinite(tier), tier, tier_med)
                cost = float(np.sum(dw_spot * (10.0 + 2.0) + dw_perp * (5.0 + tier)) * 1e-4) * float(os.environ.get("BASIS_COST_SCALE", "1"))
                rets.append(-cost); tss.append(int(ts[t]))
                prev_spot_w[:] = 0; prev_perp_w[:] = 0
                continue
            w_spot = np.zeros(N); w_perp = np.zeros(N)
            w_spot[u[active]] = spot_pos[active] / float(active.sum())
            w_perp[u[active]] = perp_pos[active] / float(active.sum())
            spot_r = spot[t + 24, u[active]] / spot[t, u[active]] - 1.0
            perp_r = panel.close[t + 24, u[active]] / panel.close[t, u[active]] - 1.0
            fund_sum = np.nansum(panel.funding_per_h[t + 1: t + 25][:, u[active]], axis=0)
            legs = w_spot[u[active]] * spot_r + w_perp[u[active]] * perp_r - w_perp[u[active]] * fund_sum
            tier = panel.tier_half_spread_bps[t, u]
            tier = np.where(np.isfinite(tier), tier, tier_med)
            dw_spot = np.abs(w_spot - prev_spot_w); dw_perp = np.abs(w_perp - prev_perp_w)
            cost = float(np.sum(dw_spot[u] * (10.0 + 2.0) + dw_perp[u] * (5.0 + tier)) * 1e-4) * float(os.environ.get("BASIS_COST_SCALE", "1")) \
                + float(np.sum(dw_spot[[i for i in range(N) if i not in set(u.tolist())]] * 12.0) * 1e-4)
            rets.append(float(np.sum(legs) - cost)); tss.append(int(ts[t]))
            prev_spot_w = w_spot; prev_perp_w = w_perp
        return np.array(tss, dtype=np.int64), np.array(rets, dtype=np.float64)

    pre_mask = set(day_rows[(day_rows >= panel.pretrain_start_idx) & (day_rows <= panel.pretrain_end_idx)].tolist())
    sel_mask = set(day_rows[(day_rows >= panel.sel_start_idx) & (day_rows <= panel.sel_end_idx)].tolist())
    pre_days = np.array(sorted(pre_mask)); sel_days = np.array(sorted(sel_mask))

    screen: dict[str, dict] = {}
    for thr in THRESHOLDS:
        _, r = daily_series(thr, pre_days)
        screen[str(thr)] = {"sharpe_ann": sharpe_ann(r), "mean_daily": float(np.mean(r)) if len(r) else None,
                            "n_days": int(len(r)), "cum_return": float(np.prod(1.0 + r) - 1.0) if len(r) else None}
        print(f"PRE thr={thr} Sharpe={screen[str(thr)]['sharpe_ann']:.3f} cum={screen[str(thr)]['cum_return']:+.2%}", flush=True)
    chosen_thr = max(THRESHOLDS, key=lambda th: (screen[str(th)]["sharpe_ann"] if np.isfinite(screen[str(th)]["sharpe_ann"]) else -9))
    sel_ts, sel_rets = daily_series(chosen_thr, sel_days)
    sel_sharpe = sharpe_ann(sel_rets)
    print(f"CHOSEN thr={chosen_thr} SEL Sharpe={sel_sharpe:.3f} cum={float(np.prod(1.0+sel_rets)-1.0):+.2%}", flush=True)

    # K1v2 daily returns (Step3 chosen preset) for correlation
    eng = BacktestEngine(panel=panel)
    cfg = BacktestConfig(strategy=get_strategy_preset("k1v2_band_slice_2x"),
                         account=AccountConfig(10_000.0, "top30_pit"), slice_name="selection", skip_mc=True)
    res = eng.run(cfg)
    eq = np.asarray(res.equity_curve, dtype=np.float64)
    _t_steps = panel.sel_end_idx - panel.sel_start_idx + 1
    eq_bars = eq[1:] if len(eq) == _t_steps + 1 else eq
    eq_day = eq_bars[panel.is_day_00[panel.sel_start_idx: panel.sel_end_idx + 1]]
    k1_ts_all = ts[day_rows[(day_rows >= panel.sel_start_idx) & (day_rows <= panel.sel_end_idx)]]
    k1_daily = np.diff(eq_day) / np.maximum(eq_day[:-1], 1e-12) if len(eq_day) > 1 else np.array([])
    k1_map = {int(x): float(v) for x, v in zip(k1_ts_all[1:], k1_daily)}
    pairs = [(float(k1_map[int(x)]), float(r)) for x, r in zip(sel_ts, sel_rets) if int(x) in k1_map]
    if len(pairs) >= 50:
        ka = np.array([p[0] for p in pairs]); ba = np.array([p[1] for p in pairs])
        corr = float(np.corrcoef(ka, ba)[0, 1])
    else:
        corr = float("nan")
    advance = bool(np.isfinite(sel_sharpe) and sel_sharpe >= 1.0 and np.isfinite(corr) and corr < 0.60)
    results = {
        "coverage_pairs_ok": int(n_cov_pairs), "coverage_pairs_total": int(len(member_pairs)),
        "coverage_missing": coverage[:50],
        "pretrain_screen": screen, "chosen_thr": float(chosen_thr),
        "selection": {"sharpe_ann": float(sel_sharpe), "cum_return": float(np.prod(1.0 + sel_rets) - 1.0),
                      "n_days": int(len(sel_rets)), "corr_with_k1v2_daily": corr, "n_corr_pairs": int(len(pairs))},
        "advance": advance,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = ROOT / "research/phase15/phase15_step6_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("ADVANCE", advance, "corr", corr, "WROTE", out, flush=True)
    return results


if __name__ == "__main__":
    main()
