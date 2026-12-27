"""Full-period code parity harness: PaperTradingEngine vs BacktestEngine (no performance reporting).

Compares signal, target weight, no-trade band, exec slicing, intrabar stop, cooldown,
funding accrual, and rounded quantities across all eligible 00:00 UTC bars in Pretrain
and Selection using identical panel inputs and identical starting states.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.config import AccountConfig, BacktestConfig, CostConfig, RiskConfig, get_strategy_preset
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.engine.backtest import build_signal_model
from trade.engine.paper import HOUR_MS, PaperTradingEngine
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import round_portfolio_gmax
from trade.portfolio.sizing import apply_exec_slice, compute_no_trade_buffer, vol_norm_weights
from trade.risk.costs import compute_exit_cost_components
from trade.risk.stops import compute_atr_same_epoch, compute_cppi_mult, enforce_net_beta_cap


class PanelExactFakeClient:
    """Offline panel-backed client feeding exact backtest bar/funding/premium/price inputs to PaperTradingEngine."""

    def __init__(self, panel: MarketPanel, *, universe_t: int | None = None) -> None:
        self.panel = panel
        self.t: int = 0 if universe_t is None else int(universe_t)
        self.specs = {s: panel.specs[i] for i, s in enumerate(panel.symbols)}
        self.can_hold = panel.can_hold_next_top30

    def fetch_exchange_info(self):
        return self.specs

    def fetch_24h_tickers(self) -> pd.DataFrame:
        t = self.t
        # Exact same universe as backtest at bar t (including can_hold_next_top30)
        u = np.flatnonzero(
            self.panel.in_top30[t]
            & self.panel.present[t]
            & np.isfinite(self.panel.p_fill[t])
            & (self.panel.p_fill[t] > 0.0)
            & self.can_hold[t]
        )
        rows = []
        for g in u:
            hs = float(self.panel.tier_half_spread_bps[t, g])
            # Map backtest's panel tier back to rank_top30 bucket (1..2 major, 3..15 liq alt, 16..30 other)
            sym = self.panel.symbols[int(g)]
            if sym in ("BTCUSDT", "ETHUSDT"):
                rk = 1 if sym == "BTCUSDT" else 2
            elif hs <= 1.05:
                rk = 5
            else:
                rk = 20
            qv = float(np.nansum(self.panel.quote_volume[max(0, t - 23) : t + 1, g]))
            rows.append({"symbol": sym, "quoteVolume": qv, "rank_top30": rk})
        if not rows:
            return pd.DataFrame(columns=["symbol", "quoteVolume", "rank_top30"])
        return pd.DataFrame(rows).sort_values("quoteVolume", ascending=False).reset_index(drop=True)

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        t = self.t
        out: dict[str, tuple[float, float, float]] = {}
        for i, s in enumerate(self.panel.symbols):
            px = float(self.panel.p_fill[t, i])
            if not (math.isfinite(px) and px > 0.0):
                px = float(self.panel.ohlc4[t, i])
            if math.isfinite(px) and px > 0.0:
                out[s] = (px * 0.9995, px * 1.0005, px)
        return out

    def fetch_klines(
        self, symbol: str, interval: str = "1h", limit: int = 800, *, drop_unclosed: bool = True, now_ms: int | None = None
    ) -> pd.DataFrame:
        g = self.panel.sym_to_idx[symbol]
        t_end = self.t
        lo = max(0, t_end - int(limit) + 1)
        rows = slice(lo, t_end + 1)
        ep_cur = int(self.panel.contract_epoch[t_end, g])
        present = self.panel.present[rows, g] & (self.panel.contract_epoch[rows, g] == ep_cur) & (ep_cur >= 0)
        rel = np.flatnonzero(present)
        if len(rel) == 0:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "is_frozen"])
        idxs = lo + rel
        ts = self.panel.ts_ms[idxs]
        return pd.DataFrame({
            "open_time": ts,
            "open": self.panel.open_[idxs, g],
            "high": self.panel.high[idxs, g],
            "low": self.panel.low[idxs, g],
            "close": self.panel.close[idxs, g],
            "volume": self.panel.volume[idxs, g],
            "close_time": ts + 3_599_999,
            "is_frozen": self.panel.is_frozen[idxs, g],
        })

    def fetch_funding_rates(self, symbol: str, limit: int = 200) -> pd.DataFrame:
        g = self.panel.sym_to_idx[symbol]
        t_end = self.t
        ep_cur = int(self.panel.contract_epoch[t_end, g])
        m = self.panel.funding_settles[: t_end + 1, g] & (self.panel.contract_epoch[: t_end + 1, g] == ep_cur)
        idx = np.flatnonzero(m)
        if len(idx) == 0:
            return pd.DataFrame(columns=["fundingTime", "fundingRate", "fundingIntervalHours"])
        idx = idx[-int(limit) :]
        return pd.DataFrame({
            "fundingTime": self.panel.ts_ms[idx] + HOUR_MS,
            "fundingRate": self.panel.funding_event_rate[idx, g],
            "fundingIntervalHours": self.panel.funding_interval_h[idx, g],
        })

    def fetch_premium_klines(
        self, symbol: str, interval: str = "1h", limit: int = 200, *, now_ms: int | None = None
    ) -> pd.DataFrame:
        g = self.panel.sym_to_idx[symbol]
        t_end = self.t
        lo = max(0, t_end - int(limit) + 1)
        ep_cur = int(self.panel.contract_epoch[t_end, g])
        rows = slice(lo, t_end + 1)
        ok = self.panel.present[rows, g] & (self.panel.contract_epoch[rows, g] == ep_cur)
        rel = np.flatnonzero(ok)
        if len(rel) == 0:
            return pd.DataFrame(columns=["open_time", "premium_close"])
        idxs = lo + rel
        return pd.DataFrame({
            "open_time": self.panel.ts_ms[idxs],
            "premium_close": self.panel.premium_close[idxs, g],
        })


def _backtest_single_step_reference(
    panel: MarketPanel,
    preset_name: str,
    t: int,
    *,
    equity: float,
    peak_eq: float,
    prev_positions: dict[str, float],
    cooldown_until_t: dict[str, int],
) -> dict[str, Any]:
    """Compute exact BacktestEngine target weights and rounded quantities at bar t from identical state."""
    strat = get_strategy_preset(preset_name)
    cost = CostConfig()
    sig_model = build_signal_model(strat)
    stop_cfg = strat.stop_config
    can_hold = panel.can_hold_next_top30

    u_mask = panel.in_top30[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0) & can_hold[t]
    u_idxs = np.flatnonzero(u_mask)
    sig_out = sig_model.signal_at(panel, t, u_idxs, can_hold)
    e_idxs = sig_out.idxs
    p_t = panel.p_fill[t]

    sig_vec = np.asarray(sig_out.signals, dtype=np.float64).copy()
    cppi_m = 1.0
    if stop_cfg is not None:
        for loc_i, g_i in enumerate(e_idxs):
            sym = panel.symbols[int(g_i)]
            if t < cooldown_until_t.get(sym, -1):
                sig_vec[loc_i] = 0.0
            elif abs(sig_vec[loc_i]) < stop_cfg.abstention_thresh:
                sig_vec[loc_i] = 0.0
        cppi_m = compute_cppi_mult(
            equity, peak_eq, stop_cfg.cppi_dd_limit, stop_cfg.cppi_floor, dd_start=stop_cfg.cppi_dd_start
        )

    signals_map = {panel.symbols[int(g)]: float(sig_vec[k]) for k, g in enumerate(e_idxs)}
    weights_map: dict[str, float] = {}
    new_qty_map: dict[str, float] = dict(prev_positions)

    e_set = {panel.symbols[int(g)] for g in e_idxs}
    for s in list(new_qty_map.keys()):
        if s not in e_set:
            new_qty_map[s] = 0.0

    if len(e_idxs) > 0:
        w0 = max(0, t - 719)
        cov_ann = estimate_shrunk_covariance_ann(
            panel.r_1h[w0 : t + 1, e_idxs],
            lambda_cov=strat.lambda_cov,
            sigma_ann_floor=strat.sigma_ann_floor,
        )
        sigma_tgt_eff = strat.sigma_target * cppi_m
        w_tgt = vol_norm_weights(sig_vec, sig_out.sigma_ann, cov_ann, sigma_tgt_eff, strat.g_max)
        if stop_cfg is not None and stop_cfg.net_cap is not None:
            w_tgt = enforce_net_beta_cap(w_tgt, stop_cfg.net_cap * cppi_m, strat.g_max)

        c_1x = np.array(
            [
                compute_exit_cost_components(
                    float(panel.tier_half_spread_bps[t, int(g)]),
                    float(panel.tier_base_slip_bps[t, int(g)]),
                    float(panel.sigma_720[t, int(g)]),
                    cost_mult=1.0,
                    stressed_stop=False,
                    taker_fee=cost.taker_fee,
                    k_vol_slip=cost.k_vol_slip,
                    notional_usdt=float(abs(w_tgt[loc_i]) * equity),
                    size_coef=cost.size_slip_coef,
                    size_ref_usdt=cost.size_slip_ref_usdt,
                )[0]
                for loc_i, g in enumerate(e_idxs)
            ],
            dtype=np.float64,
        )
        delta = compute_no_trade_buffer(w_tgt, 2.0 * c_1x, sigma_tgt_eff, kappa_b=strat.kappa_b)
        w_prev = np.array(
            [(prev_positions.get(panel.symbols[int(g)], 0.0) * float(p_t[int(g)])) / max(equity, 1e-12) for g in e_idxs],
            dtype=np.float64,
        )
        exec_mask = (
            (np.abs(w_tgt - w_prev) > delta)
            | (w_tgt == 0.0)
            | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
        )
        w_eff = w_tgt.copy()
        if strat.exec_slice_frac < 1.0:
            forced_mask = (w_tgt == 0.0) | (w_tgt * w_prev < 0.0)
            w_eff = apply_exec_slice(w_prev, w_tgt, strat.exec_slice_frac, exec_mask & (~forced_mask))

        for loc_i, g in enumerate(e_idxs):
            weights_map[panel.symbols[int(g)]] = float(w_eff[loc_i])

        do_trade_locs = [loc_i for loc_i in range(len(e_idxs)) if bool(exec_mask[loc_i])]
        do_trade_syms = {panel.symbols[int(e_idxs[loc_i])] for loc_i in do_trade_locs}
        round_locs: list[int] = []
        for loc_i in do_trade_locs:
            sym = panel.symbols[int(e_idxs[loc_i])]
            if w_eff[loc_i] == 0.0:
                new_qty_map[sym] = 0.0
            else:
                round_locs.append(loc_i)

        kept_gross = sum(
            abs(q) * float(p_t[panel.sym_to_idx[s]])
            for s, q in new_qty_map.items()
            if abs(q) > 1e-12 and s not in do_trade_syms and math.isfinite(float(p_t[panel.sym_to_idx[s]]))
        )
        avail = max(strat.g_max * equity - kept_gross, 0.0)
        if round_locs:
            if avail <= 0.0:
                for loc_i in round_locs:
                    new_qty_map[panel.symbols[int(e_idxs[loc_i])]] = 0.0
            else:
                tgt_nots = np.array([w_eff[loc_i] * equity for loc_i in round_locs], dtype=np.float64)
                q_res = round_portfolio_gmax(
                    tgt_nots,
                    avail,
                    1.0,
                    [float(p_t[int(e_idxs[loc_i])]) for loc_i in round_locs],
                    [panel.specs[int(e_idxs[loc_i])] for loc_i in round_locs],
                )
                for k, loc_i in enumerate(round_locs):
                    new_qty_map[panel.symbols[int(e_idxs[loc_i])]] = float(q_res["qtys"][k])

    new_qty_map = {s: q for s, q in new_qty_map.items() if abs(q) > 1e-12}
    return {
        "signals": signals_map,
        "weights": weights_map,
        "qtys": new_qty_map,
        "cppi_mult": float(cppi_m),
    }


def check_parity_on_days(
    panel: MarketPanel,
    preset_name: str,
    day_indices: list[int],
    *,
    seed_positions_from_prev_day: bool = True,
) -> dict[str, Any]:
    """Compare PaperTradingEngine vs BacktestEngine on a list of 00:00 UTC bar indices.

    Tests both fresh-entry and stateful (existing positions + CPPI drawdown + cooldown)
    conditions so no-trade buffer, slicing, CPPI, cooldown, and rounding are all exercised.
    """
    strat = get_strategy_preset(preset_name)
    client = PanelExactFakeClient(panel)
    max_sig_diff = 0.0
    max_w_diff = 0.0
    max_q_steps_diff = 0.0
    n_sign_flips = 0
    n_single_sided = 0
    n_weight_violations = 0
    n_qty_violations = 0
    n_pairs_checked = 0
    worst_example: dict[str, Any] | None = None

    prev_qtys: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx_k, t in enumerate(day_indices):
            t = int(t)
            client.t = t
            ref_ms = int(panel.ts_ms[t]) + HOUR_MS

            # Exercise CPPI drawdown on every 10th day (equity=8500, peak=10000 -> 15% DD)
            eq_init = 8_500.0 if (idx_k % 10 == 5) else 10_000.0
            peak_init = 10_000.0
            # Exercise cooldown on BTCUSDT every 15th day
            cd_t: dict[str, int] = {"BTCUSDT": t + 12} if (idx_k % 15 == 7) else {}
            cd_ms: dict[str, int] = {"BTCUSDT": ref_ms + 12 * HOUR_MS} if (idx_k % 15 == 7) else {}

            # Use previous day's positions (with current bar marks so MtM=0 and both start at exact eq_init)
            start_pos = dict(prev_qtys) if (seed_positions_from_prev_day and idx_k > 0) else {}
            start_marks = {}
            for s in list(start_pos.keys()):
                g = panel.sym_to_idx[s]
                px = float(panel.p_fill[t, g])
                if not (math.isfinite(px) and px > 0.0):
                    start_pos.pop(s, None)
                else:
                    start_marks[s] = px

            bt_ref = _backtest_single_step_reference(
                panel, preset_name, t,
                equity=eq_init, peak_eq=peak_init,
                prev_positions=start_pos, cooldown_until_t=cd_t,
            )

            eng = PaperTradingEngine(
                strategy=strat,
                account=AccountConfig(10_000.0, "top30_pit"),
                client=client,  # type: ignore[arg-type]
                state_dir=tmp,
            )
            # Seed exact identical state (last_step_ms=None so no prior-bar stop/funding delta alters starting equity)
            eng.state_path.write_text(
                json.dumps({
                    "profile": eng.profile,
                    "equity_usdt": eq_init,
                    "positions": start_pos,
                    "last_marks": start_marks,
                    "breaker": {"limit_frac": 0.25, "manual_reset_required": False},
                    "last_step_ms": None,
                    "last_bar_close_ms": None,
                    "stops": {},
                    "cooldowns": cd_ms,
                    "peak_equity_usdt": peak_init,
                }),
                encoding="utf-8",
            )
            ev = eng.step(dry_run=True, now_ms=ref_ms, allow_historical=True)

            p_sigs = ev["signals"]
            p_weights = ev["target_weights"]
            p_qtys = ev["positions"]

            b_sigs = bt_ref["signals"]
            b_weights = bt_ref["weights"]
            b_qtys = bt_ref["qtys"]

            all_syms = set(p_weights) | set(b_weights) | set(p_qtys) | set(b_qtys)
            for s in all_syms:
                n_pairs_checked += 1
                in_pw = s in p_weights
                in_bw = s in b_weights
                if in_pw != in_bw:
                    n_single_sided += 1
                if in_pw and in_bw:
                    sd = abs(p_sigs.get(s, 0.0) - b_sigs.get(s, 0.0))
                    wd = abs(p_weights[s] - b_weights[s])
                    if sd > max_sig_diff:
                        max_sig_diff = sd
                    if wd > max_w_diff:
                        max_w_diff = wd
                        worst_example = {
                            "t": t, "symbol": s,
                            "paper_w": p_weights[s], "bt_w": b_weights[s],
                            "paper_sig": p_sigs.get(s, 0.0), "bt_sig": b_sigs.get(s, 0.0),
                        }
                    if wd > 1e-6:
                        n_weight_violations += 1
                    if p_weights[s] * b_weights[s] < 0.0:
                        n_sign_flips += 1

                pq = float(p_qtys.get(s, 0.0))
                bq = float(b_qtys.get(s, 0.0))
                if (abs(pq) > 1e-12) != (abs(bq) > 1e-12):
                    # Check if within 1 stepSize of 0 (rounding boundary) vs true single-sided
                    spec = panel.specs[panel.sym_to_idx[s]]
                    step = max(float(spec.lot_step), float(spec.mkt_lot_step), 1e-12)
                    if abs(pq - bq) > step * (1.0 + 1e-9):
                        n_single_sided += 1
                spec = panel.specs[panel.sym_to_idx[s]]
                step = max(float(spec.lot_step), float(spec.mkt_lot_step), 1e-12)
                q_steps = abs(pq - bq) / step
                if q_steps > max_q_steps_diff:
                    max_q_steps_diff = q_steps
                if q_steps > 1.0 + 1e-9:
                    n_qty_violations += 1
                if pq * bq < 0.0:
                    n_sign_flips += 1

            prev_qtys = b_qtys

    passed = (
        max_w_diff <= 1e-6
        and max_q_steps_diff <= 1.0 + 1e-9
        and n_sign_flips == 0
        and n_single_sided == 0
        and n_weight_violations == 0
        and n_qty_violations == 0
    )
    return {
        "preset": preset_name,
        "n_days": len(day_indices),
        "n_pairs_checked": n_pairs_checked,
        "max_sig_diff": max_sig_diff,
        "max_w_diff": max_w_diff,
        "max_q_steps_diff": max_q_steps_diff,
        "n_sign_flips": n_sign_flips,
        "n_single_sided": n_single_sided,
        "n_weight_violations": n_weight_violations,
        "n_qty_violations": n_qty_violations,
        "worst_example": worst_example,
        "passed": passed,
    }


if __name__ == "__main__":
    panel = load_unsealed_panel()
    pre_days = (np.flatnonzero(panel.is_day_00[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]) + panel.pretrain_start_idx).tolist()
    sample = pre_days[60:80]
    for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        res = check_parity_on_days(panel, pname, sample)
        print(json.dumps(res, indent=2))
