"""Deterministic, strictly causal historical backtest engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from trade.config import BacktestConfig, StrategyConfig
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.engine.metrics import compute_performance_summary
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import round_portfolio_gmax
from trade.portfolio.sizing import apply_exec_slice, compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import compute_exit_cost_components
from trade.risk.margin import check_cross_margin_liquidation, symbol_mmr
from trade.risk.stops import (
    compute_atr_same_epoch,
    compute_cppi_mult,
    enforce_net_beta_cap,
)
from trade.signals.base import SignalModel
from trade.signals.c3_house_ppo import C3HouseNPZSignal
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal, CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.e6_tsmom import E6TSMOMSignal
from trade.signals.house_rl_transformer import HouseNPZSignal, HouseRuleSignal
from trade.signals.meta_gate import MetaGatedSignal
from trade.signals.meta_linear import M5LinearSignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal, S1E6BTCBlendSignal
from trade.signals.transformer import T4ResidualSignal


def build_signal_model(cfg: StrategyConfig) -> SignalModel:
    """Instantiate the signal model matching ``cfg.signal_family``."""
    fam = cfg.signal_family
    if fam == "e6":
        return E6TSMOMSignal()
    if fam == "n4_btcspill":
        return N4BTCSpilloverSignal()
    if fam == "s1_e6_btc":
        return S1E6BTCBlendSignal()
    if fam in ("m5_lin8", "m8_lin8_cal"):
        return M5LinearSignal(weights_path=cfg.checkpoint_path)
    if fam in ("m6a_dmtf", "m6b_dmtf", "m6c_dmtf"):
        assert cfg.checkpoint_path is not None
        key_map = {"m6a_dmtf": "sig_M6a", "m6b_dmtf": "sig_M6b", "m6c_dmtf": "sig_M6c"}
        return DailyMTFSignal(name=fam, npz_path=str(cfg.checkpoint_path), npz_key=key_map[fam])
    if fam in ("m9a_xasset", "m9b_xasset"):
        assert cfg.checkpoint_path is not None
        key_map8 = {"m9a_xasset": "sig_M9a", "m9b_xasset": "sig_M9b"}
        return DailyMTFSignal(name=fam, npz_path=str(cfg.checkpoint_path), npz_key=key_map8[fam])
    if fam in ("m10a_1m_sft", "m10b_1m_ppo", "m10c_1m_grpo"):
        assert cfg.checkpoint_path is not None
        sig_map9 = {"m10a_1m_sft": "sig_M10a", "m10b_1m_ppo": "sig_M10b", "m10c_1m_grpo": "sig_M10c"}
        rm_map9 = {"m10a_1m_sft": None, "m10b_1m_ppo": "rm_M10b", "m10c_1m_grpo": "rm_M10c"}
        return DailyMTFSignal(name=fam, npz_path=str(cfg.checkpoint_path), npz_key=sig_map9[fam], rm_key=rm_map9[fam])
    if fam == "c1_carry72":
        return CrossSectionalCarrySignal(window_h=72, name="c1_carry72")
    if fam == "c2_carry168":
        return CrossSectionalCarrySignal(window_h=168, name="c2_carry168")
    if fam == "c3_ortho_n4_carry":
        return OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name="c3_ortho_n4_carry")
    if fam == "c4_ortho_m10b_carry":
        assert cfg.checkpoint_path is not None
        m10b = DailyMTFSignal(name="m10b_1m_ppo", npz_path=str(cfg.checkpoint_path), npz_key="sig_M10b", rm_key="rm_M10b")
        return OrthogonalTrendCarrySignal(m10b, CrossSectionalCarrySignal(window_h=168), name="c4_ortho_m10b_carry")
    if fam == "h1_house_rule":
        thr = cfg.stop_config.abstention_thresh if cfg.stop_config is not None else 0.25
        return HouseRuleSignal(abstention_thresh=thr, name=cfg.name)
    if fam in ("h2_house_lgbm", "h3_house_sft", "h4_house_ppo"):
        assert cfg.checkpoint_path is not None
        tier = "1x" if cfg.g_max <= 1.05 else ("2x" if cfg.g_max <= 2.05 else ("3x" if cfg.g_max <= 3.05 else "5x"))
        prefix = {"h2_house_lgbm": "H2", "h3_house_sft": "H3", "h4_house_ppo": "H4"}[fam]
        rm_key = f"rm_H4_{tier}" if fam == "h4_house_ppo" else None
        return HouseNPZSignal(name=cfg.name, npz_path=str(cfg.checkpoint_path), sig_key=f"sig_{prefix}_{tier}", rm_key=rm_key)
    if fam == "k1_c3_house_static":
        return OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name=cfg.name)
    if fam in ("k2_c3_intervals_ppo", "k3_c3_full_ppo", "k4_c3_full_ppo_nocppi"):
        assert cfg.checkpoint_path is not None
        tier = "1x" if cfg.g_max <= 1.05 else ("2x" if cfg.g_max <= 2.05 else ("5x" if cfg.g_max <= 5.05 else "7x"))
        prefix = {"k2_c3_intervals_ppo": "K2", "k3_c3_full_ppo": "K3", "k4_c3_full_ppo_nocppi": "K4"}[fam]
        return C3HouseNPZSignal(name=cfg.name, npz_path=str(cfg.checkpoint_path), tier=tier, prefix=prefix)
    if fam == "k1v2_adaptive_carry":
        return AdaptiveCarryTrendSignal(
            N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168),
            fund_threshold_daily=0.000957, base_w_carry=0.50, boosted_w_carry=0.75, name=cfg.name,
        )
    if fam in ("meta13_logreg", "meta13_hgb"):
        assert cfg.checkpoint_path is not None
        base_k1 = OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name=cfg.name)
        return MetaGatedSignal(base_k1, npz_path=cfg.checkpoint_path, prob_key="prob", name=cfg.name)
    if fam in ("looped10m_sft", "looped10m_rl"):
        assert cfg.checkpoint_path is not None
        sig_key = "sig_L10a_sft" if fam == "looped10m_sft" else "sig_L10b_rl"
        rm_key = None if fam == "looped10m_sft" else "rm_L10b_rl"
        return DailyMTFSignal(name=fam, npz_path=str(cfg.checkpoint_path), npz_key=sig_key, rm_key=rm_key)
    if fam == "t4_xf_res":
        assert cfg.checkpoint_path is not None and cfg.scaler_path is not None
        return T4ResidualSignal(checkpoint_path=cfg.checkpoint_path, scaler_path=cfg.scaler_path)
    raise ValueError(f"Unsupported signal_family: {fam!r}")


@dataclass
class BacktestResult:
    """Output bundle from a single backtest run."""

    strategy_name: str
    slice_name: str
    universe: str
    metrics: dict[str, Any]
    equity_curve: np.ndarray
    hourly_net_r: np.ndarray
    hourly_gross_r: np.ndarray
    fill_events: list[tuple[int, int, float, float, float]] | None = None  # (ts_ns, g, fill_px, new_qty, extra_cost_usdt)


class BacktestEngine:
    """Strictly causal hourly mark-to-market simulator with daily 00:00Z rebalances."""

    def __init__(self, panel: MarketPanel | None = None) -> None:
        self._panel = panel

    def _get_panel(self, cfg: BacktestConfig) -> MarketPanel:
        if self._panel is None:
            self._panel = load_unsealed_panel(cfg.panel_dir)
        return self._panel

    def run(
        self,
        cfg: BacktestConfig,
        signal_model: SignalModel | None = None,
        *,
        record_fills: bool = False,
        atr_arr: np.ndarray | None = None,
        start_idx_override: int | None = None,
        end_idx_override: int | None = None,
        vol_scale_30d: bool = False,
        vol_scale_target: float = 0.24,
        vol_scale_floor: float = 0.50,
        vol_scale_cap: float = 1.00,
        exclude_symbols: tuple[str, ...] | None = None,
        record_sym_pnl: bool = False,
    ) -> BacktestResult:
        panel = self._get_panel(cfg)
        sig_model = signal_model if signal_model is not None else build_signal_model(cfg.strategy)
        stop_cfg = cfg.strategy.stop_config
        atr_24 = (
            atr_arr
            if (stop_cfg is not None and atr_arr is not None)
            else (compute_atr_same_epoch(panel, stop_cfg.atr_window, stop_cfg.atr_min_valid) if stop_cfg is not None else None)
        )
        fill_events: list[tuple[int, int, float, float, float]] | None = [] if record_fills else None

        is_top30 = cfg.account.universe == "top30_pit"
        univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
        can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5
        if exclude_symbols:
            excl_set = set(exclude_symbols)
            excl_idxs = [panel.sym_to_idx[s] for s in excl_set if s in panel.sym_to_idx]
            if excl_idxs:
                univ_mask_all = univ_mask_all.copy()
                can_hold_all = can_hold_all.copy()
                univ_mask_all[:, excl_idxs] = False
                can_hold_all[:, excl_idxs] = False

        if start_idx_override is not None and end_idx_override is not None:
            s_idx, e_idx = int(start_idx_override), int(end_idx_override)
        elif cfg.slice_name == "pretrain":
            s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
        elif cfg.slice_name == "selection":
            s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
        else:
            raise ValueError(f"Unsupported slice_name: {cfg.slice_name!r}")

        sym_pnl_arr = np.zeros(len(panel.symbols), dtype=np.float64) if record_sym_pnl else None

        t_steps = e_idx - s_idx + 1
        n_sym = len(panel.symbols)
        mmr_arr = np.array(
            [symbol_mmr(s, cfg.risk.mmr_btc_eth, cfg.risk.mmr_alt) for s in panel.symbols],
            dtype=np.float64,
        )
        breaker = DailyLossBreaker(
            limit_frac=cfg.risk.daily_loss_breaker_frac,
            manual_reset_required=cfg.risk.manual_reset_required,
        )
        cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

        equity_start = float(cfg.account.account_size_usdt)
        equity = equity_start
        qty_exec = np.zeros(n_sym, dtype=np.float64)
        last_fill_px = np.zeros(n_sym, dtype=np.float64)
        last_hs_bps = np.zeros(n_sym, dtype=np.float64)
        last_bs_bps = np.zeros(n_sym, dtype=np.float64)
        last_sig720 = np.zeros(n_sym, dtype=np.float64)

        eq_curve = np.empty(t_steps + 1, dtype=np.float64)
        eq_curve[0] = equity_start
        hourly_net_r = np.zeros(t_steps, dtype=np.float64)
        hourly_gross_r = np.zeros(t_steps, dtype=np.float64)

        tot_price_pnl = 0.0
        tot_funding = 0.0
        tot_fee = 0.0
        tot_spr = 0.0
        tot_slp = 0.0
        tot_traded_not = 0.0
        tot_abs_dw = 0.0
        bankruptcy_shortfall = 0.0
        n_trades = 0
        n_rejected = 0
        liquidations = 0
        breaker_trips = 0
        ruin = False
        max_gross_trade = 0.0
        max_gross_hourly = 0.0
        sum_gross_hourly = 0.0
        min_eq_over_mm = float("inf")
        stop_exits = 0
        n_abstained_cd = 0
        cppi_sum = 0.0
        cppi_cnt = 0
        rm_sum = 0.0
        bm_sum = 0.0
        sl_sum = 0.0
        max_abs_net_hourly = 0.0
        peak_eq = equity_start
        entry_px_arr = np.zeros(n_sym, dtype=np.float64)
        r_dist_arr = np.zeros(n_sym, dtype=np.float64)
        stop_px_arr = np.zeros(n_sym, dtype=np.float64)
        peak_fav_arr = np.zeros(n_sym, dtype=np.float64)
        cooldown_until_t = np.full(n_sym, -1, dtype=np.int64)

        cost_m = float(cfg.cost.cost_mult)
        taker_fee = float(cfg.cost.taker_fee)
        k_vol = float(cfg.cost.k_vol_slip)
        sigma_tgt = float(cfg.strategy.sigma_target)
        g_max = float(cfg.strategy.g_max)
        lam_cov = float(cfg.strategy.lambda_cov)
        kappa_b = float(cfg.strategy.kappa_b)
        exec_slice_frac = float(cfg.strategy.exec_slice_frac)
        size_coef = float(cfg.cost.size_slip_coef)
        size_ref = float(cfg.cost.size_slip_ref_usdt)

        def _liquidate_all(t_bar: int, mark_px: np.ndarray, eq_adv: float, eq_before: float) -> None:
            nonlocal equity, ruin, liquidations, tot_price_pnl, tot_slp, tot_traded_not, tot_abs_dw, n_trades, bankruptcy_shortfall
            held = np.flatnonzero(qty_exec != 0.0)
            gross_m = float(np.sum(np.abs(qty_exec[held]) * mark_px[held]))
            liq_fee = gross_m * float(cfg.risk.liq_clearance_fee)
            tot_price_pnl += eq_adv - eq_before
            tot_slp += liq_fee
            tot_traded_not += gross_m
            if eq_before > 0.0:
                tot_abs_dw += gross_m / eq_before
            n_trades += len(held)
            raw_eq = eq_adv - liq_fee
            if raw_eq < 0.0:
                bankruptcy_shortfall += -raw_eq
                equity = 0.0
            else:
                equity = raw_eq
            qty_exec.fill(0.0)
            liquidations += 1
            ruin = True

        for step_i in range(t_steps):
            t = s_idx + step_i
            eq_before = equity
            if ruin or eq_before <= 0.0:
                eq_curve[step_i + 1] = eq_before
                continue

            # 1. Intra-bar worst-case cross-margin liquidation check (longs at low_t, shorts at high_t)
            if step_i > 0:
                held_liq = np.flatnonzero(qty_exec != 0.0)
                if len(held_liq) > 0:
                    cont = panel.next_bar_contiguous_same_epoch[t - 1, held_liq]
                    h_adv = held_liq[cont]
                    if len(h_adv) > 0:
                        adv_px = np.where(qty_exec[h_adv] > 0.0, panel.low[t, h_adv], panel.high[t, h_adv])
                        ok_adv = np.isfinite(adv_px) & (adv_px > 0.0)
                        if np.any(ok_adv):
                            h_chk = h_adv[ok_adv]
                            full_adv = last_fill_px.copy()
                            full_adv[h_chk] = adv_px[ok_adv]
                            q_tmp = np.zeros(n_sym, dtype=np.float64)
                            q_tmp[h_chk] = qty_exec[h_chk]
                            is_liq, eq_adv, mm_adv, _ = check_cross_margin_liquidation(
                                q_tmp, last_fill_px, full_adv, eq_before, mmr_arr
                            )
                            if mm_adv > 0.0:
                                min_eq_over_mm = min(min_eq_over_mm, eq_adv / mm_adv)
                            if is_liq:
                                _liquidate_all(t, full_adv, eq_adv, eq_before)
                                eq_curve[step_i + 1] = equity
                                hourly_net_r[step_i] = (equity - eq_before) / eq_before
                                hourly_gross_r[step_i] = (eq_adv - eq_before) / eq_before
                                continue

            # 1b. House intrabar asymmetric stop-loss / Chandelier trail / breakeven check
            bar_pre_price_pnl = 0.0
            bar_pre_funding_drag = 0.0
            bar_pre_fee = 0.0
            bar_pre_spr = 0.0
            bar_pre_slp = 0.0
            if stop_cfg is not None and step_i > 0:
                held_st = np.flatnonzero(qty_exec != 0.0)
                if len(held_st) > 0:
                    p_t_st = panel.p_fill[t]
                    for g_np in held_st:
                        g = int(g_np)
                        if not panel.next_bar_contiguous_same_epoch[t - 1, g]:
                            continue
                        op_v = float(panel.open_[t, g])
                        hi_v = float(panel.high[t, g])
                        lo_v = float(panel.low[t, g])
                        if not (math.isfinite(op_v) and math.isfinite(hi_v) and math.isfinite(lo_v)):
                            continue
                        side = 1 if qty_exec[g] > 0.0 else -1
                        sp = float(stop_px_arr[g])
                        hit_sl = (sp > 0.0) and ((lo_v <= sp) if side == 1 else (hi_v >= sp))
                        tp_hit = False
                        tp_px_v = 0.0
                        if (not hit_sl) and stop_cfg.tp_r_mult is not None and r_dist_arr[g] > 0.0:
                            tp_px_v = entry_px_arr[g] + side * stop_cfg.tp_r_mult * r_dist_arr[g]
                            tp_hit = (hi_v >= tp_px_v) if side == 1 else (lo_v <= tp_px_v)
                        if hit_sl or tp_hit:
                            fill_px = (min(op_v, sp) if side == 1 else max(op_v, sp)) if hit_sl else tp_px_v
                            dp_st = qty_exec[g] * (fill_px - last_fill_px[g])
                            fd_st = 0.0
                            if panel.funding_settles[t, g]:
                                fr = float(panel.funding_event_rate[t, g])
                                mc = float(panel.mark_close[t, g])
                                ref = mc if (math.isfinite(mc) and mc > 0.0) else fill_px
                                if math.isfinite(fr) and math.isfinite(ref) and ref > 0.0:
                                    fd_st = qty_exec[g] * ref * fr
                            not_st = abs(qty_exec[g]) * fill_px
                            hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g])
                            bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g])
                            s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g])
                            _, ff, sf, slf = compute_exit_cost_components(
                                hs, bs, s7, cost_m, stressed_stop=hit_sl, taker_fee=taker_fee, k_vol_slip=k_vol,
                                notional_usdt=not_st, size_coef=size_coef, size_ref_usdt=size_ref,
                            )
                            bar_pre_price_pnl += dp_st
                            bar_pre_funding_drag += fd_st
                            bar_pre_fee += not_st * ff
                            bar_pre_spr += not_st * sf
                            bar_pre_slp += not_st * slf
                            if sym_pnl_arr is not None:
                                sym_pnl_arr[g] += dp_st - fd_st - not_st * (ff + sf + slf)
                            tot_traded_not += not_st
                            if eq_before > 0.0:
                                tot_abs_dw += not_st / eq_before
                            n_trades += 1
                            if hit_sl:
                                stop_exits += 1
                                cooldown_until_t[g] = t + stop_cfg.cooldown_h
                            if fill_events is not None:
                                fill_events.append((int(panel.ts_ms[t]) * 1_000_000, g, float(fill_px), 0.0, float(not_st * (sf + slf))))
                            qty_exec[g] = 0.0
                            stop_px_arr[g] = 0.0
                            r_dist_arr[g] = 0.0
                            entry_px_arr[g] = 0.0
                            peak_fav_arr[g] = 0.0
                        else:
                            # Update peak_fav & tighten monotonically AFTER checking bar stop (zero look-ahead)
                            assert atr_24 is not None
                            atr_u = float(atr_24[t, g])
                            if side == 1:
                                if hi_v > peak_fav_arr[g]:
                                    peak_fav_arr[g] = hi_v
                                if r_dist_arr[g] > 0.0 and (peak_fav_arr[g] - entry_px_arr[g]) >= stop_cfg.breakeven_r * r_dist_arr[g]:
                                    be_px = entry_px_arr[g] + stop_cfg.breakeven_offset_r * r_dist_arr[g]
                                    new_sp = max(sp, be_px)
                                    if math.isfinite(atr_u) and atr_u > 0.0:
                                        new_sp = max(new_sp, peak_fav_arr[g] - stop_cfg.trail_atr_mult * atr_u)
                                    stop_px_arr[g] = new_sp
                            else:
                                if peak_fav_arr[g] == 0.0 or lo_v < peak_fav_arr[g]:
                                    peak_fav_arr[g] = lo_v
                                if r_dist_arr[g] > 0.0 and (entry_px_arr[g] - peak_fav_arr[g]) >= stop_cfg.breakeven_r * r_dist_arr[g]:
                                    be_px = entry_px_arr[g] - stop_cfg.breakeven_offset_r * r_dist_arr[g]
                                    new_sp = min(sp, be_px) if sp > 0.0 else be_px
                                    if math.isfinite(atr_u) and atr_u > 0.0:
                                        new_sp = min(new_sp, peak_fav_arr[g] + stop_cfg.trail_atr_mult * atr_u)
                                    stop_px_arr[g] = new_sp

            # 2. Mark-to-market price PnL & funding over (t-1 -> t)
            p_t = panel.p_fill[t]
            bar_price_pnl = bar_pre_price_pnl
            bar_funding_drag = bar_pre_funding_drag
            held_idxs = np.flatnonzero(qty_exec != 0.0)
            if step_i > 0 and len(held_idxs) > 0:
                for g_np in held_idxs:
                    g = int(g_np)
                    px_now = float(p_t[g])
                    if not (math.isfinite(px_now) and px_now > 0.0):
                        px_now = float(panel.ohlc4[t, g])
                    if not (math.isfinite(px_now) and px_now > 0.0):
                        px_now = float(last_fill_px[g])
                    if math.isfinite(last_fill_px[g]) and last_fill_px[g] > 0.0:
                        _dp_mtm = qty_exec[g] * (px_now - last_fill_px[g])
                        bar_price_pnl += _dp_mtm
                        if sym_pnl_arr is not None:
                            sym_pnl_arr[g] += _dp_mtm
                    if panel.funding_settles[t, g]:
                        fr = float(panel.funding_event_rate[t, g])
                        mc = float(panel.mark_close[t, g])
                        ref = mc if (math.isfinite(mc) and mc > 0.0) else px_now
                        if math.isfinite(fr) and math.isfinite(ref) and ref > 0.0:
                            _fd_mtm = qty_exec[g] * ref * fr
                            bar_funding_drag += _fd_mtm
                            if sym_pnl_arr is not None:
                                sym_pnl_arr[g] -= _fd_mtm

            equity = eq_before + bar_price_pnl - bar_funding_drag - (bar_pre_fee + bar_pre_spr + bar_pre_slp)
            tot_price_pnl += bar_price_pnl
            tot_funding -= bar_funding_drag
            tot_fee += bar_pre_fee
            tot_spr += bar_pre_spr
            tot_slp += bar_pre_slp

            # 3. Close-mark liquidation check
            if step_i > 0 and len(held_idxs) > 0:
                full_mk = np.where(np.isfinite(p_t) & (p_t > 0.0), p_t, last_fill_px)
                is_liq_c, _, mm_c, _ = check_cross_margin_liquidation(
                    qty_exec, full_mk, full_mk, equity, mmr_arr
                )
                if mm_c > 0.0:
                    min_eq_over_mm = min(min_eq_over_mm, equity / mm_c)
                if is_liq_c:
                    _liquidate_all(t, full_mk, equity, equity)
                    eq_curve[step_i + 1] = equity
                    hourly_net_r[step_i] = (equity - eq_before) / eq_before
                    hourly_gross_r[step_i] = bar_price_pnl / eq_before
                    continue

            # 4. External 25% UTC daily-loss circuit breaker
            halted = breaker.update(int(panel.ts_ms[t]), equity)
            bar_fee = 0.0
            bar_spr = 0.0
            bar_slp = 0.0

            def _exec_close(g: int, stressed: bool) -> None:
                nonlocal bar_fee, bar_spr, bar_slp, tot_traded_not, tot_abs_dw, n_trades
                px = float(p_t[g])
                if not (math.isfinite(px) and px > 0.0):
                    px = float(panel.ohlc4[t, g])
                if not (math.isfinite(px) and px > 0.0):
                    px = float(last_fill_px[g])
                notional = abs(qty_exec[g]) * px
                hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g])
                bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g])
                s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g])
                _, ff, sf, slf = compute_exit_cost_components(
                    hs, bs, s7, cost_m, stressed_stop=stressed, taker_fee=taker_fee, k_vol_slip=k_vol,
                    notional_usdt=notional, size_coef=size_coef, size_ref_usdt=size_ref,
                )
                bar_fee += notional * ff
                bar_spr += notional * sf
                bar_slp += notional * slf
                tot_traded_not += notional
                if equity > 0.0:
                    tot_abs_dw += notional / equity
                n_trades += 1
                if fill_events is not None:
                    fill_events.append((int(panel.ts_ms[t]) * 1_000_000, g, float(px), 0.0, float(notional * (sf + slf))))
                qty_exec[g] = 0.0
                if stop_cfg is not None:
                    stop_px_arr[g] = 0.0
                    r_dist_arr[g] = 0.0
                    entry_px_arr[g] = 0.0
                    peak_fav_arr[g] = 0.0

            if halted:
                if len(held_idxs) > 0:
                    for g_np in held_idxs:
                        _exec_close(int(g_np), stressed=True)
                    breaker_trips += 1
            else:
                # 5. Forced structural exits (delisting / halt / epoch / universe exit)
                for g_np in held_idxs:
                    g = int(g_np)
                    if not can_hold_all[t, g]:
                        _exec_close(g, stressed=False)

                # 6. Daily 00:00Z rebalance
                if panel.is_day_00[t]:
                    def _ref_px(g_i: int) -> float:
                        px_v = float(p_t[g_i])
                        if math.isfinite(px_v) and px_v > 0.0:
                            return px_v
                        px_v = float(panel.ohlc4[t, g_i])
                        if math.isfinite(px_v) and px_v > 0.0:
                            return px_v
                        return float(last_fill_px[g_i])

                    u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
                    u_idxs = np.flatnonzero(u_mask)
                    sig_out = sig_model.signal_at(panel, t, u_idxs, can_hold_all)
                    e_idxs = sig_out.idxs
                    held_now = np.flatnonzero(qty_exec != 0.0)
                    ref_px_vec = np.array([_ref_px(g_i) for g_i in range(n_sym)], dtype=np.float64)
                    cur_w = np.where(
                        np.isfinite(ref_px_vec) & (ref_px_vec > 0.0),
                        (qty_exec * ref_px_vec) / max(equity, 1e-12),
                        0.0,
                    )

                    tgt_w_full = np.zeros(n_sym, dtype=np.float64)
                    do_trade: set[int] = set()
                    if len(e_idxs) > 0:
                        key = (t, tuple(int(x) for x in e_idxs))
                        cov_ann = cov_cache.get(key)
                        if cov_ann is None:
                            w0 = max(0, t - 719)
                            cov_ann = estimate_shrunk_covariance_ann(
                                panel.r_1h[w0 : t + 1, e_idxs],
                                lambda_cov=lam_cov,
                                sigma_ann_floor=cfg.strategy.sigma_ann_floor,
                            )
                            cov_cache[key] = cov_ann
                        rm_raw = float(getattr(sig_out, "risk_mult", 1.0))
                        rm_bound = (0.25, 1.45) if stop_cfg is not None else (0.50, 1.50)
                        rm_eff = float(np.clip(rm_raw, rm_bound[0], rm_bound[1])) if math.isfinite(rm_raw) else 1.0
                        bm_raw = float(getattr(sig_out, "band_mult", 1.0))
                        bm_eff = float(np.clip(bm_raw, 0.50, 2.00)) if math.isfinite(bm_raw) else 1.0
                        sl_raw = getattr(sig_out, "sl_atr_mult", None)
                        sl_eff = (
                            float(np.clip(float(sl_raw), 6.0, 14.0))
                            if (stop_cfg is not None and sl_raw is not None and math.isfinite(float(sl_raw)))
                            else (float(stop_cfg.sl_atr_mult) if stop_cfg is not None else 10.0)
                        )
                        sig_vec = np.asarray(sig_out.signals, dtype=np.float64).copy()
                        cppi_m = 1.0
                        if stop_cfg is not None:
                            for loc_i, g_i in enumerate(e_idxs):
                                gi = int(g_i)
                                if t < cooldown_until_t[gi]:
                                    if abs(sig_vec[loc_i]) > 0.0:
                                        n_abstained_cd += 1
                                    sig_vec[loc_i] = 0.0
                                elif abs(sig_vec[loc_i]) < stop_cfg.abstention_thresh:
                                    if abs(sig_vec[loc_i]) > 0.0:
                                        n_abstained_cd += 1
                                    sig_vec[loc_i] = 0.0
                            cppi_m = compute_cppi_mult(
                                equity, peak_eq, stop_cfg.cppi_dd_limit, stop_cfg.cppi_floor, dd_start=stop_cfg.cppi_dd_start
                            )
                            cppi_sum += cppi_m
                            rm_sum += rm_eff
                            bm_sum += bm_eff
                            sl_sum += sl_eff
                            cppi_cnt += 1
                        vol_m = 1.0
                        if vol_scale_30d and step_i >= 720:
                            _rv_win = hourly_net_r[step_i - 720 : step_i]
                            _rv_std = float(np.std(_rv_win, ddof=1))
                            if math.isfinite(_rv_std) and _rv_std > 1e-12:
                                _rv_ann = _rv_std * math.sqrt(8760.0)
                                vol_m = float(np.clip(vol_scale_target / _rv_ann, vol_scale_floor, vol_scale_cap))
                        sigma_tgt_eff = sigma_tgt * rm_eff * cppi_m * vol_m
                        w_tgt = vol_norm_weights(sig_vec, sig_out.sigma_ann, cov_ann, sigma_tgt_eff, g_max)
                        if stop_cfg is not None and stop_cfg.net_cap is not None:
                            w_tgt = enforce_net_beta_cap(w_tgt, stop_cfg.net_cap * cppi_m, g_max)
                        c_1x = np.array(
                            [
                                compute_exit_cost_components(
                                    float(panel.tier_half_spread_bps[t, int(g)]),
                                    float(panel.tier_base_slip_bps[t, int(g)]),
                                    float(panel.sigma_720[t, int(g)]),
                                    cost_mult=1.0,
                                    stressed_stop=False,
                                    taker_fee=taker_fee,
                                    k_vol_slip=k_vol,
                                    notional_usdt=float(abs(w_tgt[loc_i]) * equity),
                                    size_coef=size_coef,
                                    size_ref_usdt=size_ref,
                                )[0]
                                for loc_i, g in enumerate(e_idxs)
                            ],
                            dtype=np.float64,
                        )
                        delta = compute_no_trade_buffer(w_tgt, 2.0 * c_1x, sigma_tgt_eff, kappa_b=kappa_b * bm_eff)
                        w_prev = cur_w[e_idxs]
                        exec_mask = (
                            (np.abs(w_tgt - w_prev) > delta)
                            | (w_tgt == 0.0)
                            | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                        )
                        if exec_slice_frac < 1.0:
                            # Phase 15 Step 3: slice non-forced rebalance deltas over days;
                            # forced exits (target 0) and sign flips execute in full today.
                            forced_mask = (w_tgt == 0.0) | (w_tgt * w_prev < 0.0)
                            w_tgt = apply_exec_slice(w_prev, w_tgt, exec_slice_frac, exec_mask & ~forced_mask)
                        for loc_i, g_i in enumerate(e_idxs):
                            g = int(g_i)
                            tgt_w_full[g] = w_tgt[loc_i]
                            if exec_mask[loc_i]:
                                do_trade.add(g)

                    e_set = set(int(x) for x in e_idxs)
                    for g_np in held_now:
                        g = int(g_np)
                        if g not in e_set:
                            tgt_w_full[g] = 0.0
                            do_trade.add(g)

                    if do_trade:
                        old_qty = qty_exec.copy()
                        new_qty = qty_exec.copy()
                        round_cands: list[int] = []
                        for g in sorted(do_trade):
                            if tgt_w_full[g] == 0.0:
                                new_qty[g] = 0.0
                            else:
                                round_cands.append(g)

                        if round_cands:
                            kept = [int(i) for i in np.flatnonzero(new_qty != 0.0) if int(i) not in do_trade]
                            kept_gross = sum(
                                abs(new_qty[g]) * float(ref_px_vec[g])
                                for g in kept
                                if math.isfinite(ref_px_vec[g]) and ref_px_vec[g] > 0.0
                            )
                            avail = max(g_max * equity - kept_gross, 0.0)
                            if avail <= 0.0:
                                for g in round_cands:
                                    new_qty[g] = 0.0
                                    n_rejected += 1
                                max_gross_trade = max(max_gross_trade, kept_gross / max(equity, 1e-12))
                            else:
                                tgt_nots = np.array([tgt_w_full[g] * equity for g in round_cands], dtype=np.float64)
                                q_res = round_portfolio_gmax(
                                    tgt_nots,
                                    avail,
                                    1.0,
                                    [float(p_t[g]) for g in round_cands],
                                    [panel.specs[g] for g in round_cands],
                                )
                                max_gross_trade = max(
                                    max_gross_trade,
                                    (kept_gross + q_res["gross_notional_usdt"]) / max(equity, 1e-12),
                                )
                                for k, g in enumerate(round_cands):
                                    new_qty[g] = float(q_res["qtys"][k])
                                    if q_res["orders"][k]["rejected"]:
                                        n_rejected += 1

                        changed = np.flatnonzero(np.abs(new_qty - old_qty) > 1e-12)
                        for g_np in changed:
                            g = int(g_np)
                            dq = abs(new_qty[g] - old_qty[g])
                            px = float(p_t[g])
                            if not (math.isfinite(px) and px > 0.0):
                                px = float(panel.ohlc4[t, g])
                            if not (math.isfinite(px) and px > 0.0):
                                px = float(last_fill_px[g])
                            if not (math.isfinite(px) and px > 0.0):
                                qty_exec[g] = new_qty[g]
                                continue
                            trd_not = dq * px
                            hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g])
                            bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g])
                            s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g])
                            _, ff, sf, slf = compute_exit_cost_components(
                                hs, bs, s7, cost_m,
                                stressed_stop=False,
                                taker_fee=taker_fee,
                                k_vol_slip=k_vol,
                                notional_usdt=trd_not,
                                size_coef=size_coef,
                                size_ref_usdt=size_ref,
                            )
                            bar_fee += trd_not * ff
                            bar_spr += trd_not * sf
                            bar_slp += trd_not * slf
                            if sym_pnl_arr is not None:
                                sym_pnl_arr[g] -= trd_not * (ff + sf + slf)
                            tot_traded_not += trd_not
                            if equity > 0.0:
                                tot_abs_dw += trd_not / equity
                            n_trades += 1
                            if fill_events is not None:
                                fill_events.append((int(panel.ts_ms[t]) * 1_000_000, g, float(px), float(new_qty[g]), float(trd_not * (sf + slf))))
                            if stop_cfg is not None:
                                old_s = int(np.sign(old_qty[g]))
                                new_s = int(np.sign(new_qty[g]))
                                if new_s == 0:
                                    stop_px_arr[g] = 0.0
                                    r_dist_arr[g] = 0.0
                                    entry_px_arr[g] = 0.0
                                    peak_fav_arr[g] = 0.0
                                elif old_s != new_s:
                                    assert atr_24 is not None
                                    atr_g = float(atr_24[t, g])
                                    rd = (sl_eff * atr_g) if (math.isfinite(atr_g) and atr_g > 0.0) else (0.05 * px)
                                    entry_px_arr[g] = px
                                    r_dist_arr[g] = rd
                                    stop_px_arr[g] = px - new_s * rd
                                    peak_fav_arr[g] = px
                            qty_exec[g] = new_qty[g]

            equity -= bar_fee + bar_spr + bar_slp
            tot_fee += bar_fee
            tot_spr += bar_spr
            tot_slp += bar_slp
            if equity <= 0.0:
                if equity < 0.0:
                    bankruptcy_shortfall += -equity
                equity = 0.0
                qty_exec.fill(0.0)
                ruin = True

            # Update last valid reference marks for held coins
            held_end = np.flatnonzero(qty_exec != 0.0)
            for g_np in held_end:
                g = int(g_np)
                if math.isfinite(p_t[g]) and p_t[g] > 0.0:
                    last_fill_px[g] = float(p_t[g])
                if math.isfinite(panel.tier_half_spread_bps[t, g]):
                    last_hs_bps[g] = float(panel.tier_half_spread_bps[t, g])
                if math.isfinite(panel.tier_base_slip_bps[t, g]):
                    last_bs_bps[g] = float(panel.tier_base_slip_bps[t, g])
                if math.isfinite(panel.sigma_720[t, g]):
                    last_sig720[g] = float(panel.sigma_720[t, g])

            if len(held_end) > 0 and equity > 0.0:
                g_h = float(np.sum(np.abs(qty_exec[held_end]) * last_fill_px[held_end])) / equity
                max_gross_hourly = max(max_gross_hourly, g_h)
                sum_gross_hourly += g_h
                net_h = abs(float(np.sum(qty_exec[held_end] * last_fill_px[held_end]))) / equity
                max_abs_net_hourly = max(max_abs_net_hourly, net_h)
            if equity > peak_eq:
                peak_eq = equity

            eq_curve[step_i + 1] = equity
            if eq_before > 0.0:
                hourly_net_r[step_i] = (equity - eq_before) / eq_before
                hourly_gross_r[step_i] = bar_price_pnl / eq_before

        metrics = compute_performance_summary(
            eq_curve=eq_curve,
            hourly_net_r=hourly_net_r,
            hourly_gross_r=hourly_gross_r,
            equity_start=equity_start,
            fees_usdt=tot_fee,
            spread_usdt=tot_spr,
            slippage_usdt=tot_slp,
            funding_income_usdt=tot_funding,
            price_pnl_usdt=tot_price_pnl,
            tot_traded_notional=tot_traded_not,
            tot_abs_dw=tot_abs_dw,
            n_trades=n_trades,
            n_rejected_orders=n_rejected,
            liquidations=liquidations,
            breaker_trips=breaker_trips,
            ruin=ruin,
            max_gross_trade=max_gross_trade,
            max_gross_hourly=max_gross_hourly,
            avg_gross_hourly=sum_gross_hourly / max(t_steps, 1),
            min_eq_over_mm=min_eq_over_mm,
            bankruptcy_shortfall_usdt=bankruptcy_shortfall,
            skip_mc=cfg.skip_mc,
            mc_seed=cfg.mc_seed,
            n_mc_paths=cfg.n_mc_paths,
        )
        if stop_cfg is not None:
            metrics["stop_exits"] = int(stop_exits)
            metrics["n_abstained_coin_days"] = int(n_abstained_cd)
            metrics["avg_cppi_mult"] = float(cppi_sum / cppi_cnt) if cppi_cnt > 0 else 1.0
            metrics["avg_risk_mult"] = float(rm_sum / cppi_cnt) if cppi_cnt > 0 else 1.0
            metrics["avg_band_mult"] = float(bm_sum / cppi_cnt) if cppi_cnt > 0 else 1.0
            metrics["avg_sl_atr_mult"] = float(sl_sum / cppi_cnt) if cppi_cnt > 0 else float(stop_cfg.sl_atr_mult)
            metrics["max_abs_net_hourly"] = float(max_abs_net_hourly)
        if sym_pnl_arr is not None:
            metrics["symbol_pnl_usdt"] = {
                panel.symbols[i]: float(sym_pnl_arr[i])
                for i in range(n_sym)
                if abs(float(sym_pnl_arr[i])) > 1e-9
            }
        return BacktestResult(
            strategy_name=cfg.strategy.name,
            slice_name=cfg.slice_name,
            universe=cfg.account.universe,
            metrics=metrics,
            equity_curve=eq_curve,
            hourly_net_r=hourly_net_r,
            hourly_gross_r=hourly_gross_r,
            fill_events=fill_events,
        )
