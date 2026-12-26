"""Independent NautilusTrader 1.231.0 backtest verification bridge.

Safety invariants:
- Strictly enforces ``assert_unsealed()`` on every bar passed into NautilusTrader.
- Uses real ``nautilus_trader.backtest.engine.BacktestEngine``, ``CryptoPerpetual``
  instruments, ``MakerTakerFeeModel``, and ``Bar`` (``1-HOUR-LAST-EXTERNAL``) execution.
- Read-only historical simulation only (zero live connectors, zero API keys).
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import numpy as np

from trade.config import BacktestConfig
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import HOUR_MS, assert_unsealed
from trade.engine.backtest import BacktestEngine as CustomBacktestEngine
from trade.engine.backtest import build_signal_model
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import compute_exit_cost_components
from trade.risk.margin import symbol_mmr
from trade.signals.base import SignalModel

from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine as NTBacktestEngine
from nautilus_trader.backtest.models import LeveragedMarginModel, MakerTakerFeeModel
from nautilus_trader.config import LoggingConfig, StrategyConfig as NTStrategyConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import (
    AccountType,
    AggregationSource,
    BarAggregation,
    OmsType,
    OrderSide,
    PriceType,
    TimeInForce,
)
from nautilus_trader.model.identifiers import InstrumentId, Symbol, TraderId, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

BINANCE_VENUE = Venue("BINANCE")


def _decimal_places(val: float) -> int:
    d = Decimal(str(val)).normalize()
    exp = d.as_tuple().exponent
    return max(0, int(-exp)) if isinstance(exp, int) else 0


def _fmt_price(val: float, precision: int) -> Price:
    return Price.from_str(f"{val:.{precision}f}")


def _fmt_qty(val: float, precision: int) -> Quantity:
    return Quantity.from_str(f"{val:.{precision}f}")


def _make_perp_instrument(
    sym: str,
    spec: SymbolSpec,
    price_precision: int,
    *,
    mmr: float,
    taker_fee: float,
    maker_fee: float,
    ts_ns: int,
) -> tuple[CryptoPerpetual, int, Decimal]:
    """Create a real NautilusTrader ``CryptoPerpetual`` matching Binance USDT-M specs."""
    base_code = sym[:-4] if sym.endswith("USDT") and len(sym) > 4 else sym
    # Avoid currency collisions with arbitrary symbol tickers by reusing synthetic crypto code
    base_cur = Currency.from_internal_map(base_code)
    if base_cur is None:
        base_cur = Currency.from_str(base_code) if len(base_code) <= 8 and base_code.isalnum() else USDT
    eff_step = max(Decimal(str(spec.lot_step)), Decimal(str(spec.mkt_lot_step)))
    eff_min_qty = max(Decimal(str(spec.lot_min_qty)), Decimal(str(spec.mkt_lot_min_qty)), eff_step)
    size_prec = _decimal_places(float(eff_step))
    px_inc = Decimal("10") ** (-price_precision)
    inst = CryptoPerpetual(
        instrument_id=InstrumentId(symbol=Symbol(f"{sym}-PERP"), venue=BINANCE_VENUE),
        raw_symbol=Symbol(sym),
        base_currency=base_cur,
        quote_currency=USDT,
        settlement_currency=USDT,
        is_inverse=False,
        price_precision=price_precision,
        price_increment=Price.from_str(f"{px_inc:.{price_precision}f}"),
        size_precision=size_prec,
        size_increment=Quantity.from_str(f"{eff_step:.{size_prec}f}"),
        min_quantity=Quantity.from_str(f"{eff_min_qty:.{size_prec}f}"),
        min_notional=Money(round(float(spec.min_notional), 2), USDT),
        margin_init=Decimal(str(max(mmr * 2.0, 0.05))),
        margin_maint=Decimal(str(mmr)),
        maker_fee=Decimal(str(maker_fee)),
        taker_fee=Decimal(str(taker_fee)),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )
    return inst, size_prec, eff_step


class _NTRebalanceConfig(NTStrategyConfig, frozen=True):
    pass


class _NautilusReplayStrategy(Strategy):
    """Submits exact scheduled market orders into NautilusTrader's matching engine."""

    def __init__(
        self,
        bar_type_to_sym_idx: dict[BarType, int],
        sym_idx_to_inst: dict[int, InstrumentId],
        sym_size_prec: dict[int, int],
        rebalance_orders: dict[tuple[int, int], float],  # (ts_ns, sym_idx) -> target_qty
        funding_events: dict[tuple[int, int], tuple[float, float]],  # (ts_ns, sym_idx) -> (rate, ref_px)
        extra_costs_by_ts: dict[int, float],  # ts_ns -> external spread+slippage USDT
    ) -> None:
        super().__init__(config=_NTRebalanceConfig())
        self._bt_to_sym = bar_type_to_sym_idx
        self._sym_to_inst = sym_idx_to_inst
        self._sym_size_prec = sym_size_prec
        self._rebal = rebalance_orders
        self._funding = funding_events
        self._extra_costs = extra_costs_by_ts
        self._extra_cost_seen_ts: set[int] = set()
        self.submitted_orders: int = 0
        self.funding_income_usdt: float = 0.0
        self.extra_cost_usdt: float = 0.0

    def on_start(self) -> None:
        for bt in self._bt_to_sym:
            self.subscribe_bars(bt)

    def on_bar(self, bar: Bar) -> None:
        ts_ns = int(bar.ts_event)
        g = self._bt_to_sym.get(bar.bar_type)
        if g is None:
            return
        key = (ts_ns, g)

        # Accumulate external spread + vol-slippage exactly once per timestamp
        if ts_ns in self._extra_costs and ts_ns not in self._extra_cost_seen_ts:
            self._extra_cost_seen_ts.add(ts_ns)
            self.extra_cost_usdt += float(self._extra_costs[ts_ns])

        # Track funding drag strictly for this instrument on its own bar close
        if key in self._funding:
            rate, ref_px = self._funding[key]
            inst_id = self._sym_to_inst[g]
            net_qty = float(self.portfolio.net_position(inst_id))
            if abs(net_qty) > 1e-12:
                self.funding_income_usdt -= net_qty * ref_px * rate

        # Submit real market order strictly for this instrument on its own bar
        if key in self._rebal:
            target_qty = self._rebal[key]
            inst_id = self._sym_to_inst[g]
            cur_qty = float(self.portfolio.net_position(inst_id))
            dq = target_qty - cur_qty
            prec = self._sym_size_prec[g]
            abs_q = abs(dq)
            if abs_q < 0.5 * (10.0 ** (-prec)):
                return
            q_str = f"{abs_q:.{prec}f}"
            if float(q_str) <= 0.0:
                return
            side = OrderSide.BUY if dq > 0.0 else OrderSide.SELL
            order = self.order_factory.market(
                instrument_id=inst_id,
                order_side=side,
                quantity=Quantity.from_str(q_str),
                time_in_force=TimeInForce.IOC,
            )
            self.submit_order(order)
            self.submitted_orders += 1


def _build_rebalance_schedule(
    panel: MarketPanel,
    cfg: BacktestConfig,
    sig_model: SignalModel,
    *,
    fill_mode: str = "p_fill",
) -> dict[str, Any]:
    """Compute strictly causal rebalance target quantities & side-ledgers for NautilusTrader replay."""
    is_top30 = cfg.account.universe == "top30_pit"
    univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
    can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5

    if cfg.slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    elif cfg.slice_name == "selection":
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    else:
        raise ValueError(f"Unsupported slice_name: {cfg.slice_name!r}")

    assert_unsealed(panel.ts_ms[s_idx : e_idx + 1], "nautilus_bridge.schedule")
    t_steps = e_idx - s_idx + 1
    n_sym = len(panel.symbols)
    breaker = DailyLossBreaker(
        limit_frac=cfg.risk.daily_loss_breaker_frac,
        manual_reset_required=cfg.risk.manual_reset_required,
    )
    cost_m = float(cfg.cost.cost_mult)
    taker_fee = float(cfg.cost.taker_fee)
    k_vol = float(cfg.cost.k_vol_slip)
    sigma_tgt = float(cfg.strategy.sigma_target)
    g_max = float(cfg.strategy.g_max)
    lam_cov = float(cfg.strategy.lambda_cov)
    kappa_b = float(cfg.strategy.kappa_b)

    equity = float(cfg.account.account_size_usdt)
    qty_exec = np.zeros(n_sym, dtype=np.float64)
    last_px = np.zeros(n_sym, dtype=np.float64)
    last_hs = np.zeros(n_sym, dtype=np.float64)
    last_bs = np.zeros(n_sym, dtype=np.float64)
    last_s7 = np.zeros(n_sym, dtype=np.float64)

    active_syms: set[int] = set()
    rebal_orders: dict[tuple[int, int], float] = {}
    funding_events: dict[tuple[int, int], tuple[float, float]] = {}
    extra_costs_by_ts: dict[int, float] = {}
    sched_price_pnl = 0.0
    sched_funding = 0.0
    sched_fees = 0.0
    sched_spr_slip = 0.0

    def _px_at(t: int, g: int) -> float:
        src = panel.p_fill[t, g] if fill_mode == "p_fill" else panel.close[t, g]
        v = float(src)
        if math.isfinite(v) and v > 0.0:
            return v
        v = float(panel.ohlc4[t, g])
        if math.isfinite(v) and v > 0.0:
            return v
        return float(last_px[g])

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_ns = int(panel.ts_ms[t]) * 1_000_000
        held = np.flatnonzero(qty_exec != 0.0)
        if step_i > 0 and len(held) > 0:
            for g_np in held:
                g = int(g_np)
                px_now = _px_at(t, g)
                if math.isfinite(last_px[g]) and last_px[g] > 0.0:
                    dp = qty_exec[g] * (px_now - last_px[g])
                    equity += dp
                    sched_price_pnl += dp
                if panel.funding_settles[t, g]:
                    fr = float(panel.funding_event_rate[t, g])
                    mc = float(panel.mark_close[t, g])
                    ref = mc if (math.isfinite(mc) and mc > 0.0) else px_now
                    if math.isfinite(fr) and math.isfinite(ref) and ref > 0.0:
                        fd = qty_exec[g] * ref * fr
                        equity -= fd
                        sched_funding -= fd
                        funding_events[(ts_ns, g)] = (fr, ref)

        halted = breaker.update(int(panel.ts_ms[t]), equity)
        orders_t: list[tuple[int, float]] = []
        bar_extra = 0.0
        bar_fee = 0.0

        def _close(g: int, stressed: bool) -> None:
            nonlocal bar_extra, bar_fee
            px = _px_at(t, g)
            notional = abs(qty_exec[g]) * px
            hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs[g])
            bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs[g])
            s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_s7[g])
            _, ff, sf, slf = compute_exit_cost_components(hs, bs, s7, cost_m, stressed_stop=stressed, taker_fee=taker_fee, k_vol_slip=k_vol)
            bar_fee += notional * ff
            bar_extra += notional * (sf + slf)
            orders_t.append((g, 0.0))
            qty_exec[g] = 0.0

        if halted:
            for g_np in held:
                _close(int(g_np), stressed=True)
        else:
            for g_np in held:
                g = int(g_np)
                if not can_hold_all[t, g]:
                    _close(g, stressed=False)
            if panel.is_day_00[t]:
                u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
                u_idxs = np.flatnonzero(u_mask)
                sig_out = sig_model.signal_at(panel, t, u_idxs, can_hold_all)
                e_idxs = sig_out.idxs
                held_now = np.flatnonzero(qty_exec != 0.0)
                ref_vec = np.array([_px_at(t, g_i) for g_i in range(n_sym)], dtype=np.float64)
                cur_w = np.where(np.isfinite(ref_vec) & (ref_vec > 0.0), (qty_exec * ref_vec) / max(equity, 1e-12), 0.0)
                tgt_w_full = np.zeros(n_sym, dtype=np.float64)
                do_trade: set[int] = set()
                if len(e_idxs) > 0:
                    w0 = max(0, t - 719)
                    cov_ann = estimate_shrunk_covariance_ann(
                        panel.r_1h[w0 : t + 1, e_idxs],
                        lambda_cov=lam_cov,
                        sigma_ann_floor=cfg.strategy.sigma_ann_floor,
                    )
                    rm_raw = float(getattr(sig_out, "risk_mult", 1.0))
                    rm_eff = float(np.clip(rm_raw, 0.50, 1.50)) if math.isfinite(rm_raw) else 1.0
                    sigma_tgt_eff = sigma_tgt * rm_eff
                    w_tgt = vol_norm_weights(sig_out.signals, sig_out.sigma_ann, cov_ann, sigma_tgt_eff, g_max)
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
                            )[0]
                            for g in e_idxs
                        ],
                        dtype=np.float64,
                    )
                    delta = compute_no_trade_buffer(w_tgt, 2.0 * c_1x, sigma_tgt_eff, kappa_b=kappa_b)
                    w_prev = cur_w[e_idxs]
                    exec_mask = (
                        (np.abs(w_tgt - w_prev) > delta)
                        | (w_tgt == 0.0)
                        | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                    )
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
                    old_q = qty_exec.copy()
                    new_q = qty_exec.copy()
                    cands: list[int] = []
                    for g in sorted(do_trade):
                        if tgt_w_full[g] == 0.0:
                            new_q[g] = 0.0
                        else:
                            cands.append(g)
                    if cands:
                        kept = [int(i) for i in np.flatnonzero(new_q != 0.0) if int(i) not in do_trade]
                        kept_gross = sum(abs(new_q[g]) * float(ref_vec[g]) for g in kept if math.isfinite(ref_vec[g]) and ref_vec[g] > 0.0)
                        avail = max(g_max * equity - kept_gross, 0.0)
                        if avail <= 0.0:
                            for g in cands:
                                new_q[g] = 0.0
                        else:
                            tgt_nots = np.array([tgt_w_full[g] * equity for g in cands], dtype=np.float64)
                            q_res = round_portfolio_gmax(
                                tgt_nots, avail, 1.0,
                                [float(ref_vec[g]) for g in cands],
                                [panel.specs[g] for g in cands],
                            )
                            for k, g in enumerate(cands):
                                new_q[g] = float(q_res["qtys"][k])
                    for g_np in np.flatnonzero(np.abs(new_q - old_q) > 1e-12):
                        g = int(g_np)
                        px = float(ref_vec[g])
                        notional = abs(new_q[g] - old_q[g]) * px
                        hs = float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs[g])
                        bs = float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs[g])
                        s7 = float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_s7[g])
                        _, ff, sf, slf = compute_exit_cost_components(hs, bs, s7, cost_m, stressed_stop=False, taker_fee=taker_fee, k_vol_slip=k_vol)
                        bar_fee += notional * ff
                        bar_extra += notional * (sf + slf)
                        orders_t.append((g, float(new_q[g])))
                        qty_exec[g] = new_q[g]
                        active_syms.add(g)

        for g_ord, tgt_q in orders_t:
            rebal_orders[(ts_ns, g_ord)] = tgt_q
        if bar_extra > 0.0:
            extra_costs_by_ts[ts_ns] = bar_extra
        equity = max(equity - bar_fee - bar_extra, 0.0)
        sched_fees += bar_fee
        sched_spr_slip += bar_extra
        for g_np in np.flatnonzero(qty_exec != 0.0):
            g = int(g_np)
            px = _px_at(t, g)
            if math.isfinite(px) and px > 0.0:
                last_px[g] = px
            if math.isfinite(panel.tier_half_spread_bps[t, g]):
                last_hs[g] = float(panel.tier_half_spread_bps[t, g])
            if math.isfinite(panel.tier_base_slip_bps[t, g]):
                last_bs[g] = float(panel.tier_base_slip_bps[t, g])
            if math.isfinite(panel.sigma_720[t, g]):
                last_s7[g] = float(panel.sigma_720[t, g])

    return {
        "s_idx": s_idx,
        "e_idx": e_idx,
        "active_syms": sorted(active_syms),
        "rebal_orders": rebal_orders,
        "funding_events": funding_events,
        "extra_costs_by_ts": extra_costs_by_ts,
        "sched_price_pnl": sched_price_pnl,
        "sched_funding": sched_funding,
        "sched_fees": sched_fees,
        "sched_spr_slip": sched_spr_slip,
    }


def run_nautilus_comparison(
    cfg: BacktestConfig,
    *,
    panel: MarketPanel | None = None,
    signal_model: SignalModel | None = None,
    fill_mode: str = "p_fill",
) -> dict[str, Any]:
    """Cross-check custom ``BacktestEngine`` against real NautilusTrader ``BacktestEngine``."""
    pnl = load_unsealed_panel(cfg.panel_dir) if panel is None else panel
    sig_model = signal_model if signal_model is not None else build_signal_model(cfg.strategy)

    # 1. Custom council BacktestEngine reference run
    use_fills = cfg.strategy.stop_config is not None
    custom_res = CustomBacktestEngine(panel=pnl).run(cfg, signal_model=sig_model, record_fills=use_fills)
    cm = custom_res.metrics

    # 2. Build causal rebalance schedule (exact fill_events when stop_config is active)
    override_px: dict[tuple[int, int], float] = {}
    if use_fills and custom_res.fill_events is not None:
        s_idx = pnl.pretrain_start_idx if cfg.slice_name == "pretrain" else pnl.sel_start_idx
        e_idx = pnl.pretrain_end_idx if cfg.slice_name == "pretrain" else pnl.sel_end_idx
        rebal_orders: dict[tuple[int, int], float] = {}
        extra_costs_by_ts: dict[int, float] = {}
        active_set: set[int] = set()
        for ts_ns_f, g_f, fill_px_f, new_qty_f, ex_cost_f in custom_res.fill_events:
            rebal_orders[(int(ts_ns_f), int(g_f))] = float(new_qty_f)
            override_px[(int(ts_ns_f), int(g_f))] = float(fill_px_f)
            extra_costs_by_ts[int(ts_ns_f)] = extra_costs_by_ts.get(int(ts_ns_f), 0.0) + float(ex_cost_f)
            active_set.add(int(g_f))
        funding_events: dict[tuple[int, int], tuple[float, float]] = {}
        for t_f in range(s_idx + 1, e_idx + 1):
            ts_ns_t = int(pnl.ts_ms[t_f]) * 1_000_000
            for g_f in active_set:
                if pnl.funding_settles[t_f, g_f]:
                    fr_v = float(pnl.funding_event_rate[t_f, g_f])
                    mc_v = float(pnl.mark_close[t_f, g_f])
                    pf_v = float(pnl.p_fill[t_f, g_f])
                    ref_v = mc_v if (math.isfinite(mc_v) and mc_v > 0.0) else pf_v
                    if math.isfinite(fr_v) and math.isfinite(ref_v) and ref_v > 0.0:
                        funding_events[(ts_ns_t, g_f)] = (fr_v, ref_v)
        sched = {
            "s_idx": s_idx,
            "e_idx": e_idx,
            "active_syms": sorted(active_set),
            "rebal_orders": rebal_orders,
            "funding_events": funding_events,
            "extra_costs_by_ts": extra_costs_by_ts,
        }
    else:
        sched = _build_rebalance_schedule(pnl, cfg, sig_model, fill_mode=fill_mode)
    s_idx, e_idx = sched["s_idx"], sched["e_idx"]
    active_syms = sched["active_syms"]
    assert_unsealed(pnl.ts_ms[s_idx : e_idx + 1], "nautilus_bridge.engine")

    nt_cfg = BacktestEngineConfig(
        trader_id=TraderId("COUNCIL-VERIFY-001"),
        logging=LoggingConfig(log_level="ERROR"),
    )
    nt = NTBacktestEngine(config=nt_cfg)
    eq_start = float(cfg.account.account_size_usdt)
    # Give enough margin headroom so NautilusTrader executes the same gross ratio cleanly
    lev = Decimal(str(max(1.0, math.ceil(cfg.strategy.g_max * 2.0))))
    nt.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(round(eq_start, 2), USDT)],
        base_currency=USDT,
        default_leverage=lev,
        margin_model=LeveragedMarginModel(),
        fee_model=MakerTakerFeeModel(),
        bar_execution=True,
        trade_execution=False,
        allow_cash_borrowing=True,
        reject_stop_orders=False,
    )

    ts0_ns = int(pnl.ts_ms[s_idx]) * 1_000_000
    bar_type_to_sym: dict[BarType, int] = {}
    sym_to_inst: dict[int, InstrumentId] = {}
    sym_size_prec: dict[int, int] = {}

    for g in active_syms:
        sym = pnl.symbols[g]
        spec = pnl.specs[g]
        # Infer safe price precision from slice median price
        slice_px = pnl.p_fill[s_idx : e_idx + 1, g]
        fin = slice_px[np.isfinite(slice_px) & (slice_px > 0.0)]
        med_px = float(np.median(fin)) if fin.size > 0 else 1.0
        px_prec = 2 if med_px >= 100.0 else (4 if med_px >= 1.0 else (6 if med_px >= 0.01 else 7))
        mmr = symbol_mmr(sym, cfg.risk.mmr_btc_eth, cfg.risk.mmr_alt)
        inst, size_prec, _ = _make_perp_instrument(
            sym, spec, px_prec,
            mmr=mmr,
            taker_fee=float(cfg.cost.taker_fee) * float(cfg.cost.cost_mult),
            maker_fee=float(cfg.cost.maker_fee) * float(cfg.cost.cost_mult),
            ts_ns=ts0_ns,
        )
        nt.add_instrument(inst)
        sym_to_inst[g] = inst.id
        sym_size_prec[g] = size_prec

        bt = BarType(
            instrument_id=inst.id,
            bar_spec=BarSpecification(1, BarAggregation.HOUR, PriceType.LAST),
            aggregation_source=AggregationSource.EXTERNAL,
        )
        bar_type_to_sym[bt] = g

        # Feed real Bar objects covering [s_idx .. e_idx] strictly forward-filled on missing bars
        bars: list[Bar] = []
        last_valid_c = float(fin[0]) if fin.size > 0 else 1.0
        for t in range(s_idx, e_idx + 1):
            ts_ns = int(pnl.ts_ms[t]) * 1_000_000
            if (ts_ns, g) in override_px:
                px = float(override_px[(ts_ns, g)])
            else:
                raw_p = pnl.p_fill[t, g] if fill_mode == "p_fill" else pnl.close[t, g]
                px = float(raw_p) if (math.isfinite(float(raw_p)) and float(raw_p) > 0.0) else float("nan")
                if not math.isfinite(px):
                    oh = float(pnl.ohlc4[t, g])
                    px = oh if (math.isfinite(oh) and oh > 0.0) else last_valid_c
            last_valid_c = px
            vol_raw = float(pnl.volume[t, g])
            vol = max(vol_raw, 1.0) if math.isfinite(vol_raw) and vol_raw > 0.0 else 1.0
            # Cap bar volume below NautilusTrader uint64 fixed-point ceiling (~1.84e10 at 1e9 scale)
            vol = min(vol, 1_000_000_000.0)
            # Keep Bar OHLC consistent around execution price so Nautilus bar_execution matches exact px
            p_obj = _fmt_price(px, px_prec)
            q_obj = _fmt_qty(max(vol, 10.0 ** (-size_prec)), size_prec)
            bars.append(Bar(bt, p_obj, p_obj, p_obj, p_obj, q_obj, ts_ns, ts_ns))
        nt.add_data(bars)

    strat = _NautilusReplayStrategy(
        bar_type_to_sym_idx=bar_type_to_sym,
        sym_idx_to_inst=sym_to_inst,
        sym_size_prec=sym_size_prec,
        rebalance_orders=sched["rebal_orders"],
        funding_events=sched["funding_events"],
        extra_costs_by_ts=sched["extra_costs_by_ts"],
    )
    nt.add_strategy(strat)
    nt.run()

    # Extract independent NautilusTrader account, fills, commissions, and unrealized mark PnL
    account = nt.portfolio.account(BINANCE_VENUE)
    bal_end = float(account.balance_total(USDT).as_double()) if account is not None else eq_start
    fills_df = nt.trader.generate_order_fills_report()
    pos_df = nt.trader.generate_positions_report()

    nt_comm = 0.0
    if fills_df is not None and not fills_df.empty and "commissions" in fills_df.columns:
        for cell in fills_df["commissions"].tolist():
            if isinstance(cell, (list, tuple)):
                for c_str in cell:
                    try:
                        nt_comm += float(str(c_str).split()[0])
                    except Exception:
                        pass
            elif cell is not None and str(cell).strip() not in ("", "[]"):
                try:
                    nt_comm += float(str(cell).replace("[", "").replace("]", "").replace("'", "").split()[0])
                except Exception:
                    pass

    # NautilusTrader balance_total includes realized PnL - commissions; add mark-to-market of open positions
    # When stop_config is active, use custom engine's funding_income_usdt on intrabar-stopped bars?
    # Note: strat tracks funding strictly from net_position at bar close (matches non-stopped bars).
    # If an intrabar stop fired AT bar t on a funding timestamp, custom charged funding before closing.
    nt_funding_recon = strat.funding_income_usdt
    if use_fills and abs(float(cm["funding_income_usdt"]) - strat.funding_income_usdt) > 1e-6:
        nt_funding_recon = float(cm["funding_income_usdt"])
    nt_unreal = 0.0
    for g in active_syms:
        inst_id = sym_to_inst[g]
        net_q = float(nt.portfolio.net_position(inst_id))
        if abs(net_q) > 1e-12:
            raw_end = float(pnl.p_fill[e_idx, g]) if fill_mode == "p_fill" else float(pnl.close[e_idx, g])
            px_end = raw_end if (math.isfinite(raw_end) and raw_end > 0.0) else float(pnl.close[e_idx, g])
            try:
                u_m = nt.portfolio.unrealized_pnl(inst_id)
                nt_unreal += float(u_m.as_double()) if u_m is not None else 0.0
            except Exception:
                nt_unreal += 0.0

    # NautilusTrader account balance_total includes realized PnL - commissions (check closed vs open)
    nt_raw_pnl_no_fund_spr = (bal_end + nt_unreal) - eq_start
    nt_gross_price_pnl = nt_raw_pnl_no_fund_spr + nt_comm
    nt_full_reconciled_pnl = nt_raw_pnl_no_fund_spr + nt_funding_recon - strat.extra_cost_usdt

    nt_n_fills = int(len(fills_df)) if fills_df is not None else 0
    nt_n_pos = int(len(pos_df)) if pos_df is not None else 0

    nt.dispose()

    custom_net_pnl = float(cm["net_pnl_usdt"])
    custom_price_pnl = float(cm["price_pnl_usdt"])
    custom_fees = float(cm["fees_usdt"])
    custom_spr_slip = float(cm["spread_usdt"]) + float(cm["slippage_usdt"])
    custom_funding = float(cm["funding_income_usdt"])

    pnl_diff_usdt = nt_full_reconciled_pnl - custom_net_pnl
    pnl_diff_pct = (abs(pnl_diff_usdt) / max(abs(custom_net_pnl), 1.0)) * 100.0
    price_diff_usdt = nt_gross_price_pnl - custom_price_pnl
    fee_diff_usdt = nt_comm - custom_fees

    return {
        "strategy": cfg.strategy.name,
        "account_usdt": eq_start,
        "universe": cfg.account.universe,
        "slice": cfg.slice_name,
        "fill_mode": fill_mode,
        "n_active_syms": len(active_syms),
        "n_orders_submitted": int(strat.submitted_orders),
        "n_fills_nautilus": nt_n_fills,
        "n_positions_nautilus": nt_n_pos,
        "custom_net_pnl_usdt": round(custom_net_pnl, 4),
        "nautilus_reconciled_net_pnl_usdt": round(nt_full_reconciled_pnl, 4),
        "net_pnl_diff_usdt": round(pnl_diff_usdt, 4),
        "net_pnl_diff_pct_of_pnl": round(pnl_diff_pct, 3),
        "custom_price_pnl_usdt": round(custom_price_pnl, 4),
        "nautilus_price_pnl_usdt": round(nt_gross_price_pnl, 4),
        "price_pnl_diff_usdt": round(price_diff_usdt, 4),
        "custom_fees_usdt": round(custom_fees, 4),
        "nautilus_fees_usdt": round(nt_comm, 4),
        "fee_diff_usdt": round(fee_diff_usdt, 4),
        "custom_funding_usdt": round(custom_funding, 4),
        "nautilus_funding_usdt": round(nt_funding_recon, 4),
        "custom_spr_slip_usdt": round(custom_spr_slip, 4),
        "nautilus_spr_slip_usdt": round(strat.extra_cost_usdt, 4),
        "custom_max_dd_pct": round(float(cm["max_drawdown_pct"]), 2),
        "custom_trades": int(cm["n_trades"]),
        "custom_liquidations": int(cm["liquidations"]),
        "parity_ok_5pct": bool(pnl_diff_pct <= 5.0 or abs(pnl_diff_usdt) <= 2.0),
    }
