"""Command-line interface for ``trade`` (research & read-only paper trading only)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from trade.config import (
    LIVE_ORDERS_DISABLED,
    AccountConfig,
    BacktestConfig,
    CostConfig,
    default_universe_for_account,
    get_strategy_preset,
    list_strategy_presets,
)
from trade.data.binance_public import BinancePublicClient
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import BacktestEngine
from trade.engine.paper import PaperTradingEngine
from trade.portfolio.rounding import min_valid_order_usdt

PARITY_TARGETS: tuple[tuple[str, float, str, float, float], ...] = (
    ("p1_e6", 10_000.0, "top30_pit", 1_971.55, 0.10),
    ("l3_e6_5x", 10_000.0, "top30_pit", 11_887.13, 0.50),
    ("n4_btcspill", 10_000.0, "top30_pit", 2_691.26, 0.50),
    ("n4_btcspill_5x", 10_000.0, "top30_pit", 18_800.10, 0.50),
    ("t4_xf_res", 10_000.0, "top30_pit", 2_174.42, 0.50),
)


def _cmd_backtest(args: argparse.Namespace) -> int:
    strat = get_strategy_preset(args.strategy)
    univ = args.universe if args.universe else default_universe_for_account(args.account)
    cfg = BacktestConfig(
        strategy=strat,
        account=AccountConfig(account_size_usdt=float(args.account), universe=univ),
        slice_name=args.slice,
        cost=CostConfig(cost_mult=float(args.cost_mult)),
        skip_mc=bool(args.skip_mc),
    )
    res = BacktestEngine().run(cfg)
    m = res.metrics
    summary = {
        "strategy": res.strategy_name,
        "slice": res.slice_name,
        "universe": res.universe,
        "cost_mult": cfg.cost.cost_mult,
        "equity_start_usdt": m["equity_start_usdt"],
        "equity_end_usdt": round(m["equity_end_usdt"], 2),
        "net_pnl_usdt": round(m["net_pnl_usdt"], 2),
        "net_return_pct": round(m["net_return_pct"], 2),
        "monthly_comp_return_pct": round(m["monthly_comp_return_pct"], 2),
        "ann_comp_return_pct": round(m["ann_comp_return_pct"], 2),
        "ann_log_growth": round(m["ann_log_growth"], 4),
        "net_sharpe": round(m["net_sharpe"], 4),
        "max_drawdown_pct": round(m["max_drawdown_pct"], 2),
        "p_dd30_12m": None if args.skip_mc else round(m["p_dd30_12m"], 4),
        "turnover_rt_per_yr": round(m["turnover_rt_per_yr"], 1),
        "liquidations": m["liquidations"],
        "breaker_trips": m["breaker_trips"],
        "conservation_err_usdt": m["conservation_err_usdt"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_parity(args: argparse.Namespace) -> int:
    panel = load_unsealed_panel()
    engine = BacktestEngine(panel=panel)
    ok_all = True
    print(f"{'Preset':16s} {'Actual':>11s} {'Target':>11s} {'|Diff|':>8s} {'Tol':>6s} {'ConsErr':>10s} {'Status':>7s}")
    for preset_name, acct_sz, univ, target_pnl, tol in PARITY_TARGETS:
        cfg = BacktestConfig(
            strategy=get_strategy_preset(preset_name),
            account=AccountConfig(account_size_usdt=acct_sz, universe=univ),
            slice_name="selection",
            skip_mc=True,
        )
        res = engine.run(cfg)
        actual = float(res.metrics["net_pnl_usdt"])
        diff = abs(actual - target_pnl)
        cons = float(res.metrics["conservation_err_usdt"])
        passed = (diff <= tol) and (cons < 1e-6)
        if not passed:
            ok_all = False
        print(f"{preset_name:16s} {actual:+11.2f} {target_pnl:+11.2f} {diff:8.4f} {tol:6.2f} {cons:10.2e} {'PASS' if passed else 'FAIL':>7s}")
    return 0 if ok_all else 1


def _cmd_check_exchange(args: argparse.Namespace) -> int:
    client = BinancePublicClient()
    specs = client.fetch_exchange_info()
    tickers = client.fetch_24h_tickers()
    books = client.fetch_book_tickers()
    univ_name = args.universe if args.universe else default_universe_for_account(args.account)
    elig = [str(s) for s in tickers["symbol"].tolist() if str(s) in specs]
    chosen = [s for s in elig if s not in ("BTCUSDT", "ETHUSDT")][:5] if univ_name == "alt5_pit_nosurv" else elig[:10]
    rows = []
    for sym in chosen:
        mid = books[sym][2] if sym in books else float("nan")
        min_ord = min_valid_order_usdt(mid, specs[sym]) if mid > 0 else float("nan")
        rows.append({
            "symbol": sym,
            "mid_price": round(mid, 6),
            "min_valid_order_usdt": round(min_ord, 2),
            "pct_of_account": round(min_ord / float(args.account) * 100.0, 2),
        })
    out = {
        "live_orders_disabled": LIVE_ORDERS_DISABLED,
        "live_pure_crypto_perps": len(specs),
        "account_usdt": float(args.account),
        "universe": univ_name,
        "sample_symbols": rows,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_verify_nautilus(args: argparse.Namespace) -> int:
    from trade.engine.nautilus_bridge import run_nautilus_comparison

    strat = get_strategy_preset(args.strategy)
    univ = args.universe if args.universe else default_universe_for_account(args.account)
    cfg = BacktestConfig(
        strategy=strat,
        account=AccountConfig(account_size_usdt=float(args.account), universe=univ),
        slice_name=args.slice,
        cost=CostConfig(cost_mult=float(args.cost_mult)),
        skip_mc=True,
    )
    res = run_nautilus_comparison(cfg, fill_mode=args.fill_mode)
    print(json.dumps(res, indent=2))
    return 0 if res["parity_ok_5pct"] else 1


def _cmd_paper_step(args: argparse.Namespace) -> int:
    strat = get_strategy_preset(args.strategy)
    if strat.signal_family in (
        "t4_xf_res", "m5_lin8", "m6a_dmtf", "m6b_dmtf", "m6c_dmtf",
        "m8_lin8_cal", "m9a_xasset", "m9b_xasset",
        "m10a_1m_sft", "m10b_1m_ppo", "m10c_1m_grpo",
        "c1_carry72", "c2_carry168", "c3_ortho_n4_carry", "c4_ortho_m10b_carry",
    ):
        raise NotImplementedError(
            "Live paper-step supports p1_e6, n4_btcspill, s1_e6_btc (and 2x/5x counterparts); "
            f"use backtest or verify-parity for {strat.name}."
        )
    univ = args.universe if args.universe else default_universe_for_account(args.account)
    engine = PaperTradingEngine(
        strategy=strat,
        account=AccountConfig(account_size_usdt=float(args.account), universe=univ),
        cost=CostConfig(cost_mult=float(args.cost_mult)),
    )
    event = engine.step(dry_run=bool(args.dry_run))
    print(json.dumps(event, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trade",
        description="Binance USDT-M perpetuals research & read-only paper-trading CLI (NO live orders).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("backtest", help="Run unsealed historical backtest.")
    pb.add_argument("--strategy", default="p1_e6", choices=list_strategy_presets())
    pb.add_argument("--account", type=float, default=100.0)
    pb.add_argument("--universe", default=None, choices=["top30_pit", "alt5_pit_nosurv"])
    pb.add_argument("--slice", default="selection", choices=["pretrain", "selection"])
    pb.add_argument("--cost-mult", type=float, default=1.0)
    pb.add_argument("--skip-mc", action="store_true")
    pb.set_defaults(func=_cmd_backtest)

    pv = sub.add_parser("verify-parity", help="Verify exact PnL parity against locked research benchmarks.")
    pv.set_defaults(func=_cmd_verify_parity)

    pn = sub.add_parser("verify-nautilus", help="Cross-check custom backtest against NautilusTrader 1.231.0.")
    pn.add_argument("--strategy", default="p1_e6", choices=list_strategy_presets())
    pn.add_argument("--account", type=float, default=10_000.0)
    pn.add_argument("--universe", default=None, choices=["top30_pit", "alt5_pit_nosurv"])
    pn.add_argument("--slice", default="selection", choices=["pretrain", "selection"])
    pn.add_argument("--cost-mult", type=float, default=1.0)
    pn.add_argument("--fill-mode", default="p_fill", choices=["p_fill", "bar_close"])
    pn.set_defaults(func=_cmd_verify_nautilus)

    pc = sub.add_parser("check-exchange", help="Read-only public Binance exchangeInfo min-order check.")
    pc.add_argument("--account", type=float, default=100.0)
    pc.add_argument("--universe", default=None, choices=["top30_pit", "alt5_pit_nosurv"])
    pc.set_defaults(func=_cmd_check_exchange)

    pp = sub.add_parser("paper-step", help="Run one read-only paper-trading step on live public bars.")
    pp.add_argument("--strategy", default="p1_e6", choices=list_strategy_presets())
    pp.add_argument("--account", type=float, default=100.0)
    pp.add_argument("--universe", default=None, choices=["top30_pit", "alt5_pit_nosurv"])
    pp.add_argument("--cost-mult", type=float, default=1.0)
    pp.add_argument("--dry-run", action="store_true")
    pp.set_defaults(func=_cmd_paper_step)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
