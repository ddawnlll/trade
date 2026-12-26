"""Run independent NautilusTrader 1.231.0 vs custom BacktestEngine comparison (Phase 8 Step 3)."""

from __future__ import annotations

import json
from pathlib import Path

from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.nautilus_bridge import run_nautilus_comparison

OUT_DIR = Path(__file__).resolve().parent

CASES: tuple[tuple[str, float, str, str], ...] = (
    ("p1_e6", 10_000.0, "top30_pit", "p_fill"),
    ("p1_e6", 10_000.0, "top30_pit", "bar_close"),
    ("p1_e6", 100.0, "alt5_pit_nosurv", "p_fill"),
    ("n4_btcspill", 10_000.0, "top30_pit", "p_fill"),
    ("n4_btcspill_5x", 10_000.0, "top30_pit", "p_fill"),
    ("s1_e6_btc", 10_000.0, "top30_pit", "p_fill"),
)


def main() -> None:
    panel = load_unsealed_panel()
    results = []
    for preset, acct, univ, fmode in CASES:
        cfg = BacktestConfig(
            strategy=get_strategy_preset(preset),
            account=AccountConfig(account_size_usdt=acct, universe=univ),  # type: ignore[arg-type]
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        res = run_nautilus_comparison(cfg, panel=panel, fill_mode=fmode)
        results.append(res)
        print(
            f"{preset:15s} ${acct:>7.0f} {univ:15s} {fmode:9s} | "
            f"Custom={res['custom_net_pnl_usdt']:+10.2f} | NT={res['nautilus_reconciled_net_pnl_usdt']:+10.2f} | "
            f"Δ={res['net_pnl_diff_usdt']:+7.2f} ({res['net_pnl_diff_pct_of_pnl']:.2f}%) | "
            f"Fees Δ={res['fee_diff_usdt']:+6.2f} | {'PASS' if res['parity_ok_5pct'] else 'FAIL'}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "nautilus_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# NautilusTrader 1.231.0 vs Custom `BacktestEngine` Comparison (Selection Slice)",
        "",
        "All timestamps strictly unsealed (`2022-10-12 00:00Z .. 2023-12-16 22:00Z`).",
        "Engine: real `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`, `Bar` `1-HOUR-LAST-EXTERNAL`).",
        "Note: NautilusTrader computes position netting, fills, realized/unrealized PnL, and exact `0.0005` VIP 0 taker commissions independently. External spread, vol-slippage, and settled funding ledgers are reconciled separately because NautilusTrader's `Bar` matching engine does not automatically settle Binance perpetual funding rates.",
        "",
        "| Strategy | Account | Universe | Fill Mode | Custom Net PnL | Nautilus Reconciled PnL | Δ PnL (USDT) | Δ % | Fee Diff (USDT) | Fills (NT) | Status |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['strategy']}` | \\${r['account_usdt']:,.0f} | `{r['universe']}` | `{r['fill_mode']}` "
            f"| {r['custom_net_pnl_usdt']:+,.2f} | {r['nautilus_reconciled_net_pnl_usdt']:+,.2f} "
            f"| {r['net_pnl_diff_usdt']:+,.2f} | {r['net_pnl_diff_pct_of_pnl']:.2f}% "
            f"| {r['fee_diff_usdt']:+,.2f} | {r['n_fills_nautilus']} | {'PASS' if r['parity_ok_5pct'] else 'FAIL'} |"
        )
    all_ok = all(r["parity_ok_5pct"] for r in results)
    lines.extend(["", f"**Overall 5% Parity Gate:** {'PASS' if all_ok else 'FAIL'}"])
    (OUT_DIR / "nautilus_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
