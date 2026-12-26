# NautilusTrader 1.231.0 vs Custom `BacktestEngine` Comparison (Selection Slice)

All timestamps strictly unsealed (`2022-10-12 00:00Z .. 2023-12-16 22:00Z`).
Engine: real `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`, `Bar` `1-HOUR-LAST-EXTERNAL`).
Note: NautilusTrader computes position netting, fills, realized/unrealized PnL, and exact `0.0005` VIP 0 taker commissions independently. External spread, vol-slippage, and settled funding ledgers are reconciled separately because NautilusTrader's `Bar` matching engine does not automatically settle Binance perpetual funding rates.

| Strategy | Account | Universe | Fill Mode | Custom Net PnL | Nautilus Reconciled PnL | Δ PnL (USDT) | Δ % | Fee Diff (USDT) | Fills (NT) | Status |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `p1_e6` | \$10,000 | `top30_pit` | `p_fill` | +1,971.55 | +1,971.72 | +0.17 | 0.01% | +0.00 | 9571 | PASS |
| `p1_e6` | \$10,000 | `top30_pit` | `bar_close` | +1,971.55 | +2,133.04 | +161.49 | 8.19% | +3.06 | 9566 | FAIL |
| `p1_e6` | \$100 | `alt5_pit_nosurv` | `p_fill` | +9.41 | +9.41 | +0.00 | 0.01% | +0.00 | 660 | PASS |
| `n4_btcspill` | \$10,000 | `top30_pit` | `p_fill` | +2,691.27 | +2,691.30 | +0.02 | 0.00% | +0.00 | 8022 | PASS |
| `n4_btcspill_5x` | \$10,000 | `top30_pit` | `p_fill` | +18,800.28 | +18,799.71 | -0.57 | 0.00% | +0.00 | 4809 | PASS |
| `s1_e6_btc` | \$10,000 | `top30_pit` | `p_fill` | +2,659.55 | +2,659.62 | +0.07 | 0.00% | +0.00 | 8708 | PASS |

**Overall 5% Parity Gate:** FAIL
