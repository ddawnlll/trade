"""Binance USDT-M perpetuals research and shadow/paper-trading package.

Hard safety invariant: this package is strictly read-only / research / paper-trading.
Live order placement, exchange API keys, and HMAC request signing are prohibited.
"""

from __future__ import annotations

from trade.config import (
    LIVE_ORDERS_DISABLED,
    AccountConfig,
    BacktestConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
    get_strategy_preset,
    list_strategy_presets,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LIVE_ORDERS_DISABLED",
    "AccountConfig",
    "BacktestConfig",
    "CostConfig",
    "RiskConfig",
    "StrategyConfig",
    "get_strategy_preset",
    "list_strategy_presets",
]
