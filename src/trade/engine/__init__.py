"""Execution engines: deterministic historical backtest and read-only paper trading.

Lazy exports avoid an import cycle when signal modules import ``trade.engine.house_rl_env``
or ``trade.engine.rl_env`` before the backtest facade is ready.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "PaperTradingEngine",
    "build_signal_model",
    "compute_performance_summary",
]

_BACKTEST_EXPORTS = ("BacktestEngine", "BacktestResult", "build_signal_model")


def __getattr__(name: str) -> Any:
    if name in _BACKTEST_EXPORTS:
        from trade.engine import backtest

        return getattr(backtest, name)
    if name == "compute_performance_summary":
        from trade.engine.metrics import compute_performance_summary

        return compute_performance_summary
    if name == "PaperTradingEngine":
        from trade.engine.paper import PaperTradingEngine

        return PaperTradingEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
