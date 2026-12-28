"""Unified model entry-point facade re-exporting all ``trade`` signal models."""

from __future__ import annotations

from trade.engine.backtest import build_signal_model
from trade.signals.base import SignalModel, SignalOutput
from trade.signals.c3_house_ppo import C3HouseNPZSignal, C3HousePPOTransformer
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal, CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.cross_asset_mtf import CrossAssetTradingTransformer
from trade.signals.daily_mtf import DailyMomentumTransformer, DailyMTFSignal
from trade.signals.e6_tsmom import E6TSMOMSignal
from trade.signals.house_rl_transformer import HouseCrossAssetTransformer, HouseNPZSignal, HouseRuleSignal
from trade.signals.k2_100m import K2Body, K2Config, K2DecisionLayer, K2Model, build_k2_model
from trade.signals.large_rl_transformer import LargeCrossAssetTradingTransformer
from trade.signals.looped_transformer import LoopedCrossAssetTradingTransformer
from trade.signals.meta_gate import MetaGatedSignal
from trade.signals.meta_linear import LinearMetaFactorPolicy, M5LinearSignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal, S1E6BTCBlendSignal
from trade.signals.transformer import CausalTradingTransformer, T4ResidualSignal

__all__ = [
    "C3HouseNPZSignal",
    "C3HousePPOTransformer",
    "CausalTradingTransformer",
    "CrossAssetTradingTransformer",
    "DailyMomentumTransformer",
    "DailyMTFSignal",
    "E6TSMOMSignal",
    "HouseCrossAssetTransformer",
    "HouseNPZSignal",
    "HouseRuleSignal",
    "K2Body",
    "K2Config",
    "K2DecisionLayer",
    "K2Model",
    "LargeCrossAssetTradingTransformer",
    "AdaptiveCarryTrendSignal",
    "LinearMetaFactorPolicy",
    "LoopedCrossAssetTradingTransformer",
    "MetaGatedSignal",
    "M5LinearSignal",
    "N4BTCSpilloverSignal",
    "S1E6BTCBlendSignal",
    "SignalModel",
    "SignalOutput",
    "T4ResidualSignal",
    "build_k2_model",
    "build_signal_model",
]
