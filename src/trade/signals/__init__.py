"""Signal model interfaces and implementations (E6, N4, S1, M5, M6a-c, T4)."""

from __future__ import annotations

from trade.signals.base import SignalModel, SignalOutput
from trade.signals.daily_mtf import DailyMomentumTransformer, DailyMTFSignal
from trade.signals.e6_tsmom import E6TSMOMSignal
from trade.signals.factors import build_daily_features_12
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal
from trade.signals.k2_100m import K2DecisionLayer, K2Model, build_k2_model
from trade.signals.k2_decision_loss import (
    DecisionEpisodeBatch,
    DecisionLossConfig,
    DecisionLossOutput,
    build_decision_episode,
    compute_decision_loss,
    decision_weights_from_layer,
    simulate_decision_episode,
)
from trade.signals.looped_transformer import LoopedCrossAssetTradingTransformer
from trade.signals.meta_gate import MetaGatedSignal
from trade.signals.meta_linear import LinearMetaFactorPolicy, M5LinearSignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal, S1E6BTCBlendSignal
from trade.signals.transformer import CausalTradingTransformer, T4ResidualSignal

__all__ = [
    "CausalTradingTransformer",
    "DailyMomentumTransformer",
    "DailyMTFSignal",
    "E6TSMOMSignal",
    "AdaptiveCarryTrendSignal",
    "DecisionEpisodeBatch",
    "DecisionLossConfig",
    "DecisionLossOutput",
    "K2DecisionLayer",
    "K2Model",
    "LinearMetaFactorPolicy",
    "build_k2_model",
    "LoopedCrossAssetTradingTransformer",
    "MetaGatedSignal",
    "M5LinearSignal",
    "N4BTCSpilloverSignal",
    "S1E6BTCBlendSignal",
    "SignalModel",
    "SignalOutput",
    "T4ResidualSignal",
    "build_decision_episode",
    "build_daily_features_12",
    "compute_decision_loss",
    "decision_weights_from_layer",
    "simulate_decision_episode",
]
