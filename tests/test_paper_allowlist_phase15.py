"""Phase 15 Step 1 regression tests: paper engine must use an allowlist.

Previously a denylist in PaperTradingEngine.__init__ missed the Phase 13/14
families (meta13_*, looped10m_*), so those presets were silently accepted and
ran with the E6 scalar path — the wrong strategy in paper mode. The allowlist
(PAPER_SUPPORTED_FAMILIES) must reject everything except e6/n4_btcspill/s1_e6_btc
(until a family gets a true live implementation, e.g. K1 in Step 5).
"""

from __future__ import annotations

import pytest

from trade.config import AccountConfig, get_strategy_preset
from trade.engine.paper import PAPER_SUPPORTED_FAMILIES, PaperTradingEngine


@pytest.mark.parametrize(
    "preset",
    [
        "meta13_logreg",
        "meta13_hgb",
        "looped10m_sft",
        "looped10m_rl",
        "c3_ortho_n4_carry",
        "t4_xf_res",
        "m10b_1m_ppo",
        "h4_house_ppo",
        "k2_c3_intervals_ppo",
    ],
)
def test_paper_rejects_unsupported_families(preset: str) -> None:
    with pytest.raises(NotImplementedError):
        PaperTradingEngine(
            strategy=get_strategy_preset(preset),
            account=AccountConfig(10_000.0, "top30_pit"),
            client=object(),  # type: ignore[arg-type]  # never reached for rejected families
        )


@pytest.mark.parametrize("preset", ["p1_e6", "n4_btcspill", "s1_e6_btc", "n4_btcspill_5x", "k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"])
def test_paper_accepts_supported_families(preset: str) -> None:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset(preset),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=object(),  # type: ignore[arg-type]  # construction only; no network calls in __init__
    )
    assert eng.strategy.signal_family in PAPER_SUPPORTED_FAMILIES
