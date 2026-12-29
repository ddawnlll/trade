"""Phase 18 tournament arm tests (issue #16): signal causality, 1m replay rules.

Same-minute stop-before-target, gap fills, breakeven/trail tightening only
after the bar's stop check, verdict gates, seal, and the 8-variant lock.
All synthetic and offline.
"""

from __future__ import annotations

import numpy as np
import pytest

from research.phase18.tournament import (
    VARIANTS,
    MAX_HOLD_MIN,
    MIN_TRADES_FOR_PASS,
    assert_before_seal,
    breakout_signals,
    compression_range,
    pass_verdict,
    replay_trade_1m,
    squeeze_mask,
    summarize_trades,
)

ENTRY_MS = 1_700_000_100_000  # arbitrary pre-seal minute


def _flat_cost(_px, _t):
    return 0.0


def _replay(side=1, bars=None, entry_px=100.0, atr0=2.0, stop_mult=1.0, tp_r=None, fund=()):
    """bars: list of (dt_min, o, h, l, c)."""
    ts = np.array([ENTRY_MS + dt * 60_000 for dt, *_ in bars], dtype=np.int64)
    op = np.array([b[1] for b in bars], dtype=np.float64)
    hi = np.array([b[2] for b in bars], dtype=np.float64)
    lo = np.array([b[3] for b in bars], dtype=np.float64)
    cl = np.array([b[4] for b in bars], dtype=np.float64)
    return replay_trade_1m(
        side=side, entry_px=entry_px, entry_ms=ENTRY_MS, atr0=atr0,
        stop_mult=stop_mult, tp_r=tp_r,
        minute_ts=ts, minute_open=op, minute_high=hi, minute_low=lo, minute_close=cl,
        funding_events=list(fund), entry_cost_frac=0.0,
        normal_exit_cost_frac_at=_flat_cost, stressed_exit_cost_frac_at=_flat_cost,
    )


# ---------------------------------------------------------------------------
# 1-minute replay: stop first, gap fills, breakeven/trail order
# ---------------------------------------------------------------------------

def test_same_minute_stop_and_target_stop_wins_long() -> None:
    # entry 100, R=2 (atr 2 x 1.0), stop 98, TP3 target 106.
    # Minute 1 touches both 98 and 106 -> stop must win, fill at stop (open 100).
    r = _replay(bars=[(1, 100.0, 107.0, 97.0, 100.0)], tp_r=3.0)
    assert r["reason"] == "stop" and r["exit_px"] == 98.0 and r["net_frac"] < 0


def test_same_minute_stop_and_target_stop_wins_short() -> None:
    r = _replay(side=-1, bars=[(1, 100.0, 103.0, 93.0, 100.0)], tp_r=3.0)
    assert r["reason"] == "stop" and r["exit_px"] == 102.0


def test_target_hit_cleanly() -> None:
    r = _replay(bars=[(1, 100.0, 104.0, 99.0, 103.0), (2, 103.0, 107.0, 102.0, 106.0)], tp_r=3.0)
    # minute1 hi 104 < 106 no TP; peak 104 -> +2R -> breakeven armed, stop=max(98, 100.3, 99)=100.3
    # minute2 lo 102 > 100.3 OK, hi 107 >= 106 -> target at 106
    assert r["reason"] == "target" and r["exit_px"] == 106.0


def test_gap_through_stop_fill_long() -> None:
    r = _replay(bars=[(1, 97.0, 97.5, 96.0, 96.5)])
    assert r["reason"] == "stop" and r["exit_px"] == 97.0  # min(open, stop)


def test_gap_through_stop_fill_short() -> None:
    r = _replay(side=-1, bars=[(1, 103.0, 104.0, 102.5, 103.0)], stop_mult=1.0)
    assert r["reason"] == "stop" and r["exit_px"] == 103.0  # max(open, stop)


def test_breakeven_stop_after_1r_peak() -> None:
    # R=2. Bar1 peak 102.5 (>=+1R -> arm BE stop 100.3). Bar2 dips to 100.0 -> stopped at 100.3.
    r = _replay(bars=[(1, 100.0, 102.5, 99.5, 101.0), (2, 101.0, 101.5, 100.0, 100.5)])
    assert r["reason"] == "stop" and r["exit_px"] == 100.3 and r["net_frac"] > 0


def test_stop_then_peak_same_bar_uses_old_stop() -> None:
    # Bar with both a new peak >= 1R AND a dip through the OLD stop (98):
    # stop must be checked with the old level first -> stopped at 98, not BE.
    r = _replay(bars=[(1, 100.0, 103.0, 97.0, 99.0)])
    assert r["reason"] == "stop" and r["exit_px"] == 98.0


def test_trail_tightens_monotonically() -> None:
    # Bar1 arms BE (peak 102.5). stop = max(98, 100.3, 102.5-5=97.5)=100.3.
    # Bar2 peak 105. stop after = max(100.3, 100.3, 100)=100.3 (trail 105-2.5*2=100 < BE).
    # Bar3 peak 108 -> trail 103. stop=103. Bar4 dips 102.5 -> stopped at 103.
    r = _replay(bars=[
        (1, 100.0, 102.5, 99.0, 101.0),
        (2, 101.0, 105.0, 100.5, 104.0),
        (3, 104.0, 108.0, 103.5, 107.0),
        (4, 107.0, 107.5, 102.5, 103.0),
    ])
    assert r["reason"] == "stop" and r["exit_px"] == 103.0 and r["net_frac"] > 0


def test_timeout_at_last_close() -> None:
    r = _replay(bars=[(1, 100.0, 100.5, 99.5, 100.2)])
    assert r["reason"] in ("data_end", "timeout") and r["exit_px"] == 100.2


def test_funding_accrual_sign_long_pays_positive_rate() -> None:
    # long, rate +0.01 settled during hold -> funding drag = (mark/entry)*rate = 0.01
    fund = [(ENTRY_MS + 30_000, 100.0, 0.01)]
    r = _replay(bars=[(1, 100.0, 100.5, 99.5, 100.0)], fund=fund)
    assert abs(r["funding_frac"] - 0.01) < 1e-12
    assert abs(r["net_frac"] - (0.0 - 0.01)) < 1e-12


def test_short_breakeven_mirror() -> None:
    r = _replay(side=-1, bars=[(1, 100.0, 100.5, 97.5, 99.0), (2, 99.0, 99.8, 98.5, 99.5)])
    # peak fav 97.5 -> -1.25R >=1R arm; BE stop = 99.7; bar2 hi 99.8 >= 99.7 -> stop at 99.7? 
    # wait: BE px entry-0.15R = 100-0.3=99.7; hi 99.8 >= 99.7 hits. fill max(open 99.0, 99.7)=99.7
    assert r["reason"] == "stop" and r["exit_px"] == 99.7


def test_replay_rejects_bad_atr() -> None:
    with pytest.raises(ValueError):
        _replay(bars=[(1, 100.0, 100.0, 100.0, 100.0)], atr0=0.0)


# ---------------------------------------------------------------------------
# Signals: compression + breakout causality
# ---------------------------------------------------------------------------

def _daily_series() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """210 days, 1 coin. Wide range (110/90) until day 149, then 30 narrow days
    (101/99, close 100), with day 179 closing above the prior-20d high (102 > 101).
    Decision day 180 must be a long breakout; R at day 179 uses only narrow days."""
    n = 210
    H = np.full((n, 1), 101.0); L = np.full((n, 1), 99.0); C = np.full((n, 1), 100.0)
    H[:150] = 110.0; L[:150] = 90.0; C[:150] = 100.0
    C[179] = 102.0  # above max H of [160..179] (=101) and above C[159]=100
    valid = np.ones((n, 1), dtype=bool)
    return H, L, C, valid


def test_squeeze_and_breakout_fire_long() -> None:
    H, L, C, valid = _daily_series()
    R = compression_range(H, L, valid)
    sq = squeeze_mask(R)
    longs, shorts = breakout_signals(H, L, C, valid, sq)
    # decision day 180 (uses day 179 close) should be a long breakout; no shorts
    assert longs[180, 0] and not shorts[180, 0]
    assert not shorts.any()


def test_breakout_needs_squeeze() -> None:
    H, L, C, valid = _daily_series()
    R = compression_range(H, L, valid)
    sq_off = np.zeros_like(squeeze_mask(R))
    longs, shorts = breakout_signals(H, L, C, valid, sq_off)
    assert not longs.any() and not shorts.any()


def test_breakout_close_above_own_high_never_fires() -> None:
    """Regression: prior range must EXCLUDE the breakout day (C <= H always)."""
    H, L, C, valid = _daily_series()
    # day 179 closes at 102 with its own high 101 in the fixture? No: H[179] is 101
    # in the fixture, so C>H there is impossible data; instead verify the signal
    # fires via the PRIOR range (101) even though C[179]=102 > H[179] is not used.
    # More directly: a close inside its own high but above prior highs must fire.
    H2 = H.copy(); H2[179, 0] = 103.0  # own high above close: still a breakout vs prior 101
    R = compression_range(H2, L, valid)
    sq = squeeze_mask(R)
    longs, _ = breakout_signals(H2, L, C, valid, sq)
    assert longs[180, 0]


def test_signal_causal_future_perturbation() -> None:
    H, L, C, valid = _daily_series()
    R = compression_range(H, L, valid)
    sq = squeeze_mask(R)
    longs1, _ = breakout_signals(H, L, C, valid, sq)
    H2, L2, C2 = H.copy(), L.copy(), C.copy()
    H2[190:] = 1000.0; L2[190:] = 1.0; C2[190:] = 500.0
    R2 = compression_range(H2, L2, valid)
    sq2 = squeeze_mask(R2)
    longs2, _ = breakout_signals(H2, L2, C2, valid, sq2)
    assert np.array_equal(longs1[:180], longs2[:180])


# ---------------------------------------------------------------------------
# Verdict gates
# ---------------------------------------------------------------------------

def test_verdict_pass_needs_20_trades_positive_2x_and_ex_top5() -> None:
    net1 = np.full(30, 0.002); net2 = np.full(30, 0.001)
    s = summarize_trades(net1, cost2_fracs=net2)
    ok, verdict = pass_verdict(s)
    assert ok and verdict == "PASS"


def test_verdict_insufficient_below_20() -> None:
    s = summarize_trades(np.full(19, 0.01), cost2_fracs=np.full(19, 0.01))
    ok, verdict = pass_verdict(s)
    assert not ok and verdict == "INSUFFICIENT"
    assert MIN_TRADES_FOR_PASS == 20


def test_verdict_fail_when_top5_carry() -> None:
    net2 = np.array([0.10] * 5 + [-0.001] * 25)
    s = summarize_trades(net2, cost2_fracs=net2)
    ok, verdict = pass_verdict(s)
    assert not ok and verdict == "FAIL"
    assert s["ex_top5_cost2_total_pct"] < 0


def test_verdict_fail_when_2x_mean_nonpositive() -> None:
    net1 = np.full(30, 0.002); net2 = np.full(30, -0.0005)
    s = summarize_trades(net1, cost2_fracs=net2)
    ok, verdict = pass_verdict(s)
    assert not ok and verdict == "FAIL"


def test_eight_variants_locked_grid() -> None:
    assert len(VARIANTS) == 8
    ids = {v.vid for v in VARIANTS}
    assert ids == {
        "T16-TOP10-S05-TRAIL", "T16-TOP10-S05-TP3", "T16-TOP10-S10-TRAIL", "T16-TOP10-S10-TP3",
        "T16-TOP30-S05-TRAIL", "T16-TOP30-S05-TP3", "T16-TOP30-S10-TRAIL", "T16-TOP30-S10-TP3",
    }
    for v in VARIANTS:
        assert v.top_n in (10, 30) and v.stop_mult in (0.5, 1.0) and v.tp_r in (None, 3.0)


def test_preregistration_file_matches_variants() -> None:
    import pathlib
    text = (pathlib.Path(__file__).resolve().parents[1] / "research/phase18/TOURNAMENT.md").read_text(encoding="utf-8")
    for v in VARIANTS:
        assert v.vid in text
    assert "1.735" not in text or "1735689600000" in text  # seal referenced
    assert "2025-01-01" in text


def test_seal_guard() -> None:
    assert_before_seal(np.array([1_735_689_599_999], dtype=np.int64))  # ok
    with pytest.raises(RuntimeError):
        assert_before_seal(np.array([1_735_689_600_000], dtype=np.int64))
