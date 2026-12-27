"""Phase 15 Step 5 tests: K1v2 paper live signal parity vs backtest + stop helper + full-step smoke."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import build_signal_model
from trade.engine.paper import (
    PaperTradingEngine,
    _compute_coin_stats,
    _fund_roll168,
    _k1v2_blended_signals,
    _prem_roll168,
    _stop_fill_price,
)


@pytest.fixture(scope="module")
def panel():
    return load_unsealed_panel()


def _sel_t(panel) -> int:
    lo = panel.sel_start_idx + 24 * 60
    cand = np.flatnonzero(panel.is_day_00[lo:]) + lo
    return int(cand[0])


def _klines_df(panel, g: int, t_end: int, limit: int = 800) -> pd.DataFrame:
    lo = max(0, t_end - limit + 1)
    rows = slice(lo, t_end + 1)
    ts = panel.ts_ms[rows]
    return pd.DataFrame({
        "open_time": ts,
        "open": panel.open_[rows, g],
        "high": panel.high[rows, g],
        "low": panel.low[rows, g],
        "close": panel.close[rows, g],
        "volume": panel.volume[rows, g],
        "close_time": ts + 3_599_999,
        "quote_volume": panel.quote_volume[rows, g],
        "trades": panel.trades[rows, g],
        "taker_buy_volume": panel.taker_buy_volume[rows, g],
        "taker_buy_quote_volume": panel.taker_buy_quote_volume[rows, g],
        "ignore": 0,
    })


def _funding_df(panel, g: int, t_end: int) -> pd.DataFrame:
    m = panel.funding_settles[: t_end + 1, g]
    idx = np.flatnonzero(m)
    return pd.DataFrame({
        "fundingTime": panel.ts_ms[idx] + 3_600_000,
        "fundingRate": panel.funding_event_rate[idx, g],
        "fundingIntervalHours": panel.funding_interval_h[idx, g],
    })


def _premium_df(panel, g: int, t_end: int) -> pd.DataFrame:
    return pd.DataFrame({"open_time": panel.ts_ms[: t_end + 1], "premium_close": panel.premium_close[: t_end + 1, g]})


def test_stop_fill_price_helper() -> None:
    assert _stop_fill_price(1.0, 90.0, 100.0, 89.0, 101.0) == 90.0
    assert _stop_fill_price(1.0, 90.0, 85.0, 84.0, 86.0) == 85.0  # gap through stop fills at open
    assert _stop_fill_price(-1.0, 110.0, 100.0, 99.0, 111.0) == 110.0
    assert _stop_fill_price(1.0, 90.0, 100.0, 91.0, 101.0) is None


def test_k1v2_live_signal_parity_vs_backtest(panel) -> None:
    t = _sel_t(panel)
    ref = int(panel.ts_ms[t]) + 3_600_000
    u = np.flatnonzero(panel.in_top30[t] & panel.present[t])
    stats: dict[str, dict] = {}
    btc_g = panel.sym_to_idx["BTCUSDT"]
    for g in set(u.tolist()) | {btc_g}:
        st = _compute_coin_stats(_klines_df(panel, int(g), t), ref_ms=ref)
        if st is None:
            continue
        sym = panel.symbols[int(g)]
        st["fund_roll168"] = _fund_roll168(_funding_df(panel, int(g), t), ref)
        st["prem_roll168"] = _prem_roll168(_premium_df(panel, int(g), t), ref)
        stats[sym] = st
    elig = [panel.symbols[int(g)] for g in u if panel.symbols[int(g)] in stats]
    paper_map, w_live = _k1v2_blended_signals(stats, elig)
    bt = build_signal_model(get_strategy_preset("k1v2_adaptive_carry_2x")).signal_at(
        panel, t, u, panel.can_hold_next_top30)
    bt_map = {panel.symbols[int(g)]: float(s) for g, s in zip(bt.idxs, bt.signals)}
    common = [s for s in paper_map if s in bt_map]
    assert len(common) >= 10, f"too few common symbols: {len(common)}"
    diffs = np.array([abs(paper_map[s] - bt_map[s]) for s in common])
    assert float(np.median(diffs)) <= 0.05, f"median signal diff {float(np.median(diffs)):.4f} max {float(np.max(diffs)):.4f} w={w_live}"


class _FakeClient:
    """Panel-backed fake public client (no network) for full-step paper smoke."""

    def __init__(self, panel) -> None:
        self.panel = panel
        self._now: int | None = None
        self.specs = {s: panel.specs[i] for i, s in enumerate(panel.symbols)}

    def _bar(self, now_ms: int) -> int:
        return int(np.clip(np.searchsorted(self.panel.ts_ms, now_ms, side="right") - 1, 0, len(self.panel.ts_ms) - 1))

    def fetch_exchange_info(self):
        return self.specs

    def fetch_24h_tickers(self):
        bar = self._bar(int(self._now))  # type: ignore[arg-type]
        syms = [i for i in range(len(self.panel.symbols)) if self.panel.in_top30[bar, i]]
        rows = []
        for g in syms:
            qv = float(np.nansum(self.panel.quote_volume[max(0, bar - 23): bar + 1, g]))
            rows.append({"symbol": self.panel.symbols[g], "quoteVolume": qv})
        return pd.DataFrame(rows).sort_values("quoteVolume", ascending=False).reset_index(drop=True)

    def fetch_book_tickers(self):
        bar = self._bar(int(self._now))  # type: ignore[arg-type]
        out = {}
        for i, s in enumerate(self.panel.symbols):
            px = float(self.panel.close[bar, i]) if np.isfinite(self.panel.close[bar, i]) else 0.0
            if px > 0:
                out[s] = (px * 0.9995, px * 1.0005, px)
        return out

    def fetch_klines(self, symbol, interval="1h", limit=1000, drop_unclosed=True, now_ms=None):
        g = self.panel.sym_to_idx[symbol]
        ref = int(now_ms) if now_ms is not None else int(self._now)  # type: ignore[arg-type]
        t_end = self._bar(ref)
        df = _klines_df(self.panel, g, t_end, limit=int(limit))
        return df

    def fetch_funding_rates(self, symbol, limit=200):
        g = self.panel.sym_to_idx[symbol]
        return _funding_df(self.panel, g, len(self.panel.ts_ms) - 1).tail(int(limit)).reset_index(drop=True)

    def fetch_premium_klines(self, symbol, interval="1h", limit=1000, now_ms=None):
        g = self.panel.sym_to_idx[symbol]
        ref = int(now_ms) if now_ms is not None else int(self._now)  # type: ignore[arg-type]
        t_end = self._bar(ref)
        return _premium_df(self.panel, g, t_end).tail(int(limit)).reset_index(drop=True)


def test_full_step_smoke_and_idempotency(panel, tmp_path) -> None:
    t = _sel_t(panel)
    ref = int(panel.ts_ms[t]) + 3_600_000
    fake = _FakeClient(panel)
    fake._now = ref
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1v2_adaptive_carry_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=fake,  # type: ignore[arg-type]
        state_dir=tmp_path / "paper",
    )
    ev = eng.step(dry_run=False, now_ms=ref, allow_historical=True)
    assert ev["strategy"] == "k1v2_adaptive_carry_2x"
    assert ev["live_orders_disabled"] is True
    assert (tmp_path / "paper" / f"{eng.profile}_state.json").exists()
    ev2 = eng.step(dry_run=False, now_ms=ref, allow_historical=True)
    assert ev2["idempotent_skip"] is True


def _paper_bt_at(panel, t: int, preset_name: str, force_w):
    ref = int(panel.ts_ms[t]) + 3_600_000
    u = np.flatnonzero(panel.in_top30[t] & panel.present[t])
    stats: dict[str, dict] = {}
    btc_g = panel.sym_to_idx["BTCUSDT"]
    for g in set(u.tolist()) | {btc_g}:
        st = _compute_coin_stats(_klines_df(panel, int(g), t), ref_ms=ref)
        if st is None:
            continue
        sym = panel.symbols[int(g)]
        st["fund_roll168"] = _fund_roll168(_funding_df(panel, int(g), t), ref)
        st["prem_roll168"] = _prem_roll168(_premium_df(panel, int(g), t), ref)
        stats[sym] = st
    elig = [panel.symbols[int(g)] for g in u if panel.symbols[int(g)] in stats]
    paper_map, _w = _k1v2_blended_signals(stats, elig, force_w_carry=force_w)
    bt = build_signal_model(get_strategy_preset(preset_name)).signal_at(panel, t, u, panel.can_hold_next_top30)
    bt_map = {panel.symbols[int(g)]: float(s) for g, s in zip(bt.idxs, bt.signals)}
    return paper_map, bt_map


def test_signal_parity_multiday(panel) -> None:
    """Audit fix: parity over multiple days, not a single day/median only.

    Asserts pooled median |diff| <= 0.05 (audit found ~0.005 over 32 days) and
    sign-flip rate <= 5% (audit found 7/954 ≈ 0.7%; max diff can be large for
    individual coins and is reported, not asserted tight).
    """
    day_rows = np.flatnonzero(panel.is_day_00)
    start_pos = int(np.flatnonzero(day_rows == _sel_t(panel))[0])
    diffs: list[float] = []
    flips = total = 0
    for k in range(10):
        t = int(day_rows[start_pos + 7 * k])
        paper_map, bt_map = _paper_bt_at(panel, t, "k1v2_adaptive_carry_2x", None)
        common = [s for s in paper_map if s in bt_map]
        for s in common:
            diffs.append(abs(paper_map[s] - bt_map[s]))
            total += 1
            if paper_map[s] * bt_map[s] < 0:
                flips += 1
    assert total >= 100, f"too few common symbols {total}"
    med = float(np.median(diffs)); mx = float(np.max(diffs)); flip_rate = flips / max(total, 1)
    assert med <= 0.05, f"median diff {med:.4f} max {mx:.4f} flips {flips}/{total}"
    assert flip_rate <= 0.05, f"sign-flip rate {flip_rate:.3f} ({flips}/{total}) median {med:.4f} max {mx:.4f}"


def test_k1_fixed_signal_parity_and_support(panel) -> None:
    """K1 (fixed 50/50 blend) support: preset constructs in paper and signals match backtest."""
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1_c3_house_static_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=object(),  # type: ignore[arg-type]
    )
    assert eng.strategy.signal_family == "k1_c3_house_static"
    t = _sel_t(panel)
    paper_map, bt_map = _paper_bt_at(panel, t, "k1_c3_house_static_2x", 0.50)
    common = [s for s in paper_map if s in bt_map]
    assert len(common) >= 10
    med = float(np.median([abs(paper_map[s] - bt_map[s]) for s in common]))
    assert med <= 0.05, f"K1 fixed median diff {med:.4f}"


def test_sequential_positions_overlap(panel, tmp_path) -> None:
    """Position-level parity: sequential daily paper steps vs backtest signal set on last day."""
    import json as _json

    day_rows = np.flatnonzero(panel.is_day_00)
    start_pos = int(np.flatnonzero(day_rows == _sel_t(panel))[0])
    days = [int(day_rows[start_pos + i]) for i in range(5)]
    fake = _FakeClient(panel)
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("k1v2_adaptive_carry_2x"),
        account=AccountConfig(10_000.0, "top30_pit"),
        client=fake,  # type: ignore[arg-type]
        state_dir=tmp_path / "paper_seq",
    )
    ev = None
    for t in days:
        ref = int(panel.ts_ms[t]) + 3_600_000
        fake._now = ref
        ev = eng.step(dry_run=False, now_ms=ref, allow_historical=True)
    assert ev is not None and ev["idempotent_skip"] is False
    state = _json.loads((tmp_path / "paper_seq" / f"{eng.profile}_state.json").read_text())
    paper_syms = set(state.get("positions", {}).keys())
    bt = build_signal_model(get_strategy_preset("k1v2_adaptive_carry_2x")).signal_at(
        panel, days[-1], np.flatnonzero(panel.in_top30[days[-1]] & panel.present[days[-1]]), panel.can_hold_next_top30)
    bt_syms = {panel.symbols[int(g)] for g, s in zip(bt.idxs, bt.signals) if abs(float(s)) > 1e-9}
    assert paper_syms or bt_syms, "both position sets empty"
    overlap = len(paper_syms & bt_syms) / max(len(paper_syms | bt_syms), 1)
    assert overlap >= 0.60, f"position overlap {overlap:.2f} paper={sorted(paper_syms)[:8]} bt={sorted(bt_syms)[:8]}"
