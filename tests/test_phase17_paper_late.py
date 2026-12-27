"""Phase 17 paper scheduler late-run tests & stateful Selection equity parity."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.phase16.paper_parity_check import PanelExactFakeClient
from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import BacktestEngine
from trade.engine.paper import HOUR_MS, MINUTE_MS, PaperTradingEngine
from trade.portfolio.rounding import SymbolSpec


def _utc_ms(y: int, m: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, s, tzinfo=timezone.utc).timestamp() * 1000)


class _LateRunFakeClient:
    """Fake client with identical underlying prices/volumes at 01:05 and 10:00 UTC,
    while deliberately poisoning live wall-clock bookTicker and 24h tickers if called on late run."""

    def __init__(self, ref_0100_ms: int, *, omit_0105_1m: bool = False, poison_live_quotes: bool = False) -> None:
        self.ref_0100_ms = int(ref_0100_ms)
        self.omit_0105_1m = omit_0105_1m
        self.poison_live_quotes = poison_live_quotes
        self.syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
        self.prices_0105 = {"BTCUSDT": 50000.0, "ETHUSDT": 3000.0, "SOLUSDT": 100.0, "XRPUSDT": 0.60, "DOGEUSDT": 0.12}
        self.qv_24h = {"BTCUSDT": 1.0e9, "ETHUSDT": 8.0e8, "SOLUSDT": 5.0e8, "XRPUSDT": 3.0e8, "DOGEUSDT": 2.0e8}
        self.called_book_tickers = 0
        self.called_24h_tickers = 0

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {
            s: SymbolSpec(symbol=s, min_notional=5.0, lot_step=0.001, mkt_lot_step=0.001, lot_min_qty=0.001, mkt_lot_min_qty=0.001)
            for s in self.syms
        }

    def fetch_24h_tickers(self) -> pd.DataFrame:
        self.called_24h_tickers += 1
        if self.poison_live_quotes:
            # Reversed volume order simulating wall-clock 10:00 UTC drift
            return pd.DataFrame({"symbol": list(reversed(self.syms)), "quoteVolume": [1e9, 8e8, 5e8, 3e8, 2e8]})
        return pd.DataFrame({"symbol": self.syms, "quoteVolume": [self.qv_24h[s] for s in self.syms]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        self.called_book_tickers += 1
        if self.poison_live_quotes:
            return {s: (p * 1.50, p * 1.52, p * 1.51) for s, p in self.prices_0105.items()}
        return {s: (p * 0.9995, p * 1.0005, p) for s, p in self.prices_0105.items()}

    def fetch_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 800,
        *,
        drop_unclosed: bool = True,
        now_ms: int | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pd.DataFrame:
        if interval == "1m":
            if self.omit_0105_1m:
                return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"])
            ot = self.ref_0100_ms + 5 * MINUTE_MS
            px = self.prices_0105[symbol]
            return pd.DataFrame({
                "open_time": [ot],
                "open": [px],
                "high": [px * 1.001],
                "low": [px * 0.999],
                "close": [px * 1.0005],
                "volume": [100.0],
                "close_time": [ot + MINUTE_MS - 1],
                "quote_volume": [100.0 * px],
            })

        # 1h klines strictly aligned to ref_0100_ms
        n = 760
        last_open = self.ref_0100_ms - HOUR_MS
        open_t = (last_open - (n - 1 - np.arange(n)) * HOUR_MS).astype(np.int64)
        phase = float(self.syms.index(symbol))
        base = self.prices_0105[symbol] * np.exp(0.0004 * (np.arange(n) - (n - 1)) + 0.003 * np.sin((np.arange(n) + phase * 3.0) / 8.0))
        qv_per_h = np.full(n, self.qv_24h[symbol] / 24.0)
        df = pd.DataFrame({
            "open_time": open_t,
            "open": base,
            "high": base * 1.004,
            "low": base * 0.996,
            "close": base,
            "volume": qv_per_h / base,
            "close_time": open_t + HOUR_MS - 1,
            "quote_volume": qv_per_h,
        })
        if start_time_ms is not None:
            df = df[df["open_time"] >= int(start_time_ms)]
        if end_time_ms is not None:
            df = df[df["open_time"] <= int(end_time_ms)]
        if drop_unclosed and now_ms is not None:
            df = df[df["close_time"] < int(now_ms)]
        return df.reset_index(drop=True)

    def fetch_funding_rates(self, symbol: str, limit: int = 1000, *, start_time_ms: int | None = None, end_time_ms: int | None = None) -> pd.DataFrame:
        last_ft = (self.ref_0100_ms // (8 * HOUR_MS)) * (8 * HOUR_MS)
        ft = np.array([last_ft - k * 8 * HOUR_MS for k in range(30, -1, -1)], dtype=np.int64)
        fr = np.full(len(ft), 0.0001 + 0.00002 * self.syms.index(symbol))
        df = pd.DataFrame({"fundingTime": ft, "fundingRate": fr})
        if start_time_ms is not None:
            df = df[df["fundingTime"] >= int(start_time_ms)]
        if end_time_ms is not None:
            df = df[df["fundingTime"] <= int(end_time_ms)]
        return df.reset_index(drop=True)

    def fetch_premium_klines(self, symbol: str, interval: str = "1h", limit: int = 200, *, now_ms: int | None = None, start_time_ms: int | None = None, end_time_ms: int | None = None) -> pd.DataFrame:
        last_open = self.ref_0100_ms - HOUR_MS
        open_t = (last_open - (199 - np.arange(200)) * HOUR_MS).astype(np.int64)
        df = pd.DataFrame({"open_time": open_t, "premium_close": np.full(len(open_t), 0.0002 + 0.0001 * self.syms.index(symbol))})
        if start_time_ms is not None:
            df = df[df["open_time"] >= int(start_time_ms)]
        if end_time_ms is not None:
            df = df[df["open_time"] <= int(end_time_ms)]
        return df.reset_index(drop=True)


def test_late_run_matches_ontime_0105_utc_and_handles_missing_price(tmp_path: Path) -> None:
    """Test 1: Running at 01:05 UTC vs 10:00 UTC yields identical universe, positions, and equity."""
    ref_0100 = _utc_ms(2027, 1, 4, 1, 0, 0)
    t_ontime = _utc_ms(2027, 1, 4, 1, 5, 0)
    t_late = _utc_ms(2027, 1, 4, 10, 0, 0)

    c_on = _LateRunFakeClient(ref_0100, poison_live_quotes=False)
    c_late = _LateRunFakeClient(ref_0100, poison_live_quotes=True)  # proves bookTicker/24hr are NOT used on late run

    for preset in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        strat = get_strategy_preset(preset)
        eng_on = PaperTradingEngine(strat, AccountConfig(10_000.0, "top30_pit"), client=c_on, state_dir=tmp_path / f"on_{preset}")  # type: ignore[arg-type]
        eng_late = PaperTradingEngine(strat, AccountConfig(10_000.0, "top30_pit"), client=c_late, state_dir=tmp_path / f"late_{preset}")  # type: ignore[arg-type]

        ev_on = eng_on.step(dry_run=False, now_ms=t_ontime)
        ev_late = eng_late.step(dry_run=False, now_ms=t_late)

        assert ev_on["late_run"] is False
        assert ev_on["orderbook_spread_bps_median"] is not None
        assert ev_late["late_run"] is True
        assert ev_late["wall_ts_utc"] == "2027-01-04T10:00:00+00:00"
        assert ev_late["orderbook_spread_bps_median"] is None
        assert ev_late["orderbook_spread_bps_mean"] is None
        assert ev_late["universe_symbols"] == ev_on["universe_symbols"]
        assert ev_late["positions"] == ev_on["positions"]
        assert abs(ev_late["equity_after_usdt"] - ev_on["equity_after_usdt"]) < 1e-6

    assert c_late.called_book_tickers == 0
    assert c_late.called_24h_tickers == 0

    # Missing 01:05 UTC 1m open on late run -> do NOT trade, record day as missed
    c_miss = _LateRunFakeClient(ref_0100, omit_0105_1m=True)
    eng_miss = PaperTradingEngine(
        get_strategy_preset("k1_c3_house_static_2x"),
        AccountConfig(10_000.0, "top30_pit"),
        client=c_miss,  # type: ignore[arg-type]
        state_dir=tmp_path / "miss",
    )
    ev_miss = eng_miss.step(dry_run=False, now_ms=t_late)
    assert ev_miss["late_run"] is True
    assert ev_miss["skipped_missing_late_price"] is True
    assert ev_miss["orders"] == []
    assert ev_miss["missed_days"] == ["2027-01-04"]
    st = json.loads(eng_miss.state_path.read_text(encoding="utf-8"))
    assert st["missed_days_history"] == ["2027-01-04"]
    assert st["positions"] == {}


def test_stop_check_ignores_bars_before_position_opened(tmp_path: Path) -> None:
    """Intrabar stop check must never inspect bars strictly before opened_at_ms."""
    ref_day1 = _utc_ms(2027, 1, 4, 1, 0, 0)
    ref_day2 = _utc_ms(2027, 1, 5, 1, 0, 0)
    client = _LateRunFakeClient(ref_day2)
    eng = PaperTradingEngine(
        get_strategy_preset("k1_c3_house_static_2x"),
        AccountConfig(10_000.0, "top30_pit"),
        client=client,  # type: ignore[arg-type]
        state_dir=tmp_path / "stop_guard",
    )
    eng.state_dir.mkdir(parents=True, exist_ok=True)
    # Seed a long BTCUSDT opened at ref_day1 (2027-01-04 01:00 UTC) with stop at 40000.
    # Inject a crash to 30000 BEFORE opening (2027-01-04 00:00 UTC) — must NOT trigger!
    orig_fetch = client.fetch_klines

    def _patched_fetch(sym, interval="1h", limit=800, **kw):
        df = orig_fetch(sym, interval=interval, limit=limit, **kw)
        if sym == "BTCUSDT" and interval == "1h" and not df.empty:
            pre_open = df["open_time"] == (ref_day1 - HOUR_MS)
            df.loc[pre_open, "low"] = 30000.0
            df.loc[pre_open, "high"] = 60000.0
        return df

    client.fetch_klines = _patched_fetch  # type: ignore[method-assign]
    eng.state_path.write_text(
        json.dumps({
            "profile": eng.profile,
            "equity_usdt": 10_000.0,
            "positions": {"BTCUSDT": 0.05},
            "last_marks": {"BTCUSDT": 50000.0},
            "last_tier_bps": {"BTCUSDT": [0.25, 1.0]},
            "last_sig720": {"BTCUSDT": 0.01},
            "breaker": {"limit_frac": 0.25, "manual_reset_required": False},
            "last_step_ms": ref_day1 - HOUR_MS,  # simulate slightly earlier checkpoint to test guard directly
            "last_bar_close_ms": ref_day1 - 1,
            "stops": {"BTCUSDT": {"side": 1.0, "entry_px": 50000.0, "stop_px": 40000.0, "atr24": 1000.0, "opened_at_ms": ref_day1}},
            "cooldowns": {},
            "peak_equity_usdt": 10_000.0,
            "missed_days_history": [],
        }),
        encoding="utf-8",
    )
    ev = eng.step(dry_run=True, now_ms=_utc_ms(2027, 1, 5, 1, 5, 0))
    stop_exits = [o for o in ev["orders"] if o["action"] == "STOP_EXIT"]
    assert stop_exits == [], f"Stop fired on bar before opened_at_ms: {stop_exits}"


def test_sequential_selection_equity_parity_within_2pct(tmp_path: Path) -> None:
    """Test 2: Stateful day-by-day Selection replay through PaperTradingEngine vs BacktestEngine (<= 2% every day)."""
    panel = load_unsealed_panel()
    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    sel_days = (np.flatnonzero(panel.is_day_00[s_idx : e_idx + 1]) + s_idx).tolist()

    for preset in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        cfg = BacktestConfig(
            strategy=get_strategy_preset(preset),
            account=AccountConfig(10_000.0, "top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        bt_res = BacktestEngine(panel=panel).run(cfg)

        client = PanelExactFakeClient(panel)
        eng = PaperTradingEngine(
            strategy=get_strategy_preset(preset),
            account=AccountConfig(10_000.0, "top30_pit"),
            cost=CostConfig(cost_mult=1.0),
            client=client,  # type: ignore[arg-type]
            state_dir=tmp_path / f"seq_{preset}",
        )
        max_rel_diff_pct = 0.0
        worst_day = None
        for t in sel_days:
            client.t = int(t)
            ref_ms = int(panel.ts_ms[int(t)]) + HOUR_MS
            ev = eng.step(dry_run=False, now_ms=ref_ms, allow_historical=True)
            bt_eq = float(bt_res.equity_curve[int(t) - s_idx + 1])
            p_eq = float(ev["equity_after_usdt"])
            rel_pct = abs(p_eq - bt_eq) / max(bt_eq, 1e-9) * 100.0
            if rel_pct > max_rel_diff_pct:
                max_rel_diff_pct = rel_pct
                worst_day = (int(t), round(bt_eq, 2), round(p_eq, 2), round(rel_pct, 4))
        assert max_rel_diff_pct <= 2.0, f"{preset} exceeded 2% daily equity diff: worst={worst_day}"
        print(f"[Test 2] {preset}: max daily equity diff across {len(sel_days)} Selection days = {max_rel_diff_pct:.4f}% (worst={worst_day})")
