"""Read-only shadow/paper-trading engine (NEVER places live orders)."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.config import (
    DEFAULT_PAPER_DIR,
    LIVE_ORDERS_DISABLED,
    AccountConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
)
from trade.data.binance_public import BinancePublicClient
from trade.portfolio.covariance import HOURS_PER_YEAR, SIGMA_ANN_FLOOR_DEFAULT, estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import compute_exit_cost_components, tier_spread_and_slip_bps
from trade.risk.margin import check_cross_margin_liquidation, symbol_mmr
from trade.signals.e6_tsmom import compute_e6_scalar

HOUR_MS: int = 3_600_000
MAX_STALE_BAR_MS: int = 2 * HOUR_MS  # latest closed 1h bar must be within 2h of ref_ms


def _select_live_universe(
    tickers_df: pd.DataFrame,
    specs: dict[str, SymbolSpec],
    account: AccountConfig,
) -> list[str]:
    """Select causal live universe purely by trailing 24h quoteVolume."""
    elig = [str(s) for s in tickers_df["symbol"].tolist() if str(s) in specs]
    if account.universe == "alt5_pit_nosurv":
        return [s for s in elig if s not in ("BTCUSDT", "ETHUSDT")][:5]
    return elig[:30]


def _compute_coin_stats(df_klines: pd.DataFrame, *, ref_ms: int) -> dict[str, Any] | None:
    """Compute strictly causal, gap-checked, staleness-checked closed-bar E6 stats."""
    if df_klines is None or len(df_klines) < 721:
        return None
    df = df_klines.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")
    if len(df) < 721:
        return None
    tail = df.iloc[-721:].reset_index(drop=True)
    open_t = tail["open_time"].to_numpy(dtype=np.int64)
    close_t = tail["close_time"].to_numpy(dtype=np.int64)

    # Check strict hourly continuity (zero gaps/duplicates) and freshness
    if not np.all(np.diff(open_t) == HOUR_MS):
        return None
    last_close_ms = int(close_t[-1])
    if (ref_ms - last_close_ms) > MAX_STALE_BAR_MS:
        return None

    close = tail["close"].to_numpy(dtype=np.float64)
    vol = tail["volume"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(close) & (close > 0.0)):
        return None
    # Reject symbols with excessive zero-volume frozen bars
    if float(np.mean(np.isfinite(vol) & (vol > 0.0))) < 0.80:
        return None

    log_c = np.log(close)
    r_1h = np.diff(log_c)
    sig720 = float(np.std(r_1h, ddof=1))
    if not (math.isfinite(sig720) and sig720 > 0.0):
        return None
    sig_ann = max(sig720 * math.sqrt(HOURS_PER_YEAR), SIGMA_ANN_FLOOR_DEFAULT)
    r_72 = float(log_c[-1] - log_c[-73])
    r_168 = float(log_c[-1] - log_c[-169])
    r_336 = float(log_c[-1] - log_c[-337])
    r_720 = float(log_c[-1] - log_c[-721])
    s_e6 = compute_e6_scalar(r_72, r_168, r_336, r_720, sig720)
    if not math.isfinite(s_e6):
        return None
    return {
        "close": float(close[-1]),
        "sigma_720": sig720,
        "sigma_ann": sig_ann,
        "r_72": r_72,
        "r_168": r_168,
        "r_336": r_336,
        "r_720": r_720,
        "r_series": pd.Series(r_1h, index=open_t[1:]),
        "s_e6": s_e6,
        "last_close_ms": last_close_ms,
    }


def _resolve_mark_price(
    sym: str,
    books: dict[str, tuple[float, float, float]],
    stats: dict[str, dict[str, Any]],
    last_marks: dict[str, float],
) -> float | None:
    """Resolve finite positive mark price: book mid -> last closed bar -> last_marks."""
    if sym in books:
        mid = float(books[sym][2])
        if math.isfinite(mid) and mid > 0.0:
            return mid
    if sym in stats:
        c = float(stats[sym]["close"])
        if math.isfinite(c) and c > 0.0:
            return c
    if sym in last_marks:
        lm = float(last_marks[sym])
        if math.isfinite(lm) and lm > 0.0:
            return lm
    return None


class PaperTradingEngine:
    """Shadow/paper-trading engine consuming only public read-only Binance endpoints."""

    def __init__(
        self,
        strategy: StrategyConfig,
        account: AccountConfig,
        risk: RiskConfig = RiskConfig(),
        cost: CostConfig = CostConfig(),
        client: BinancePublicClient | None = None,
        state_dir: Path = DEFAULT_PAPER_DIR,
    ) -> None:
        if LIVE_ORDERS_DISABLED is not True:
            raise RuntimeError("Safety violation: LIVE_ORDERS_DISABLED must remain True.")
        if strategy.signal_family in (
            "t4_xf_res", "m5_lin8", "m6a_dmtf", "m6b_dmtf", "m6c_dmtf",
            "m8_lin8_cal", "m9a_xasset", "m9b_xasset",
            "m10a_1m_sft", "m10b_1m_ppo", "m10c_1m_grpo",
            "c1_carry72", "c2_carry168", "c3_ortho_n4_carry", "c4_ortho_m10b_carry",
            "h1_house_rule", "h2_house_lgbm", "h3_house_sft", "h4_house_ppo",
            "k1_c3_house_static", "k2_c3_intervals_ppo", "k3_c3_full_ppo", "k4_c3_full_ppo_nocppi",
        ):
            raise NotImplementedError(
                "Live paper-step supports p1_e6, n4_btcspill, s1_e6_btc (and 2x/5x counterparts); "
                f"use backtest or verify-parity for {strategy.name}."
            )
        self.strategy = strategy
        self.account = account
        self.risk = risk
        self.cost = cost
        self.client = client if client is not None else BinancePublicClient()
        self.state_dir = Path(state_dir)
        self.profile = f"{strategy.name}_{account.universe}_{int(round(account.account_size_usdt))}"
        self.state_path = self.state_dir / f"{self.profile}_state.json"
        self.ledger_path = self.state_dir / f"{self.profile}_ledger.jsonl"

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "profile": self.profile,
            "equity_usdt": float(self.account.account_size_usdt),
            "positions": {},
            "last_marks": {},
            "breaker": DailyLossBreaker(
                limit_frac=self.risk.daily_loss_breaker_frac,
                manual_reset_required=self.risk.manual_reset_required,
            ).to_dict(),
            "last_step_ms": None,
            "last_bar_close_ms": None,
        }

    def step(self, *, dry_run: bool = False, now_ms: int | None = None) -> dict[str, Any]:
        """Run one strictly read-only paper rebalance evaluation on closed, aligned 1h bars."""
        ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        state = self._load_state()
        last_step_ms = state.get("last_step_ms")
        last_bar_close_ms = state.get("last_bar_close_ms")
        equity = float(state["equity_usdt"])
        positions: dict[str, float] = {k: float(v) for k, v in state.get("positions", {}).items() if abs(float(v)) > 1e-12}
        last_marks: dict[str, float] = {k: float(v) for k, v in state.get("last_marks", {}).items()}
        breaker = DailyLossBreaker.from_dict(state.get("breaker", {}))

        # Idempotency guard (RT-SRC-09): prevent duplicate mutations/rebalances on an already-processed timestamp
        if last_step_ms is not None and ref_ms <= int(last_step_ms):
            return {
                "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
                "idempotent_skip": True,
                "reason": "ref_ms <= last_step_ms",
                "live_orders_disabled": LIVE_ORDERS_DISABLED,
                "profile": self.profile,
                "strategy": self.strategy.name,
                "universe": self.account.universe,
                "universe_symbols": [],
                "equity_before_usdt": round(equity, 4),
                "equity_after_usdt": round(equity, 4),
                "funding_income_usdt": 0.0,
                "gross_after_ratio": 0.0,
                "est_cost_usdt": 0.0,
                "liquidated": False,
                "breaker_halted": bool(breaker.halted_today),
                "margin_eq_over_mm": None,
                "fetch_errors": {},
                "orders": [],
            }

        specs = self.client.fetch_exchange_info()
        tickers = self.client.fetch_24h_tickers()
        books = self.client.fetch_book_tickers()
        universe = _select_live_universe(tickers, specs, self.account)

        fetch_syms = list(universe)
        if self.strategy.signal_family in ("n4_btcspill", "s1_e6_btc") and "BTCUSDT" not in fetch_syms:
            fetch_syms.append("BTCUSDT")
        for held_sym in positions:
            if held_sym not in fetch_syms:
                fetch_syms.append(held_sym)

        stats: dict[str, dict[str, Any]] = {}
        fetch_errors: dict[str, str] = {}
        for sym in fetch_syms:
            try:
                df_k = self.client.fetch_klines(sym, interval="1h", limit=800, drop_unclosed=True, now_ms=ref_ms)
                st = _compute_coin_stats(df_k, ref_ms=ref_ms)
                if st is not None:
                    stats[sym] = st
            except Exception as exc:
                # Delisted/halted symbols must not crash risk management / forced exit (RT-SRC-02)
                fetch_errors[sym] = type(exc).__name__

        # Mark open positions using fail-closed mark resolution (RT-SRC-04)
        cur_marks: dict[str, float] = {}
        missing_mark_syms: list[str] = []
        unreal = 0.0
        for sym, qty in positions.items():
            px = _resolve_mark_price(sym, books, stats, last_marks)
            if px is None:
                missing_mark_syms.append(sym)
                continue
            ref = last_marks.get(sym, px)
            cur_marks[sym] = px
            if math.isfinite(ref) and ref > 0.0:
                unreal += qty * (px - ref)
        equity += unreal

        # Accrue settled funding rates since last_step_ms for held positions (RT-SRC-09)
        funding_income = 0.0
        if positions and last_step_ms is not None and hasattr(self.client, "fetch_funding_rates"):
            since_ms = int(last_step_ms)
            for sym, qty in positions.items():
                if sym in missing_mark_syms:
                    continue
                try:
                    fdf = self.client.fetch_funding_rates(sym, limit=200)
                except Exception as exc:
                    fetch_errors[f"funding:{sym}"] = type(exc).__name__
                    continue
                if fdf is None or len(fdf) == 0:
                    continue
                ev_df = fdf[(fdf["fundingTime"] > since_ms) & (fdf["fundingTime"] <= ref_ms)]
                if ev_df.empty:
                    continue
                ref_px = cur_marks[sym]
                for fr_val in ev_df["fundingRate"].to_numpy(dtype=np.float64):
                    if math.isfinite(fr_val):
                        funding_income -= qty * ref_px * float(fr_val)
        equity += funding_income

        latest_bar_close_ms = max((int(st["last_close_ms"]) for st in stats.values()), default=None)
        if (
            not dry_run
            and last_bar_close_ms is not None
            and latest_bar_close_ms is not None
            and latest_bar_close_ms <= int(last_bar_close_ms)
        ):
            return {
                "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                "mode": "PAPER_LIVE",
                "idempotent_skip": True,
                "reason": "latest_bar_close_ms <= last_bar_close_ms",
                "live_orders_disabled": LIVE_ORDERS_DISABLED,
                "profile": self.profile,
                "strategy": self.strategy.name,
                "universe": self.account.universe,
                "universe_symbols": sorted(stats.keys()),
                "equity_before_usdt": round(float(state["equity_usdt"]), 4),
                "equity_after_usdt": round(float(state["equity_usdt"]), 4),
                "funding_income_usdt": 0.0,
                "gross_after_ratio": 0.0,
                "est_cost_usdt": 0.0,
                "liquidated": False,
                "breaker_halted": bool(breaker.halted_today),
                "margin_eq_over_mm": None,
                "fetch_errors": fetch_errors,
                "orders": [],
            }

        if missing_mark_syms:
            raise RuntimeError(
                f"Cannot safely evaluate margin/risk: missing valid mark price for held symbols {missing_mark_syms}"
            )

        # Cross-margin Tier 1 MMR check & external daily-loss breaker
        held_syms = list(positions.keys())
        if held_syms:
            q_arr = np.array([positions[s] for s in held_syms], dtype=np.float64)
            m_arr = np.array([cur_marks[s] for s in held_syms], dtype=np.float64)
            mmr_arr = np.array([symbol_mmr(s, self.risk.mmr_btc_eth, self.risk.mmr_alt) for s in held_syms], dtype=np.float64)
            is_liq, eq_m, mm_m, _ = check_cross_margin_liquidation(q_arr, m_arr, m_arr, equity, mmr_arr)
        else:
            is_liq, eq_m, mm_m = False, equity, 0.0
        halted = breaker.update(ref_ms, equity)

        # Compute aligned causal signals on active universe (RT-SRC-03)
        elig_syms = [s for s in universe if s in stats and s in books and s in specs]
        btc_st = stats.get("BTCUSDT")
        valid_syms: list[str] = []
        s_vec: list[float] = []
        sig_ann_vec: list[float] = []
        r_series_map: dict[str, pd.Series] = {}

        for sym in elig_syms:
            st = stats[sym]
            s_val = st["s_e6"]
            if self.strategy.signal_family == "s1_e6_btc" and sym != "BTCUSDT" and btc_st is not None:
                s_val = 0.65 * s_val + 0.35 * btc_st["s_e6"]
            elif self.strategy.signal_family == "n4_btcspill" and sym != "BTCUSDT":
                if btc_st is None:
                    continue
                aligned = pd.concat([btc_st["r_series"], st["r_series"]], axis=1, join="inner").dropna()
                if len(aligned) < 168:
                    continue
                x = aligned.iloc[:, 0].to_numpy(dtype=np.float64)
                y = aligned.iloc[:, 1].to_numpy(dtype=np.float64)
                xm = x - float(np.mean(x))
                ym = y - float(np.mean(y))
                denom = max(float(np.var(x, ddof=1)), 1e-8)
                cov_xy = float(np.sum(xm * ym) / max(len(x) - 1, 1))
                beta = float(np.clip(cov_xy / denom, 0.0, 2.5))
                rho_p = float(np.clip(beta * btc_st["sigma_720"] / max(st["sigma_720"], 1e-8), 0.0, 1.0))
                g72 = math.tanh((beta * btc_st["r_72"] - st["r_72"]) / (st["sigma_720"] * math.sqrt(72.0)))
                s_raw = 0.55 * s_val + 0.30 * rho_p * btc_st["s_e6"] + 0.15 * g72
                k_corr = (
                    1.0 - 0.50 * (rho_p - 0.75) / 0.25
                    if (s_raw > 0.0 and btc_st["s_e6"] < 0.0 and rho_p > 0.75)
                    else 1.0
                )
                s_val = float(np.clip(k_corr * s_raw, -1.0, 1.0))

            valid_syms.append(sym)
            s_vec.append(float(s_val))
            sig_ann_vec.append(float(st["sigma_ann"]))
            r_series_map[sym] = st["r_series"]

        orders_out: list[dict[str, Any]] = []
        new_positions = dict(positions)
        tot_cost = 0.0

        def _close_symbol(sym: str, action: str, stressed: bool) -> None:
            nonlocal tot_cost
            px = cur_marks[sym]
            q_old = positions[sym]
            notional = abs(q_old) * px
            hs, bs = tier_spread_and_slip_bps(sym)
            c_tot, _, _, _ = compute_exit_cost_components(
                hs, bs, stats.get(sym, {}).get("sigma_720", 0.0),
                self.cost.cost_mult, stressed_stop=stressed,
                taker_fee=self.cost.taker_fee, k_vol_slip=self.cost.k_vol_slip,
            )
            tot_cost += notional * c_tot
            if action == "LIQUIDATE":
                tot_cost += notional * float(self.risk.liq_clearance_fee)
            orders_out.append({"symbol": sym, "action": action, "old_qty": q_old, "new_qty": 0.0, "price": px})
            new_positions[sym] = 0.0

        if is_liq or halted:
            act = "LIQUIDATE" if is_liq else "CLOSE_RISK"
            for sym in held_syms:
                _close_symbol(sym, act, stressed=True)
        else:
            # Forced exit for any held coin that left the active valid universe (RT-SRC-02)
            valid_set = set(valid_syms)
            for sym in held_syms:
                if sym not in valid_set:
                    _close_symbol(sym, "FORCED_EXIT", stressed=False)

            if valid_syms:
                r_df = pd.DataFrame(r_series_map).sort_index()
                r_mat = r_df.to_numpy(dtype=np.float64)
                cov_ann = estimate_shrunk_covariance_ann(
                    r_mat, lambda_cov=self.strategy.lambda_cov, sigma_ann_floor=self.strategy.sigma_ann_floor
                )
                w_tgt = vol_norm_weights(
                    np.array(s_vec, dtype=np.float64),
                    np.array(sig_ann_vec, dtype=np.float64),
                    cov_ann,
                    self.strategy.sigma_target,
                    self.strategy.g_max,
                )
                c_rt = np.array(
                    [
                        2.0
                        * compute_exit_cost_components(
                            *tier_spread_and_slip_bps(sym),
                            stats[sym]["sigma_720"],
                            cost_mult=1.0,
                            taker_fee=self.cost.taker_fee,
                            k_vol_slip=self.cost.k_vol_slip,
                        )[0]
                        for sym in valid_syms
                    ],
                    dtype=np.float64,
                )
                delta = compute_no_trade_buffer(w_tgt, c_rt, self.strategy.sigma_target, kappa_b=self.strategy.kappa_b)

                # Separate coins to trade vs coins kept untouched inside no-trade buffer (RT-SRC-01)
                do_trade: list[int] = []
                kept_gross = 0.0
                for i, sym in enumerate(valid_syms):
                    px = float(books[sym][2])
                    q_old = positions.get(sym, 0.0)
                    w_prev = (q_old * px) / max(equity, 1e-12)
                    need_trade = (
                        abs(w_tgt[i] - w_prev) > delta[i]
                        or w_tgt[i] == 0.0
                        or (w_tgt[i] * w_prev < 0.0 and abs(w_tgt[i]) > delta[i])
                    )
                    if need_trade:
                        do_trade.append(i)
                    else:
                        kept_gross += abs(q_old) * px

                avail_eq = max(self.strategy.g_max * equity - kept_gross, 0.0)
                if do_trade:
                    cand_syms = [valid_syms[i] for i in do_trade]
                    cand_prices = [float(books[s][2]) for s in cand_syms]
                    cand_nots = np.array([w_tgt[i] * equity for i in do_trade], dtype=np.float64)
                    if avail_eq <= 0.0:
                        q_list = [0.0] * len(do_trade)
                        rej_list = [True] * len(do_trade)
                    else:
                        q_res = round_portfolio_gmax(
                            cand_nots, avail_eq, 1.0, cand_prices, [specs[s] for s in cand_syms]
                        )
                        q_list = [float(q) for q in q_res["qtys"]]
                        rej_list = [bool(o["rejected"]) for o in q_res["orders"]]

                    for k, i in enumerate(do_trade):
                        sym = valid_syms[i]
                        px = cand_prices[k]
                        q_old = positions.get(sym, 0.0)
                        q_new = q_list[k]
                        if abs(q_new - q_old) > 1e-12:
                            trd_not = abs(q_new - q_old) * px
                            hs, bs = tier_spread_and_slip_bps(sym)
                            c_tot, _, _, _ = compute_exit_cost_components(
                                hs, bs, stats[sym]["sigma_720"], self.cost.cost_mult,
                                taker_fee=self.cost.taker_fee, k_vol_slip=self.cost.k_vol_slip,
                            )
                            tot_cost += trd_not * c_tot
                            orders_out.append({
                                "symbol": sym,
                                "action": "PAPER_FILL",
                                "old_qty": q_old,
                                "new_qty": q_new,
                                "target_weight": round(float(w_tgt[i]), 5),
                                "signal": round(float(s_vec[i]), 4),
                                "price": px,
                                "rejected_min_notional": rej_list[k],
                            })
                            new_positions[sym] = q_new
                            cur_marks[sym] = px

        equity_after = max(equity - tot_cost, 0.0)
        new_positions = {s: q for s, q in new_positions.items() if abs(q) > 1e-12}
        gross_after = sum(abs(q) * cur_marks.get(s, last_marks.get(s, 0.0)) for s, q in new_positions.items())
        event = {
            "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
            "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
            "idempotent_skip": False,
            "live_orders_disabled": LIVE_ORDERS_DISABLED,
            "profile": self.profile,
            "strategy": self.strategy.name,
            "universe": self.account.universe,
            "universe_symbols": valid_syms,
            "equity_before_usdt": round(float(state["equity_usdt"]), 4),
            "equity_after_usdt": round(equity_after, 4),
            "funding_income_usdt": round(funding_income, 6),
            "gross_after_ratio": round(gross_after / equity_after, 4) if equity_after > 0.0 else 0.0,
            "est_cost_usdt": round(tot_cost, 6),
            "liquidated": bool(is_liq),
            "breaker_halted": bool(halted),
            "margin_eq_over_mm": (round(eq_m / mm_m, 2) if mm_m > 0.0 else None),
            "fetch_errors": fetch_errors,
            "orders": orders_out,
        }

        if not dry_run:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            new_state = {
                "profile": self.profile,
                "equity_usdt": equity_after,
                "positions": new_positions,
                "last_marks": cur_marks,
                "breaker": breaker.to_dict(),
                "last_step_ms": ref_ms,
                "last_bar_close_ms": latest_bar_close_ms,
            }
            self.state_path.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")

        return event
