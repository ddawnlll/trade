"""Phase 16 Funding Harvesting (Cash-and-Carry: Long Spot + Short Perp) engine.

Strictly follows research/phase16/cash_carry_preregistration.md:
- Long spot (+q), short perp (-q) when realized 168h mean funding_per_h > 0 and
  expected funding (mean * hold_days * 24) > m * base_round_trip_cost.
- Zero spot shorting; flat when funding <= 0.
- Daily 00:00 UTC decision at bar t, executed on NEXT hourly bar t + 1 (01:00 UTC open/close).
- Capital: 1.0 * N spot + 0.5 * N perp margin = 1.5 * N total capital per coin (max 2x perp lev).
- Equal weight across active coins, capped at 20% of total equity per coin.
- Costs: Spot 10bp taker + 2bp half-spread = 12bp/side * cost_mult;
         Perp 5bp taker + panel tier_half_spread_bps + (tier_base_slip_bps + k_vol*sigma_720) * cost_mult.
- Hourly mark-to-market, intrabar perp liquidation at high, basis widening, funding sign flip, delist exit.
- Exact PnL conservation (< 1e-6 USDT error).
"""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.data.panel import MarketPanel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import VIP0_TAKER_FEE, K_VOL_SLIP_DEFAULT, compute_exit_cost_components
from trade.risk.margin import symbol_mmr
from trade.signals.factors import _rolling_epoch_mean_std

SPOT_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
SPOT_ONE_WAY_BASE_FRAC: float = (10.0 + 2.0) * 1e-4  # 10 bp taker + 2 bp half-spread = 12 bp/side


@dataclass(frozen=True)
class CashCarryConfig:
    hold_days: int = 14
    entry_cost_mult_m: float = 1.0
    cost_mult: float = 1.0
    equity_start_usdt: float = 10_000.0
    max_coin_capital_frac: float = 0.20
    perp_max_leverage: float = 2.0
    funding_window_h: int = 168
    funding_min_valid: int = 56
    daily_loss_breaker_frac: float = 0.25
    mmr_btc_eth: float = 0.005
    mmr_alt: float = 0.010
    liq_clearance_fee: float = 0.005


def read_unsealed_spot_zip(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read spot 1h zip, immediately dropping any sealed rows (>= 2023-12-18 00:00 UTC)."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    first = raw.split(b"\n", 1)[0].decode("utf-8", "ignore")
    if "open_time" in first:
        df = pd.read_csv(io.BytesIO(raw), usecols=["open_time", "open", "close"])
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None, names=SPOT_COLS, usecols=["open_time", "open", "close"])
    ot = pd.to_numeric(df["open_time"], errors="coerce").to_numpy(dtype=np.int64)
    op = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=np.float64)
    cl = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    # Normalize microsecond timestamps if any (Binance 2025+ files, though unsealed is 2020-2023)
    ot = np.where(ot >= 10**14, ot // 1_000, ot)
    keep = (ot < SEALED_CUTOFF_MS) & np.isfinite(op) & (op > 0.0) & np.isfinite(cl) & (cl > 0.0)
    ot_k = ot[keep]
    if len(ot_k) > 0:
        assert_unsealed(ot_k, f"read_unsealed_spot_zip:{path.name}")
    return ot_k, op[keep], cl[keep]


def build_unsealed_spot_parquet(
    panel: MarketPanel,
    spot_cache_dir: Path,
    monthly_universe_path: Path,
    out_parquet: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Build strictly unsealed spot open/close parquet aligned to panel.ts_ms and write SHA-256 manifest."""
    uni = pd.read_parquet(monthly_universe_path)
    member_pairs = sorted(set(zip(
        uni.loc[uni["in_top30_pit"], "symbol"].tolist(),
        uni.loc[uni["in_top30_pit"], "month"].tolist(),
    )))

    ts_set = set(int(x) for x in panel.ts_ms.tolist())
    manifest_lines: list[str] = []
    missing_pairs: list[dict[str, str]] = []
    rows_out: list[pd.DataFrame] = []
    seen_files: set[Path] = set()

    for sym, ym in member_pairs:
        p = spot_cache_dir / sym / f"{sym}-1h-{ym}.zip"
        if not p.exists():
            missing_pairs.append({"symbol": sym, "month": ym})
            continue
        if p not in seen_files:
            seen_files.add(p)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest_lines.append(f"{h}  data/cache/spot1h/{sym}/{p.name}")
        ot, op, cl = read_unsealed_spot_zip(p)
        if len(ot) == 0:
            continue
        in_grid = np.array([int(x) in ts_set for x in ot], dtype=bool)
        if not np.any(in_grid):
            continue
        rows_out.append(pd.DataFrame({
            "open_time_ms": ot[in_grid],
            "symbol": sym,
            "spot_open": op[in_grid],
            "spot_close": cl[in_grid],
        }))

    if rows_out:
        full = pd.concat(rows_out, ignore_index=True)
        full = full.sort_values(["open_time_ms", "symbol"]).drop_duplicates(subset=["open_time_ms", "symbol"], keep="last")
        assert_unsealed(full["open_time_ms"], "build_unsealed_spot_parquet")
    else:
        full = pd.DataFrame(columns=["open_time_ms", "symbol", "spot_open", "spot_close"])

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_parquet, index=False)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(sorted(manifest_lines)) + ("\n" if manifest_lines else ""), encoding="utf-8")

    missing_syms = sorted(set(x["symbol"] for x in missing_pairs))
    return {
        "n_member_pairs": len(member_pairs),
        "n_covered_pairs": len(member_pairs) - len(missing_pairs),
        "n_missing_pairs": len(missing_pairs),
        "missing_symbols": missing_syms,
        "missing_pairs_sample": missing_pairs[:30],
        "n_spot_rows": int(len(full)),
        "max_open_time_ms": int(full["open_time_ms"].max()) if len(full) else None,
        "parquet_sha256": hashlib.sha256(out_parquet.read_bytes()).hexdigest(),
    }


def load_spot_panel(parquet_path: Path, panel: MarketPanel) -> dict[str, np.ndarray]:
    """Load unsealed spot parquet into dense (T, N) spot_open and spot_close matrices aligned to panel."""
    df = pd.read_parquet(parquet_path)
    if len(df) > 0:
        assert_unsealed(df["open_time_ms"], "load_spot_panel")
    T, N = panel.close.shape
    spot_open = np.full((T, N), np.nan, dtype=np.float64)
    spot_close = np.full((T, N), np.nan, dtype=np.float64)
    ts_min = int(panel.ts_ms[0])
    for sym, grp in df.groupby("symbol", sort=False):
        g = panel.sym_to_idx.get(str(sym))
        if g is None:
            continue
        ot = grp["open_time_ms"].to_numpy(dtype=np.int64)
        idx = (ot - ts_min) // 3_600_000
        ok = (idx >= 0) & (idx < T) & ((ot - ts_min) % 3_600_000 == 0)
        spot_open[idx[ok], g] = grp["spot_open"].to_numpy(dtype=np.float64)[ok]
        spot_close[idx[ok], g] = grp["spot_close"].to_numpy(dtype=np.float64)[ok]
    return {"spot_open": spot_open, "spot_close": spot_close}


def run_cash_carry_backtest(
    panel: MarketPanel,
    spot: dict[str, np.ndarray],
    cfg: CashCarryConfig,
    *,
    slice_name: str = "pretrain",
) -> dict[str, Any]:
    """Run strictly causal hourly spot-long + perp-short funding harvesting backtest."""
    assert_unsealed(panel.ts_ms, "run_cash_carry_backtest")
    if slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    elif slice_name == "selection":
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    else:
        raise ValueError(f"Unsupported slice_name: {slice_name!r}")

    spot_open = spot["spot_open"]
    spot_close = spot["spot_close"]
    T, N = panel.close.shape

    # Causal 168h rolling mean of funding_per_h on active same-epoch bars
    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    active_nf = panel.present & (~panel.is_frozen) & (epoch >= 0) & np.isfinite(panel.close) & (panel.close > 0.0)
    fph = np.asarray(panel.funding_per_h, dtype=np.float64)
    f_roll, _ = _rolling_epoch_mean_std(fph, active_nf & np.isfinite(fph), epoch, cfg.funding_window_h, cfg.funding_min_valid)

    mmr_arr = np.array([symbol_mmr(s, cfg.mmr_btc_eth, cfg.mmr_alt) for s in panel.symbols], dtype=np.float64)
    breaker = DailyLossBreaker(limit_frac=cfg.daily_loss_breaker_frac, manual_reset_required=False)

    t_steps = e_idx - s_idx + 1
    equity_start = float(cfg.equity_start_usdt)
    equity = equity_start
    qty = np.zeros(N, dtype=np.float64)  # >= 0: long qty on spot, short -qty on perp
    last_spot_px = np.zeros(N, dtype=np.float64)
    last_perp_px = np.zeros(N, dtype=np.float64)
    last_hs_bps = np.full(N, 2.0, dtype=np.float64)
    last_bs_bps = np.full(N, 2.0, dtype=np.float64)
    last_sig720 = np.zeros(N, dtype=np.float64)

    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start
    hourly_net_r = np.zeros(t_steps, dtype=np.float64)

    tot_spot_pnl = 0.0
    tot_perp_pnl = 0.0
    tot_funding = 0.0
    tot_spot_cost = 0.0
    tot_perp_cost = 0.0
    tot_liq_cost = 0.0
    tot_traded_notional = 0.0
    n_trades = 0
    liquidations = 0
    breaker_trips = 0
    ruin = False
    bankruptcy_shortfall = 0.0
    sum_gross_cap_frac = 0.0
    max_gross_cap_frac = 0.0
    active_coin_hours = 0

    # Pending daily decision scheduled at bar t (00:00 UTC) to execute at bar t + 1 (01:00 UTC open)
    pending_target_active: set[int] | None = None
    pending_exec_t: int = -1

    def _perp_1w_cost(t_bar: int, g: int, stressed: bool = False) -> float:
        hs = float(panel.tier_half_spread_bps[t_bar, g]) if math.isfinite(panel.tier_half_spread_bps[t_bar, g]) else float(last_hs_bps[g])
        bs = float(panel.tier_base_slip_bps[t_bar, g]) if math.isfinite(panel.tier_base_slip_bps[t_bar, g]) else float(last_bs_bps[g])
        s7 = float(panel.sigma_720[t_bar, g]) if math.isfinite(panel.sigma_720[t_bar, g]) else float(last_sig720[g])
        c_tot, _, _, _ = compute_exit_cost_components(
            hs, bs, s7, cost_mult=cfg.cost_mult, stressed_stop=stressed,
            taker_fee=VIP0_TAKER_FEE, k_vol_slip=K_VOL_SLIP_DEFAULT,
        )
        return float(c_tot)

    def _perp_1w_base_cost(t_bar: int, g: int) -> float:
        hs = float(panel.tier_half_spread_bps[t_bar, g]) if math.isfinite(panel.tier_half_spread_bps[t_bar, g]) else 2.0
        bs = float(panel.tier_base_slip_bps[t_bar, g]) if math.isfinite(panel.tier_base_slip_bps[t_bar, g]) else 2.0
        s7 = float(panel.sigma_720[t_bar, g]) if math.isfinite(panel.sigma_720[t_bar, g]) else 0.0
        c_tot, _, _, _ = compute_exit_cost_components(
            hs, bs, s7, cost_mult=1.0, stressed_stop=False,
            taker_fee=VIP0_TAKER_FEE, k_vol_slip=K_VOL_SLIP_DEFAULT,
        )
        return float(c_tot)

    def _close_position(t_bar: int, g: int, sp_px: float, pp_px: float, stressed: bool = False) -> tuple[float, float]:
        nonlocal tot_spot_cost, tot_perp_cost, tot_traded_notional, n_trades
        q = float(qty[g])
        if q <= 1e-12:
            return 0.0, 0.0
        not_s = q * sp_px
        not_p = q * pp_px
        c_s = not_s * SPOT_ONE_WAY_BASE_FRAC * cfg.cost_mult
        c_p = not_p * _perp_1w_cost(t_bar, g, stressed=stressed)
        tot_spot_cost += c_s
        tot_perp_cost += c_p
        tot_traded_notional += not_s + not_p
        n_trades += 1
        qty[g] = 0.0
        return c_s, c_p

    for step_i in range(t_steps):
        t = s_idx + step_i
        eq_before = equity
        if ruin or eq_before <= 0.0:
            eq_curve[step_i + 1] = eq_before
            continue

        bar_spot_pnl = 0.0
        bar_perp_pnl = 0.0
        bar_funding = 0.0
        bar_cost = 0.0

        # 1. Intrabar worst-case perp cross-margin liquidation check (short perp worst at high[t])
        held = np.flatnonzero(qty > 1e-12)
        if step_i > 0 and len(held) > 0:
            # Perp collateral allocated is equity minus spot value (spot_val = sum(q * spot_px))
            spot_val_est = float(np.sum(qty[held] * last_spot_px[held]))
            perp_margin_before = max(eq_before - spot_val_est, 0.0)
            hi_p = np.where(np.isfinite(panel.high[t, held]) & (panel.high[t, held] > 0.0), panel.high[t, held], last_perp_px[held])
            perp_upnl_adv = float(np.sum(-qty[held] * (hi_p - last_perp_px[held])))
            perp_eq_adv = perp_margin_before + perp_upnl_adv
            perp_mm_adv = float(np.sum(qty[held] * hi_p * mmr_arr[held]))
            if perp_mm_adv > 0.0 and perp_eq_adv <= perp_mm_adv:
                # Perp leg liquidated at adverse high; spot leg closed simultaneously
                liquidations += 1
                sp_now = np.where(np.isfinite(spot_close[t, held]) & (spot_close[t, held] > 0.0), spot_close[t, held], last_spot_px[held])
                bar_spot_pnl += float(np.sum(qty[held] * (sp_now - last_spot_px[held])))
                bar_perp_pnl += perp_upnl_adv
                liq_fee = float(np.sum(qty[held] * hi_p)) * cfg.liq_clearance_fee
                tot_liq_cost += liq_fee
                bar_cost += liq_fee
                for k_i, g_np in enumerate(held):
                    g = int(g_np)
                    not_s = float(qty[g]) * float(sp_now[k_i])
                    c_s = not_s * SPOT_ONE_WAY_BASE_FRAC * cfg.cost_mult
                    tot_spot_cost += c_s
                    tot_traded_notional += not_s + float(qty[g]) * float(hi_p[k_i])
                    bar_cost += c_s
                    n_trades += 1
                    qty[g] = 0.0
                tot_spot_pnl += bar_spot_pnl
                tot_perp_pnl += bar_perp_pnl
                raw_eq = eq_before + bar_spot_pnl + bar_perp_pnl - bar_cost
                if raw_eq <= 0.0:
                    bankruptcy_shortfall += -raw_eq
                    equity = 0.0
                    ruin = True
                else:
                    equity = raw_eq
                eq_curve[step_i + 1] = equity
                hourly_net_r[step_i] = (equity - eq_before) / eq_before
                continue

        # 2. Execute delayed daily rebalance at bar t = pending_exec_t (using open prices at bar t!)
        # First mark held positions from t-1 close to t open before trading at t open
        if pending_target_active is not None and t == pending_exec_t:
            held_now = np.flatnonzero(qty > 1e-12)
            # Mark existing positions to t open
            for g_np in held_now:
                g = int(g_np)
                sp_op = float(spot_open[t, g]) if (math.isfinite(spot_open[t, g]) and spot_open[t, g] > 0.0) else float(last_spot_px[g])
                pp_op = float(panel.open_[t, g]) if (math.isfinite(panel.open_[t, g]) and panel.open_[t, g] > 0.0) else float(last_perp_px[g])
                bar_spot_pnl += float(qty[g]) * (sp_op - last_spot_px[g])
                bar_perp_pnl += -float(qty[g]) * (pp_op - last_perp_px[g])
                last_spot_px[g] = sp_op
                last_perp_px[g] = pp_op

            eq_at_open = eq_before + bar_spot_pnl + bar_perp_pnl

            # Filter target active coins that actually have valid open prices on both spot and perp at bar t
            valid_targets = sorted(
                g for g in pending_target_active
                if math.isfinite(spot_open[t, g]) and spot_open[t, g] > 0.0
                and math.isfinite(panel.open_[t, g]) and panel.open_[t, g] > 0.0
                and panel.present[t, g] and (~panel.is_frozen[t, g]) and (panel.contract_epoch[t, g] >= 0)
            )
            tgt_set = set(valid_targets)

            # Close positions no longer in tgt_set
            for g_np in held_now:
                g = int(g_np)
                if g not in tgt_set:
                    c_s, c_p = _close_position(t, g, last_spot_px[g], last_perp_px[g], stressed=False)
                    bar_cost += c_s + c_p

            # Size target positions (equal weight, capped at 20% total capital per coin, 1.5x notional-to-capital)
            k_act = len(valid_targets)
            if k_act > 0 and eq_at_open > 0.0:
                cap_per_coin = min(eq_at_open / float(k_act), cfg.max_coin_capital_frac * eq_at_open)
                notional_per_leg = cap_per_coin / (1.0 + 1.0 / cfg.perp_max_leverage)  # cap / 1.5
                for g in valid_targets:
                    sp_op = float(spot_open[t, g])
                    pp_op = float(panel.open_[t, g])
                    # Base qty matched between spot and perp; use max(sp_op, pp_op) to guarantee cap <= cap_per_coin
                    q_tgt = notional_per_leg / max(sp_op, pp_op)
                    dq = abs(q_tgt - float(qty[g]))
                    # Avoid tiny dust rebalances (< 1% relative change) on existing positions
                    if qty[g] > 1e-12 and dq / qty[g] < 0.01:
                        continue
                    if dq > 1e-12:
                        not_s = dq * sp_op
                        not_p = dq * pp_op
                        c_s = not_s * SPOT_ONE_WAY_BASE_FRAC * cfg.cost_mult
                        c_p = not_p * _perp_1w_cost(t, g, stressed=False)
                        tot_spot_cost += c_s
                        tot_perp_cost += c_p
                        tot_traded_notional += not_s + not_p
                        bar_cost += c_s + c_p
                        n_trades += 1
                        qty[g] = q_tgt
                        last_spot_px[g] = sp_op
                        last_perp_px[g] = pp_op
            pending_target_active = None
            pending_exec_t = -1

        # 3. Mark-to-market to bar t close & settle funding at bar t close
        held_c = np.flatnonzero(qty > 1e-12)
        if len(held_c) > 0:
            for g_np in held_c:
                g = int(g_np)
                sp_cl = float(spot_close[t, g]) if (math.isfinite(spot_close[t, g]) and spot_close[t, g] > 0.0) else float(last_spot_px[g])
                pp_cl = float(panel.close[t, g]) if (math.isfinite(panel.close[t, g]) and panel.close[t, g] > 0.0) else float(last_perp_px[g])
                bar_spot_pnl += float(qty[g]) * (sp_cl - last_spot_px[g])
                bar_perp_pnl += -float(qty[g]) * (pp_cl - last_perp_px[g])
                last_spot_px[g] = sp_cl
                last_perp_px[g] = pp_cl
                if math.isfinite(panel.tier_half_spread_bps[t, g]):
                    last_hs_bps[g] = float(panel.tier_half_spread_bps[t, g])
                if math.isfinite(panel.tier_base_slip_bps[t, g]):
                    last_bs_bps[g] = float(panel.tier_base_slip_bps[t, g])
                if math.isfinite(panel.sigma_720[t, g]):
                    last_sig720[g] = float(panel.sigma_720[t, g])

                # Short perp receives funding when fundingRate > 0 (+qty * mark * fr)
                if panel.funding_settles[t, g]:
                    fr = float(panel.funding_event_rate[t, g])
                    mc = float(panel.mark_close[t, g])
                    ref_px = mc if (math.isfinite(mc) and mc > 0.0) else pp_cl
                    if math.isfinite(fr) and math.isfinite(ref_px) and ref_px > 0.0:
                        bar_funding += float(qty[g]) * ref_px * fr

        # Forced delist / epoch-end exit at bar t close if coin cannot be held into t+1
        for g_np in np.flatnonzero(qty > 1e-12):
            g = int(g_np)
            can_cont = (
                panel.can_hold_next_top30[t, g]
                and math.isfinite(spot_close[t, g]) and spot_close[t, g] > 0.0
                and (t + 1 >= T or (math.isfinite(spot_close[t + 1, g]) and spot_close[t + 1, g] > 0.0))
            )
            if not can_cont:
                c_s, c_p = _close_position(t, g, last_spot_px[g], last_perp_px[g], stressed=False)
                bar_cost += c_s + c_p

        equity_mid = eq_before + bar_spot_pnl + bar_perp_pnl + bar_funding - bar_cost

        # 4. External daily-loss breaker
        halted = breaker.update(int(panel.ts_ms[t]), equity_mid)
        if halted:
            held_b = np.flatnonzero(qty > 1e-12)
            if len(held_b) > 0:
                for g_np in held_b:
                    g = int(g_np)
                    c_s, c_p = _close_position(t, g, last_spot_px[g], last_perp_px[g], stressed=True)
                    bar_cost += c_s + c_p
                breaker_trips += 1
            pending_target_active = None
            pending_exec_t = -1

        tot_spot_pnl += bar_spot_pnl
        tot_perp_pnl += bar_perp_pnl
        tot_funding += bar_funding

        raw_eq = eq_before + bar_spot_pnl + bar_perp_pnl + bar_funding - bar_cost
        if raw_eq <= 0.0:
            bankruptcy_shortfall += -raw_eq
            equity = 0.0
            qty.fill(0.0)
            ruin = True
        else:
            equity = raw_eq

        # Track exposure
        held_end = np.flatnonzero(qty > 1e-12)
        if len(held_end) > 0 and equity > 0.0:
            cap_used = float(np.sum(qty[held_end] * last_spot_px[held_end]) + 0.5 * np.sum(qty[held_end] * last_perp_px[held_end]))
            frac = cap_used / equity
            sum_gross_cap_frac += frac
            max_gross_cap_frac = max(max_gross_cap_frac, frac)
            active_coin_hours += len(held_end)

        # 5. Daily 00:00 UTC decision (bar t) -> scheduled for NEXT hourly bar t + 1
        if (not ruin) and (not halted) and panel.is_day_00[t] and (t + 1 <= e_idx):
            u_idxs = np.flatnonzero(
                panel.in_top30[t]
                & panel.can_hold_next_top30[t]
                & np.isfinite(spot_close[t]) & (spot_close[t] > 0.0)
                & np.isfinite(panel.close[t]) & (panel.close[t] > 0.0)
            )
            chosen: set[int] = set()
            for g_np in u_idxs:
                g = int(g_np)
                fr_168 = float(f_roll[t, g])
                if not (math.isfinite(fr_168) and fr_168 > 0.0):
                    continue
                if qty[g] > 1e-12:
                    # Already held: stay in position as long as f_roll168 > 0 and still in universe
                    chosen.add(g)
                else:
                    # Entry gate: expected funding over hold_days > m * base round-trip cost
                    c_rt_base = 2.0 * (SPOT_ONE_WAY_BASE_FRAC + _perp_1w_base_cost(t, g))
                    exp_fund = fr_168 * float(cfg.hold_days * 24)
                    if exp_fund > cfg.entry_cost_mult_m * c_rt_base:
                        chosen.add(g)
            pending_target_active = chosen
            pending_exec_t = t + 1

        eq_curve[step_i + 1] = equity
        if eq_before > 0.0:
            hourly_net_r[step_i] = (equity - eq_before) / eq_before

    # Compute daily returns (00:00 UTC to 00:00 UTC) and standard metrics
    ts_slice = panel.ts_ms[s_idx : e_idx + 1]
    day_mask = panel.is_day_00[s_idx : e_idx + 1]
    day_pos = np.flatnonzero(day_mask)
    daily_eq = eq_curve[day_pos + 1]
    daily_ts = ts_slice[day_pos]
    daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1e-12) if len(daily_eq) > 1 else np.array([], dtype=np.float64)
    daily_ret_ts = daily_ts[1:] if len(daily_ts) > 1 else np.array([], dtype=np.int64)

    net_pnl = equity - equity_start
    total_costs = tot_spot_cost + tot_perp_cost + tot_liq_cost
    expected_end = equity_start + tot_spot_pnl + tot_perp_pnl + tot_funding - total_costs + bankruptcy_shortfall
    cons_err = abs(equity - expected_end)

    # Sharpe on hourly returns (matching metrics.py convention) and daily returns
    hr_std = float(np.std(hourly_net_r, ddof=1)) if len(hourly_net_r) > 1 else 0.0
    net_sharpe_hourly = float(np.mean(hourly_net_r) / hr_std * math.sqrt(8760.0)) if hr_std > 1e-12 else 0.0
    dr_std = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    net_sharpe_daily = float(np.mean(daily_rets) / dr_std * math.sqrt(365.0)) if dr_std > 1e-12 else 0.0

    peak = np.maximum.accumulate(eq_curve)
    dd = np.where(peak > 0.0, 1.0 - eq_curve / peak, 0.0)
    max_dd_pct = float(np.max(dd) * 100.0)
    months = float(t_steps) / (8760.0 / 12.0)
    monthly_comp_pct = float(((equity / equity_start) ** (1.0 / max(months, 1e-9)) - 1.0) * 100.0) if equity > 0.0 else -100.0

    return {
        "metrics": {
            "equity_start_usdt": equity_start,
            "equity_end_usdt": float(equity),
            "net_pnl_usdt": float(net_pnl),
            "net_return_pct": float(net_pnl / equity_start * 100.0),
            "monthly_comp_return_pct": monthly_comp_pct,
            "net_sharpe": net_sharpe_daily,
            "net_sharpe_hourly": net_sharpe_hourly,
            "max_drawdown_pct": max_dd_pct,
            "spot_pnl_usdt": float(tot_spot_pnl),
            "perp_pnl_usdt": float(tot_perp_pnl),
            "funding_income_usdt": float(tot_funding),
            "spot_cost_usdt": float(tot_spot_cost),
            "perp_cost_usdt": float(tot_perp_cost),
            "liq_cost_usdt": float(tot_liq_cost),
            "total_cost_usdt": float(total_costs),
            "tot_traded_notional_usdt": float(tot_traded_notional),
            "n_trades": int(n_trades),
            "liquidations": int(liquidations),
            "breaker_trips": int(breaker_trips),
            "avg_capital_util": float(sum_gross_cap_frac / max(t_steps, 1)),
            "max_capital_util": float(max_gross_cap_frac),
            "avg_active_coins": float(active_coin_hours / max(t_steps, 1)),
            "conservation_err_usdt": float(cons_err),
            "n_days": int(len(daily_rets)),
        },
        "daily_returns": daily_rets.tolist(),
        "daily_ts_ms": daily_ret_ts.tolist(),
    }


def block_paired_bootstrap_sharpe_diff(
    r_mix: np.ndarray,
    r_base: np.ndarray,
    *,
    block_len: int = 14,
    n_boot: int = 2000,
    seed: int = 20261227,
) -> dict[str, float]:
    """14-day block paired bootstrap for (Sharpe(r_mix) - Sharpe(r_base)) 90% CI."""
    r_m = np.asarray(r_mix, dtype=np.float64)
    r_b = np.asarray(r_base, dtype=np.float64)
    n = min(len(r_m), len(r_b))
    r_m, r_b = r_m[:n], r_b[:n]
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    max_start = max(1, n - block_len + 1)

    def _sr(x: np.ndarray) -> float:
        s = float(np.std(x, ddof=1))
        return float(np.mean(x) / s * math.sqrt(365.0)) if s > 1e-12 else 0.0

    obs_diff = _sr(r_m) - _sr(r_b)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_len) for st in starts])[:n]
        diffs[b] = _sr(r_m[idx]) - _sr(r_b[idx])
    lo90, hi90 = np.percentile(diffs, [5.0, 95.0])
    return {
        "obs_sharpe_diff": float(obs_diff),
        "ci90_lo": float(lo90),
        "ci90_hi": float(hi90),
        "contains_zero": bool(lo90 <= 0.0 <= hi90),
        "n_days": int(n),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
