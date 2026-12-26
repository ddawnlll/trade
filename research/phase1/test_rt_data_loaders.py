"""Automated Phase 1 Red-Team closure tests for RT-P0-04, RT-P0-05, RT-P0-09, RT-P0-10 & features.py.

Locked reference: ``research/phase1/phase1_preregistration.md`` (SEED_RT_LOADERS = 20260105).
Strict seal compliance: all real-archive reads use ONLY unsealed data (< 2023-12-18 00:00:00Z).
"""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from research.pipeline.data_loader import (
    BURNIN_HOURS,
    DAILY_PATCH_CACHE_ROOT,
    KLINE_COLUMNS,
    S3_CACHE_ROOT,
    TAKER_FEE_BPS_PER_SIDE,
    causal_recency_eligible,
    compute_force_close_cost,
    ensure_no_cross_epoch_windows,
    fetch_and_patch_pretrain_1h_gaps,
    filter_replay_memory_rows,
    find_missing_pretrain_gap_symbols,
    load_cached_funding,
    load_cached_klines,
    mask_frozen_bars,
    mask_missing_months,
    read_binance_csv_from_zip,
    snap_funding_timestamps,
    split_contract_epochs,
)
from research.pipeline.features import (
    FEATURE_NAMES,
    N_FEATURES,
    audit_feature_causality,
    audit_fill_proxy,
    audit_scaler_causality,
    compute_features,
    compute_pbar_targets,
)
from research.pipeline.splits import (
    HOUR_MS,
    LeakageDetectedError,
    PRETRAIN_LAST_H24,
    SEALED_CUTOFF_MS,
    SEED_RT_LOADERS,
    SEL_LAST_H24,
    SealedSliceError,
    assert_unsealed,
    is_valid_horizon_open_time,
    mask_slice_targets,
    to_utc_ms,
)


def _rng(stream_id: int) -> np.random.Generator:
    ss = np.random.SeedSequence([SEED_RT_LOADERS, stream_id])
    return np.random.default_rng(ss)


def _make_synthetic_ohlcv(
    n_bars: int,
    rng: np.random.Generator,
    start_utc: str = "2022-01-01 00:00:00Z",
    symbol: str = "SYNTHUSDT",
) -> pd.DataFrame:
    start_ms = to_utc_ms(start_utc)
    open_time = start_ms + np.arange(n_bars, dtype=np.int64) * HOUR_MS
    rets = rng.normal(0.0, 0.01, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[100.0, close[:-1]]
    wick_hi = np.abs(rng.normal(0.0, 0.004, size=n_bars)) * open_
    wick_lo = np.abs(rng.normal(0.0, 0.004, size=n_bars)) * open_
    high = np.maximum(open_, close) + wick_hi
    low = np.maximum(np.minimum(open_, close) - wick_lo, 1e-6)
    volume = rng.uniform(100.0, 5000.0, size=n_bars)
    count = rng.integers(50, 2000, size=n_bars, dtype=np.int64)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "open_time": open_time,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "count": count,
        }
    )


def _make_synthetic_panel(
    t_len: int,
    n_assets: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    rets = rng.normal(0.0, 0.01, size=(t_len, n_assets))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = np.vstack([np.full((1, n_assets), 100.0), close[:-1]])
    spread = np.abs(rng.normal(0.0, 0.003, size=(t_len, n_assets))) * open_
    high = np.maximum(open_, close) + spread
    low = np.maximum(np.minimum(open_, close) - spread, 1e-6)
    volume = rng.uniform(500.0, 5000.0, size=(t_len, n_assets))
    p_bar = close * np.exp(rng.normal(0.0, 0.001, size=(t_len, n_assets)))
    ohlcv = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    funding = {
        "funding_per_h": rng.normal(0.0, 1e-5, size=(t_len, n_assets)),
        "time_to_next_funding": np.tile((np.arange(t_len) % 8).astype(np.float64)[:, None], (1, n_assets)),
    }
    return ohlcv, funding, p_bar


# ---------------------------------------------------------------------------
# RT-P0-04 — Contract Epoch Splitting
# ---------------------------------------------------------------------------

class TestRTP004ContractEpochs:
    @pytest.mark.parametrize(
        "halt_hours,expect_split",
        [
            (19 * 24, True),   # AERGOUSDT mirror (19d)
            (26 * 24, True),   # PUMPUSDT mirror (26d)
            (24, True),        # Exact 24h boundary -> MUST split
            (23, False),       # Exact 23h negative control -> MUST NOT split
        ],
    )
    def test_synthetic_halt_missing_bars(self, halt_hours: int, expect_split: bool) -> None:
        rng = _rng(100 + halt_hours)
        n_pre = BURNIN_HOURS + 100
        n_post = BURNIN_HOURS + 100
        full = _make_synthetic_ohlcv(n_pre + halt_hours + n_post, rng)
        # Drop the halted hours completely (missing bar gap)
        df = pd.concat([full.iloc[:n_pre], full.iloc[n_pre + halt_hours :]], ignore_index=True)

        out = split_contract_epochs(df, min_halt_hours=24, burn_in_hours=BURNIN_HOURS)
        epochs = out["contract_epoch"].unique().tolist()

        if expect_split:
            assert epochs == [0, 1]
            # Forced close at exact last active bar before halt
            fc_idx = out.index[out["force_close_flag"]].tolist()
            assert fc_idx == [n_pre - 1]
            # Fresh 1,440h burn-in required in epoch 1
            ep1 = out.loc[out["contract_epoch"] == 1].reset_index(drop=True)
            assert not ep1.loc[: BURNIN_HOURS - 1, "burn_in_ok"].any()
            assert bool(ep1.loc[BURNIN_HOURS, "burn_in_ok"])
            # Cross-epoch assertion catches spanning window
            ensure_no_cross_epoch_windows(out["contract_epoch"], [0, n_pre], [n_pre - 1, len(out) - 1])
            with pytest.raises(ValueError, match="Cross-epoch"):
                ensure_no_cross_epoch_windows(out["contract_epoch"], [n_pre - 5], [n_pre + 5])
        else:
            assert epochs == [0]
            assert int(out["force_close_flag"].sum()) == 0
            ensure_no_cross_epoch_windows(out["contract_epoch"], [0], [len(out) - 1])

    def test_synthetic_halt_zero_volume_bars(self) -> None:
        rng = _rng(150)
        df = _make_synthetic_ohlcv(300, rng)
        # 24 consecutive zero-vol bars inside [first_active, last_active]
        df.loc[100:123, "volume"] = 0.0
        out = split_contract_epochs(df, min_halt_hours=24, burn_in_hours=50)
        assert out["contract_epoch"].unique().tolist() == [0, 1]
        assert int(out.loc[99, "force_close_flag"]) == 1
        assert bool(out.loc[100:123, "in_halt"].all())
        assert int(out.loc[124, "contract_epoch"]) == 1
        assert int(out.loc[124, "epoch_bar_age_hours"]) == 0
        # Force-close cost helper uses 5.0 bps VIP 0 taker + spread + slippage
        cost = compute_force_close_cost(100.0, side_fee_bps=TAKER_FEE_BPS_PER_SIDE, half_spread_bps=2.0, slippage_bps=3.0)
        assert cost == pytest.approx(100.0 * 10.0 / 10_000.0, abs=1e-12)

    def test_synthetic_migration_boundary_splits_without_gap(self) -> None:
        rng = _rng(160)
        df = _make_synthetic_ohlcv(200, rng, symbol="MIGUSDT")
        mig_ts = int(df.loc[100, "open_time"])
        out = split_contract_epochs(
            df,
            min_halt_hours=24,
            migration_timestamps_ms={"MIGUSDT": [mig_ts]},
            burn_in_hours=40,
        )
        assert out["contract_epoch"].unique().tolist() == [0, 1]
        assert out.index[out["force_close_flag"]].tolist() == [99]
        assert int(out.loc[100, "contract_epoch"]) == 1
        assert int(out.loc[100, "epoch_bar_age_hours"]) == 0

    @pytest.mark.parametrize(
        "symbol,expect_min_epochs,expect_force_close",
        [
            ("BNXUSDT", 2, True),   # 21d gap 2023-01-31..02-22 (unsealed)
            ("TLMUSDT", 2, True),   # 293d gap (unsealed)
            ("ICPUSDT", 2, True),   # 108d gap (unsealed)
            ("CVCUSDT", 1, True),   # Halted 2022-11-29+; relaunch in sealed period -> trailing force close
        ],
    )
    def test_unsealed_cached_1d_halted_contracts(
        self, symbol: str, expect_min_epochs: int, expect_force_close: bool
    ) -> None:
        df = load_cached_klines(symbol, interval="1d")
        assert not df.empty, f"Expected cached unsealed 1d klines for {symbol}"
        assert (df["open_time"] < SEALED_CUTOFF_MS).all()
        out = split_contract_epochs(df, min_halt_hours=24, burn_in_hours=BURNIN_HOURS, interval_hours=24)
        n_epochs = int(out["contract_epoch"].nunique())
        assert n_epochs >= expect_min_epochs, f"{symbol}: expected >= {expect_min_epochs} epochs, got {n_epochs}"
        assert bool(out["force_close_flag"].any()) == expect_force_close
        # Fresh burn-in check on every epoch with enough bars
        for ep_id, grp in out.groupby("contract_epoch"):
            g = grp.loc[~grp["in_halt"]]
            if g.empty:
                continue
            young = g.loc[g["epoch_bar_age_hours"] < BURNIN_HOURS]
            assert not young["burn_in_ok"].any(), f"{symbol}#e{ep_id} failed burn-in mask"
            mature = g.loc[g["epoch_bar_age_hours"] >= BURNIN_HOURS]
            if not mature.empty:
                assert mature["burn_in_ok"].all()
        # Verify 0 cross-epoch windows allowed
        if n_epochs >= 2:
            boundary = int(out.index[out["contract_epoch"].diff().fillna(0) > 0][0])
            with pytest.raises(ValueError, match="Cross-epoch"):
                ensure_no_cross_epoch_windows(out["contract_epoch"], [boundary - 1], [boundary])

    def test_rt_p1_01_pbar_targets_mask_cross_epoch(self) -> None:
        # Exact RT-P1-01 counterexample: 2x jump across epoch 0 -> 1 boundary
        ep = np.array(([0] * 30 + [1] * 30), dtype=np.int64)[:, None]
        p_bar = np.array(([100.0] * 30 + [200.0] * 30), dtype=np.float64)[:, None]
        sigma_1h = np.full((60, 1), 0.01, dtype=np.float64)

        targets = compute_pbar_targets(p_bar, sigma_1h, horizons=(1, 4, 24), contract_epoch=ep)
        for h in (1, 4, 24):
            arr = targets[h]
            # Every window [t, t + h] crossing boundary 29 -> 30 must be NaN
            assert np.isnan(arr[30 - h : 30, 0]).all(), f"h={h} leaked across epoch boundary"
            # Intra-epoch bars strictly inside epoch 0 and epoch 1 remain finite (0.0)
            assert np.all(arr[: 30 - h, 0] == 0.0)
            assert np.all(arr[30 : 60 - h, 0] == 0.0)

        # Intermediate epoch blip (0 -> 1 -> 0) inside [t, t + h] must also be masked
        ep_blip = np.zeros((40, 1), dtype=np.int64)
        ep_blip[15, 0] = 1
        pb_blip = np.full((40, 1), 100.0, dtype=np.float64)
        sig_blip = np.full((40, 1), 0.01, dtype=np.float64)
        t_blip = compute_pbar_targets(pb_blip, sig_blip, horizons=(4,), contract_epoch=ep_blip)[4]
        assert np.isnan(t_blip[11:16, 0]).all()  # t=11..15 all touch bar 15
        assert float(t_blip[10, 0]) == 0.0       # [10..14] strictly epoch 0

        # Backward compatibility when contract_epoch is omitted
        unmasked = compute_pbar_targets(p_bar, sigma_1h, horizons=(1, 4))
        assert unmasked[1][29, 0] == pytest.approx(np.log(2.0) / 0.01, rel=1e-12)
        assert unmasked[4][26, 0] == pytest.approx(np.log(2.0) / 0.02, rel=1e-12)

    def test_rt_p1_01_burn_in_requires_active_bars(self) -> None:
        # Exact RT-P1-01 counterexample: 5 hourly bars spaced 23h apart (22h gaps < 24h halt)
        start_ms = to_utc_ms("2022-01-01 00:00:00Z")
        open_times = [start_ms + k * 23 * HOUR_MS for k in range(5)]
        df_sparse = pd.DataFrame(
            {
                "symbol": ["SPARSEUSDT"] * 5,
                "open_time": open_times,
                "open": [100.0] * 5,
                "high": [101.0] * 5,
                "low": [99.0] * 5,
                "close": [100.5] * 5,
                "volume": [1000.0] * 5,
                "count": [50] * 5,
            }
        )
        out = split_contract_epochs(df_sparse, min_halt_hours=24, burn_in_hours=60, interval_hours=1)
        assert out["contract_epoch"].unique().tolist() == [0]
        assert out["epoch_bar_age_hours"].tolist() == [0, 23, 46, 69, 92]
        assert out["epoch_prior_active_bars"].tolist() == [0, 1, 2, 3, 4]
        assert not out["burn_in_ok"].any()

        # Positive control: 61 consecutive active hourly bars passes burn-in at bar 60
        df_dense = _make_synthetic_ohlcv(61, _rng(175), symbol="DENSEUSDT")
        out_dense = split_contract_epochs(df_dense, min_halt_hours=24, burn_in_hours=60, interval_hours=1)
        assert not out_dense.loc[:59, "burn_in_ok"].any()
        assert bool(out_dense.loc[60, "burn_in_ok"]) is True
        assert int(out_dense.loc[60, "epoch_prior_active_bars"]) == 60
        assert int(out_dense.loc[60, "epoch_bar_age_hours"]) == 60


# ---------------------------------------------------------------------------
# RT-P0-05 — 25h Open-Time Purge Buffer & SealedSliceError
# ---------------------------------------------------------------------------

class TestRTP005SplitsAndSealGuard:
    def test_h24_exact_boundaries(self) -> None:
        # Canonical constants match spec
        assert PRETRAIN_LAST_H24 == pd.Timestamp("2022-10-09 22:00:00", tz="UTC")
        assert SEL_LAST_H24 == pd.Timestamp("2023-12-16 22:00:00", tz="UTC")

        # Pre-training h=24
        assert is_valid_horizon_open_time("2022-10-09 22:00:00Z", 24, "pretrain") is True
        assert is_valid_horizon_open_time("2022-10-09 23:00:00Z", 24, "pretrain") is False
        assert is_valid_horizon_open_time("2022-10-10 23:00:00Z", 24, "pretrain") is False
        assert is_valid_horizon_open_time("2022-10-11 00:00:00Z", 24, "pretrain") is False

        # Selection h=24
        assert is_valid_horizon_open_time("2023-12-16 22:00:00Z", 24, "selection") is True
        assert is_valid_horizon_open_time("2023-12-16 23:00:00Z", 24, "selection") is False
        assert is_valid_horizon_open_time("2023-12-17 23:00:00Z", 24, "selection") is False

    def test_h1_and_h4_boundaries(self) -> None:
        # h=1: open_time + 2h + 5m < gap_start
        assert is_valid_horizon_open_time("2022-10-10 21:00:00Z", 1, "pretrain") is True
        assert is_valid_horizon_open_time("2022-10-10 22:00:00Z", 1, "pretrain") is False
        assert is_valid_horizon_open_time("2023-12-17 21:00:00Z", 1, "selection") is True
        assert is_valid_horizon_open_time("2023-12-17 22:00:00Z", 1, "selection") is False

        # h=4: open_time + 5h + 5m < gap_start
        assert is_valid_horizon_open_time("2022-10-10 18:00:00Z", 4, "pretrain") is True
        assert is_valid_horizon_open_time("2022-10-10 19:00:00Z", 4, "pretrain") is False
        assert is_valid_horizon_open_time("2023-12-17 18:00:00Z", 4, "selection") is True
        assert is_valid_horizon_open_time("2023-12-17 19:00:00Z", 4, "selection") is False

    def test_mask_slice_targets_vectorized(self) -> None:
        base_ms = to_utc_ms("2023-12-16 20:00:00Z")
        open_times = [base_ms + k * HOUR_MS for k in range(28)]  # 20:00Z Dec 16 .. 23:00Z Dec 17
        mask = mask_slice_targets(open_times, 24, "selection")
        expected = np.array([is_valid_horizon_open_time(t, 24, "selection") for t in open_times], dtype=bool)
        assert np.array_equal(mask, expected)
        assert mask.tolist()[:3] == [True, True, True]   # 20:00, 21:00, 22:00
        assert not mask[3:].any()                        # 23:00Z+ all masked

    @pytest.mark.parametrize(
        "ts",
        [
            "2023-12-18 00:00:00Z",
            "2023-12-18 00:01:00Z",
            "2023-12-19 00:01:00Z",
            "2026-11-30 23:00:00Z",
            pd.Timestamp("2023-12-18 00:00:00", tz="UTC"),
            SEALED_CUTOFF_MS,
            SEALED_CUTOFF_MS + 60_000,
        ],
    )
    def test_sealed_slice_error_raised(self, ts) -> None:
        with pytest.raises(SealedSliceError):
            assert_unsealed(ts)
        # Explicit metadata-only override permitted
        assert_unsealed(ts, allow_metadata_only=True)

    def test_unsealed_just_before_cutoff_and_loaders_block_sealed(self) -> None:
        assert_unsealed("2023-12-17 23:59:59.999Z")
        with pytest.raises(SealedSliceError):
            assert_unsealed([to_utc_ms("2023-12-17 23:00:00Z"), SEALED_CUTOFF_MS])
        with pytest.raises(SealedSliceError):
            is_valid_horizon_open_time("2024-01-01 00:00:00Z", 24, "final")
        with pytest.raises(SealedSliceError):
            load_cached_klines("BTCUSDT", interval="1h", year_months=["2024-01"])
        with pytest.raises(SealedSliceError):
            load_cached_funding("BTCUSDT", year_months=["2024-01"])

    @pytest.mark.parametrize(
        "bad_ts",
        [
            None,
            pd.NaT,
            np.datetime64("NaT"),
            float("nan"),
            float("inf"),
            float("-inf"),
            np.float64("nan"),
            np.float64("inf"),
            True,
            False,
            np.bool_(True),
            1_702_857_600,          # Unix seconds (2023-12-18 00:00:00Z)
            1_600_000_000,          # Unix seconds (< 1e12)
            999_999_999_999,        # Boundary just below 1e12 ms
            1_702_857_600.0,        # Float Unix seconds
            "NaT",
            [to_utc_ms("2022-01-01 00:00:00Z"), pd.NaT],
            [to_utc_ms("2022-01-01 00:00:00Z"), 1_702_857_600],
            pd.Series([True, False]),
            pd.Series([float("inf")]),
            pd.Series([1_702_857_600], dtype="int64"),
            np.array([1_702_857_600], dtype=np.int64),
            np.array([True], dtype=bool),
        ],
    )
    def test_rt_p1_02_assert_unsealed_rejects_invalid_timestamps(self, bad_ts) -> None:
        with pytest.raises((ValueError, SealedSliceError)):
            assert_unsealed(bad_ts)


# ---------------------------------------------------------------------------
# RT-P0-09 — Funding Timestamp Snapping, Delta Interval, & Missing Mask
# ---------------------------------------------------------------------------

class TestRTP009FundingLoader:
    def test_synthetic_jitter_and_csv_interval_mismatch(self) -> None:
        base_ms = to_utc_ms("2022-11-01 00:00:00Z")
        # Construct transitions: Δ = 3h, 8h, 1h, 2h, 6h while CSV column lies with 4h!
        offsets_h = [0, 3, 11, 12, 14, 20]
        jitters_ms = [0, 47, -47, 12, -31, 47]
        rows = []
        for off, jit in zip(offsets_h, jitters_ms):
            rows.append(
                {
                    "calc_time": base_ms + off * HOUR_MS + jit,
                    "funding_interval_hours": 4,  # Deliberately wrong CSV value
                    "last_funding_rate": 0.0006,
                }
            )
        # Add two quarantined outliers (+1,001 ms and -1,001 ms)
        rows.append({"calc_time": base_ms + 28 * HOUR_MS + 1001, "funding_interval_hours": 8, "last_funding_rate": 0.0008})
        rows.append({"calc_time": base_ms + 36 * HOUR_MS - 1001, "funding_interval_hours": 8, "last_funding_rate": 0.0008})

        clean, quarantined = snap_funding_timestamps(pd.DataFrame(rows), max_jitter_ms=1000)

        assert len(quarantined) == 2
        assert quarantined["jitter_quarantined"].all()
        assert len(clean) == 6
        assert (clean["snapped_ms"] % HOUR_MS == 0).all()
        assert int(clean["jitter_ms"].abs().max()) == 47

        expected_intervals = [3.0, 8.0, 1.0, 2.0, 6.0]
        assert np.isnan(clean.loc[0, "interval_h"])
        assert np.allclose(clean.loc[1:, "interval_h"].to_numpy(), expected_intervals)
        # Hourly rate strictly divided by Δcalc_time, NOT CSV 4h
        expected_hourly = [0.0006 / ih for ih in expected_intervals]
        assert np.allclose(clean.loc[1:, "hourly_funding_rate"].to_numpy(), expected_hourly, rtol=1e-12)
        # Every non-NaN transition differed from CSV 4h
        assert clean.loc[1:, "csv_interval_mismatch"].all()

    def test_headerless_and_microsecond_zip_sniffing(self, tmp_path: Path) -> None:
        base_us = to_utc_ms("2022-05-01 00:00:00Z") * 1_000
        csv_body = "\n".join(
            [
                f"{base_us},8,0.0001",
                f"{base_us + 8 * HOUR_MS * 1_000},8,0.0002",
            ]
        )
        zpath = tmp_path / "TESTUSDT-fundingRate-2022-05.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("TESTUSDT-fundingRate-2022-05.csv", csv_body)
        df = read_binance_csv_from_zip(zpath, expected_columns=("calc_time", "funding_interval_hours", "last_funding_rate"))
        clean, q = snap_funding_timestamps(df)
        assert len(q) == 0
        assert len(clean) == 2
        assert float(clean.loc[1, "interval_h"]) == 8.0
        assert float(clean.loc[1, "hourly_funding_rate"]) == pytest.approx(0.0002 / 8.0)

    def test_unsealed_ftt_and_sol_2022_11(self) -> None:
        ftt = load_cached_funding("FTTUSDT", year_months=["2022-11"])
        assert not ftt.empty
        ftt_clean, ftt_q = snap_funding_timestamps(ftt, max_jitter_ms=1000)
        assert len(ftt_q) == 0
        assert int(ftt_clean["jitter_ms"].abs().max()) <= 47
        ts_ftt_6h = to_utc_ms("2022-11-14 08:00:00Z")
        row_6h = ftt_clean.loc[ftt_clean["snapped_ms"] == ts_ftt_6h]
        assert len(row_6h) == 1
        assert float(row_6h["interval_h"].iloc[0]) == 6.0
        assert float(row_6h["hourly_funding_rate"].iloc[0]) == pytest.approx(
            float(row_6h["last_funding_rate"].iloc[0]) / 6.0, abs=1e-15
        )
        # CSV column disagreed (8 != 6)
        assert bool(row_6h["csv_interval_mismatch"].iloc[0]) is True

        sol = load_cached_funding("SOLUSDT", year_months=["2022-11"])
        assert not sol.empty
        sol_clean, sol_q = snap_funding_timestamps(sol, max_jitter_ms=1000)
        assert len(sol_q) == 0
        assert int(sol_clean["jitter_ms"].abs().max()) <= 47
        assert int((sol_clean["interval_h"] == 2.0).sum()) == 98

    def test_missing_funding_month_masked_icp_2021_08_11(self) -> None:
        # Confirm ICPUSDT 2021-08..11 funding zips are absent in unsealed cache
        missing_months = ["2021-08", "2021-09", "2021-10", "2021-11"]
        avail: dict[tuple[str, str], dict[str, bool]] = {}
        rows = []
        for ym in missing_months:
            df_f = load_cached_funding("ICPUSDT", year_months=[ym])
            has_fr = not df_f.empty
            assert not has_fr, f"Expected missing fundingRate for ICPUSDT {ym}"
            avail[("ICPUSDT", ym)] = {
                "fundingRate": has_fr,
                "markPriceKlines_1h": True,
                "premiumIndexKlines_1h": True,
            }
            rows.append({"symbol": "ICPUSDT", "month": ym, "funding_per_h": 0.0, "mark_close": 50.0})
        # Add one complete control month
        avail[("BTCUSDT", "2021-08")] = {
            "fundingRate": True,
            "markPriceKlines_1h": True,
            "premiumIndexKlines_1h": True,
        }
        rows.append({"symbol": "BTCUSDT", "month": "2021-08", "funding_per_h": 0.0001, "mark_close": 45000.0})

        masked = mask_missing_months(pd.DataFrame(rows), avail)
        icp = masked.loc[masked["symbol"] == "ICPUSDT"]
        assert not icp["tradable"].any()
        assert icp["funding_per_h"].isna().all()
        assert icp["mark_close"].isna().all()
        # Control row remains intact
        btc = masked.loc[masked["symbol"] == "BTCUSDT"]
        assert bool(btc["tradable"].iloc[0]) is True
        assert float(btc["funding_per_h"].iloc[0]) == pytest.approx(0.0001)

    def test_rt_p1_03_no_interval_bridge_across_quarantined_funding(self) -> None:
        # Exact RT-P1-03 counterexample: [0h, 8h+1001ms (quarantined), 16h]
        base_ms = to_utc_ms("2022-06-01 00:00:00Z")
        df = pd.DataFrame(
            [
                {"calc_time": base_ms, "funding_interval_hours": 8, "last_funding_rate": 0.0001},
                {"calc_time": base_ms + 8 * HOUR_MS + 1001, "funding_interval_hours": 8, "last_funding_rate": 0.0002},
                {"calc_time": base_ms + 16 * HOUR_MS, "funding_interval_hours": 8, "last_funding_rate": 0.0003},
                {"calc_time": base_ms + 24 * HOUR_MS, "funding_interval_hours": 8, "last_funding_rate": 0.0004},
            ]
        )
        clean, quarantined = snap_funding_timestamps(df, max_jitter_ms=1000)
        assert len(quarantined) == 1
        assert len(clean) == 3
        # Row 0 has no prior; row 1 (16h) follows quarantined 8h -> MUST be NaN (not 16.0h!)
        assert np.isnan(clean.loc[0, "interval_h"])
        assert np.isnan(clean.loc[1, "interval_h"])
        assert np.isnan(clean.loc[1, "hourly_funding_rate"])
        # Row 2 (24h) cleanly follows row 1 (16h) -> 8.0h
        assert float(clean.loc[2, "interval_h"]) == 8.0
        assert float(clean.loc[2, "hourly_funding_rate"]) == pytest.approx(0.0004 / 8.0, rel=1e-12)

        # Also test negative jitter (-1001 ms) and prev_snapped_ms bridging guard
        df_neg = pd.DataFrame(
            [
                {"calc_time": base_ms + 8 * HOUR_MS - 1001, "funding_interval_hours": 8, "last_funding_rate": 0.0002},
                {"calc_time": base_ms + 16 * HOUR_MS, "funding_interval_hours": 8, "last_funding_rate": 0.0003},
            ]
        )
        clean_neg, q_neg = snap_funding_timestamps(df_neg, max_jitter_ms=1000, prev_snapped_ms=base_ms)
        assert len(q_neg) == 1
        assert len(clean_neg) == 1
        assert np.isnan(clean_neg.loc[0, "interval_h"])
        assert np.isnan(clean_neg.loc[0, "hourly_funding_rate"])


# ---------------------------------------------------------------------------
# RT-P0-10 — Daily Kline Patch, k <= 3d Recency Filter, & Frozen-Bar Mask
# ---------------------------------------------------------------------------

class TestRTP010PatchRecencyAndFrozen:
    def test_pretrain_daily_patch_cached_and_fills_gaps(self) -> None:
        missing = find_missing_pretrain_gap_symbols(cache_root=S3_CACHE_ROOT)
        assert len(missing) > 0, "Expected cached 2022-02 / 2022-04 zips with missing gap windows"
        res = fetch_and_patch_pretrain_1h_gaps(missing, cache_root=S3_CACHE_ROOT, patch_root=DAILY_PATCH_CACHE_ROOT)
        assert len(res["files_failed"]) == 0, f"Unexpected failed downloads: {res['files_failed']}"
        assert res["total_recovered_bars"] >= 1584
        # Verify merged loader returns complete 672/672 (2022-02) and 720/720 (2022-04) bars
        for sym, dates in sorted(missing.items()):
            for ym, expected_n in (("2022-02", 672), ("2022-04", 720)):
                if any(d.startswith(ym) for d in dates):
                    df = load_cached_klines(sym, interval="1h", year_months=[ym], patch_root=DAILY_PATCH_CACHE_ROOT)
                    assert len(df) == expected_n, f"{sym} {ym}: got {len(df)}/{expected_n} after patch"
                    assert (df["open_time"] < SEALED_CUTOFF_MS).all()

    def test_causal_recency_k_le_3d_excludes_luna_and_ftt(self) -> None:
        # 2022-06 check: LUNAUSDT last active 2022-05-12; BTCUSDT & SOLUSDT active through 2022-05-31
        active_jun: dict[str, list[int]] = {}
        for sym in ("LUNAUSDT", "BTCUSDT", "SOLUSDT"):
            df = load_cached_klines(sym, interval="1d", year_months=["2022-05"])
            active_jun[sym] = df.loc[df["volume"] > 0, "open_time"].tolist()
        elig_jun = causal_recency_eligible(active_jun, "2022-06-01 00:00:00Z", max_inactive_hours=72)
        assert elig_jun["LUNAUSDT"] is False
        assert elig_jun["BTCUSDT"] is True
        assert elig_jun["SOLUSDT"] is True

        # 2022-12 check: FTTUSDT last active 2022-11-14; BTCUSDT & SOLUSDT active through 2022-11-30
        active_dec: dict[str, list[int]] = {}
        for sym in ("FTTUSDT", "BTCUSDT", "SOLUSDT"):
            df = load_cached_klines(sym, interval="1d", year_months=["2022-11"])
            active_dec[sym] = df.loc[df["volume"] > 0, "open_time"].tolist()
        elig_dec = causal_recency_eligible(active_dec, "2022-12-01 00:00:00Z", max_inactive_hours=72)
        assert elig_dec["FTTUSDT"] is False
        assert elig_dec["BTCUSDT"] is True
        assert elig_dec["SOLUSDT"] is True

    def test_synthetic_single_bar_exchange_wide_freeze(self) -> None:
        rng = _rng(210)
        df = _make_synthetic_ohlcv(100, rng)
        # Mirror 2024-10-28 20:00 UTC single zero-vol, zero-trades, O==H==L==C bar
        p = float(df.loc[49, "close"])
        df.loc[50, ["open", "high", "low", "close"]] = p
        df.loc[50, "volume"] = 0.0
        df.loc[50, "count"] = 0
        df["target_4h"] = rng.normal(0.0, 1.0, size=len(df))

        masked = mask_frozen_bars(df)
        assert bool(masked.loc[50, "is_frozen"]) is True
        assert bool(masked.loc[50, "halt_force_close"]) is True
        assert bool(masked.loc[49, "last_active_before_halt"]) is True
        # No fake 0.0 return on frozen bar OR bridging bar right after it
        assert np.isnan(masked.loc[50, "log_return_1h"])
        assert np.isnan(masked.loc[51, "log_return_1h"])
        assert np.isnan(masked.loc[50, "target_4h"])

        replay = filter_replay_memory_rows(masked)
        assert len(replay) == 99
        assert not replay["is_frozen"].any()

    def test_synthetic_sustained_freeze_491_of_744(self) -> None:
        rng = _rng(220)
        df = _make_synthetic_ohlcv(744, rng)
        freeze_start = 744 - 491  # 253 active, 491 frozen (mirrors AIAUSDT 2025-12)
        p = float(df.loc[freeze_start - 1, "close"])
        df.loc[freeze_start:, ["open", "high", "low", "close"]] = p
        df.loc[freeze_start:, "volume"] = 0.0
        df.loc[freeze_start:, "count"] = 0

        masked = mask_frozen_bars(df)
        assert int(masked["is_frozen"].sum()) == 491
        assert masked.loc[freeze_start:, "log_return_1h"].isna().all()
        assert int(masked["halt_force_close"].sum()) == 1
        assert bool(masked.loc[freeze_start, "halt_force_close"]) is True

        replay = filter_replay_memory_rows(masked)
        assert len(replay) == 253
        assert not replay["is_frozen"].any()
        assert int((replay["log_return_1h"] == 0.0).sum()) == 0


# ---------------------------------------------------------------------------
# features.py — 14 Causal Features, P_bar Targets, & Leakage Auditors
# ---------------------------------------------------------------------------

class TestFeaturesAndLeakageAudits:
    def test_feature_count_clip_and_pbar_targets(self) -> None:
        rng = _rng(300)
        t_len, n_assets = 260, 4
        ohlcv, funding, p_bar = _make_synthetic_panel(t_len, n_assets, rng)
        feats, sigma_1h = compute_features(ohlcv, funding, btc_idx=0)
        assert len(FEATURE_NAMES) == 14
        assert N_FEATURES == 14
        assert feats.shape == (t_len, n_assets, 14)
        assert sigma_1h.shape == (t_len, n_assets)
        finite = np.isfinite(feats)
        assert finite.any()
        assert float(np.max(np.abs(feats[finite]))) <= 5.0

        targets = compute_pbar_targets(p_bar, sigma_1h, horizons=(1, 4, 24))
        for h in (1, 4, 24):
            assert targets[h].shape == (t_len, n_assets)
            assert np.isnan(targets[h][-h:]).all()
        # Exact formula check on one valid bar
        t_chk, j_chk = 200, 1
        exp_val = np.log(p_bar[t_chk + 4, j_chk] / p_bar[t_chk, j_chk]) / (sigma_1h[t_chk, j_chk] * np.sqrt(4.0))
        assert targets[4][t_chk, j_chk] == pytest.approx(exp_val, rel=1e-12)

    def test_clean_features_pass_causality_and_frozen_epoch_mask(self) -> None:
        rng = _rng(310)
        ohlcv, funding, _ = _make_synthetic_panel(280, 3, rng)
        frozen = np.zeros((280, 3), dtype=bool)
        frozen[150, 1] = True
        ep = np.zeros((280, 3), dtype=np.int64)
        ep[180:, 2] = 1
        ohlcv["contract_epoch"] = ep

        feats, sigma = compute_features(ohlcv, funding, btc_idx=0, frozen_mask=frozen)
        assert np.isnan(feats[150, 1, :12]).all()
        assert np.isnan(sigma[150, 1])
        # Epoch reset forces burn-in NaN immediately after epoch 1 starts
        assert np.isnan(sigma[180, 2])
        assert np.isnan(feats[180, 2, 0])

        assert audit_feature_causality(compute_features, ohlcv, funding, perturb_bar=200) is True

    def test_audit_feature_causality_catches_future_leak(self) -> None:
        rng = _rng(320)
        ohlcv, funding, _ = _make_synthetic_panel(240, 3, rng)

        def leaky_features(o_panel, f_panel):
            feats, sig = compute_features(o_panel, f_panel)
            c = o_panel["close"]
            # Deliberate 1-bar look-ahead leak in r_1h
            feats[:-1, :, 0] = np.log(c[1:] / c[:-1]) / np.where(sig[:-1] > 0, sig[:-1], 1.0)
            return feats, sig

        with pytest.raises(LeakageDetectedError, match="causality"):
            audit_feature_causality(leaky_features, ohlcv, funding, perturb_bar=150)

    def test_audit_fill_proxy_catches_close_fill(self) -> None:
        rng = _rng(330)
        ohlcv, _, p_bar = _make_synthetic_panel(100, 3, rng)
        close = ohlcv["close"]
        assert audit_fill_proxy(p_bar, close, p_bar) is True
        with pytest.raises(LeakageDetectedError, match="Execution-fill leak"):
            audit_fill_proxy(close, close, p_bar)

    def test_audit_scaler_causality_catches_full_sample_leak(self) -> None:
        rng = _rng(340)
        raw = rng.normal(2.0, 1.5, size=200)
        raw[100:] = rng.normal(10.0, 6.0, size=100)  # distinct OOS distribution
        split_idx = 100

        # Train-only scaling passes
        tr_mean, tr_std = raw[:split_idx].mean(), raw[:split_idx].std()
        clean_scaled = (raw - tr_mean) / tr_std
        assert audit_scaler_causality(raw, clean_scaled, split_idx) is True

        # Full-sample scaling fails stateless check
        all_mean, all_std = raw.mean(), raw.std()
        leaky_scaled = (raw - all_mean) / all_std
        with pytest.raises(LeakageDetectedError, match="Scaler causality"):
            audit_scaler_causality(raw, leaky_scaled, split_idx)

        # Callback check also catches full-sample scaler
        with pytest.raises(LeakageDetectedError, match="Scaler causality"):
            audit_scaler_causality(raw, leaky_scaled, split_idx, scaler_fn=lambda x: (x - x.mean()) / x.std())

    def test_rt_p1_06c_inferred_frozen_catches_flat_zero_trades_positive_volume(self) -> None:
        # Exact RT-P1-06c counterexample: flat OHLC + trades == 0 even with volume > 0 and no explicit frozen_mask
        rng = _rng(350)
        ohlcv, funding, _ = _make_synthetic_panel(100, 2, rng)
        trades = rng.integers(50, 500, size=(100, 2)).astype(np.float64)
        flat_px = float(ohlcv["close"][49, 1])
        ohlcv["open"][50, 1] = flat_px
        ohlcv["high"][50, 1] = flat_px
        ohlcv["low"][50, 1] = flat_px
        ohlcv["close"][50, 1] = flat_px
        ohlcv["volume"][50, 1] = 100.0  # positive volume despite frozen flat+zero-trades bar
        trades[50, 1] = 0.0
        ohlcv["trades"] = trades

        feats, sigma = compute_features(ohlcv, funding, btc_idx=0)
        assert np.isnan(feats[50, 1, :12]).all()
        assert np.isnan(sigma[50, 1])
        # Next bar return bridging frozen bar 50 must also be NaN (not a fake return)
        assert np.isnan(feats[51, 1, 0])
        # Also verify key alias "count" works identically
        ohlcv_count = {k: v for k, v in ohlcv.items() if k != "trades"}
        ohlcv_count["count"] = trades
        feats_c, sigma_c = compute_features(ohlcv_count, funding, btc_idx=0)
        assert np.isnan(feats_c[50, 1, :12]).all()
        assert np.isnan(sigma_c[50, 1])
        assert np.isnan(feats_c[51, 1, 0])
