"""Phase 18 exam harness tests: frozen rounds/gap, K1 v2 reproduction, 7 gates.

Synthetic pass/fail examples per gate, the self-comparison (K1 v2 vs K1 v2 must
NOT pass), and fail-closed behaviour on missing/non-finite inputs. The real
K1 v2 reproduction on panel_v3 runs only when that panel is in the checkout.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from trade.data.splits import HOUR_MS, to_utc_ms

from research.phase18 import exam
from research.phase18.exam import (
    BOOT_BLOCK_H,
    BOOT_SEED,
    CandidateSeries,
    BaselineSeries,
    K1V2_STITCHED_SHARPE_REF,
    ROUNDS,
    TEST_YEARS,
    annualized_sharpe,
    assert_all_before_seal,
    baseline_from_phase17_raw,
    baseline_report,
    evaluate_exam,
    gap_hours,
    gate1_sharpe_and_bootstrap,
    gate2_drawdown_and_monthly,
    gate3_years_and_seeds,
    gate4_cost_liquidation_p30,
    gate5_ex_best_coin,
    gate6_beats_lightgbm,
    gate7_shuffle_leakage_test,
    inner_validation_window,
    mean_over_seeds,
    stitched,
    summarize_stitched,
)

REPO = Path(__file__).resolve().parents[1]
RAW17 = REPO / "research" / "phase17" / "walkforward_raw_results.json"
V3_PANEL_DIR = REPO / "data" / "panel_v3"

H_PER_YEAR = {2022: 8760, 2023: 8760, 2024: 8784}


def _series(mean_hourly: float, sd_hourly: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = rng.normal(mean_hourly, sd_hourly, size=n)
    # Center exactly so the planted Sharpe is deterministic.
    r = r - r.mean() + mean_hourly
    r = r * (sd_hourly / float(r.std(ddof=1))) if sd_hourly > 0 else r
    return r.astype(np.float64)


def _target_sharpe(r: np.ndarray, target: float, sd_hourly: float = 0.00256) -> np.ndarray:
    """Rescale a return series to an exact annualized Sharpe at a realistic vol.

    ``sd_hourly`` defaults to the 24% annual-vol scale used by the exam presets
    (0.24 / sqrt(8760) ~= 0.00256), so synthetic series look like engine outputs
    and the MC P30 gate behaves realistically instead of exploding.
    """
    r = np.asarray(r, dtype=np.float64).copy()
    r = r - r.mean()
    sd = float(r.std(ddof=1))
    if sd <= 0:
        raise ValueError("degenerate series")
    r = r / sd * sd_hourly
    mean_h = target * sd_hourly / math.sqrt(8760.0)
    return r + mean_h


def _yearly_with_sharpe(targets: dict[int, float], sd: float = 0.003, seed0: int = 100) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for k, y in enumerate(sorted(targets)):
        base = _series(0.0, sd, H_PER_YEAR[y], seed0 + k)
        out[y] = _target_sharpe(base, targets[y])
    return out


def _flat_yearly(const: float, seed0: int = 7) -> dict[int, np.ndarray]:
    return {y: np.full(H_PER_YEAR[y], const, dtype=np.float64) for y in TEST_YEARS}


# ---------------------------------------------------------------------------
# Frozen rounds / gap / inner validation / seal guard
# ---------------------------------------------------------------------------


def test_rounds_three_expanding_with_7day_gap() -> None:
    assert [r.test_year for r in ROUNDS] == [2022, 2023, 2024]
    assert TEST_YEARS == (2022, 2023, 2024)
    for rnd in ROUNDS:
        assert gap_hours(rnd) == 7 * 24
        assert to_utc_ms(rnd.train_end_utc) < to_utc_ms(rnd.test_start_utc)
        assert rnd.train_start_utc == "2020-07-01 00:00:00Z"
        assert to_utc_ms(rnd.test_end_utc) < to_utc_ms("2025-01-01 00:00:00Z")
    assert ROUNDS[0].train_end_utc == "2021-12-24 23:00:00Z"
    assert ROUNDS[1].train_end_utc == "2022-12-24 23:00:00Z"
    assert ROUNDS[2].train_end_utc == "2023-12-24 23:00:00Z"


def test_inner_validation_is_last_6_months_of_training() -> None:
    expect = {
        1: ("2021-06-25 00:00:00Z", "2021-12-24 23:00:00Z"),
        2: ("2022-06-25 00:00:00Z", "2022-12-24 23:00:00Z"),
        3: ("2023-06-25 00:00:00Z", "2023-12-24 23:00:00Z"),
    }
    for rnd in ROUNDS:
        s, e = inner_validation_window(rnd)
        assert (s, e) == expect[rnd.index]
        assert to_utc_ms(rnd.train_start_utc) <= to_utc_ms(s) < to_utc_ms(e) == to_utc_ms(rnd.train_end_utc)


def test_seal_guard_rejects_2025_01_01() -> None:
    cutoff = to_utc_ms("2025-01-01 00:00:00Z")
    assert_all_before_seal(np.array([cutoff - HOUR_MS], dtype=np.int64))
    with pytest.raises(RuntimeError):
        assert_all_before_seal(np.array([cutoff], dtype=np.int64))
    with pytest.raises(ValueError):
        assert_all_before_seal(np.empty(0, dtype=np.int64))


def test_bootstrap_protocol_frozen() -> None:
    assert BOOT_BLOCK_H == 14 * 24
    assert exam.BOOT_N == 2000
    assert exam.BOOT_SEED == 20261227
    assert exam.SHARPE_MIN == 1.75
    assert exam.P30_MAX == 0.05


# ---------------------------------------------------------------------------
# K1 v2 reproduction from the stored Phase 17 raw output (always available)
# ---------------------------------------------------------------------------


def test_k1v2_stitched_sharpe_from_phase17_raw_reproduces_reference() -> None:
    base = baseline_from_phase17_raw(RAW17)
    rep = baseline_report(base)
    assert abs(rep["stitched_1x_sharpe"] - K1V2_STITCHED_SHARPE_REF) <= 0.0001
    assert rep["within_tolerance_0p0001"] is True
    assert rep["stitched_1x_sharpe"] == pytest.approx(1.4880, abs=0.0001)
    assert rep["per_year"]["2022"]["n_hours"] == 8760
    assert rep["per_year"]["2023"]["n_hours"] == 8760
    assert rep["per_year"]["2024"]["n_hours"] == 8784
    assert rep["liquidations_1x"] == 0


# ---------------------------------------------------------------------------
# Gate 1: Sharpe >= 1.75 AND bootstrap lower bound > 0
# ---------------------------------------------------------------------------


def _stitched_target(target: float, seed: int, sd_hourly: float = 0.00256) -> np.ndarray:
    """Full-length (26304 h) stitched series at an exact annualized Sharpe."""
    return _target_sharpe(_series(0.0, 0.003, exam.STITCHED_HOURS, seed), target, sd_hourly=sd_hourly)


def test_gate1_pass_and_fail_synthetic() -> None:
    base_y = _yearly_with_sharpe({2022: 0.8, 2023: 2.1, 2024: 1.5}, seed0=21)
    base = stitched(base_y)
    # Passing candidate is PAIRED with the baseline (same market hours, plus a
    # steady hourly drift), exactly like a real exam run on the same panel.
    drift = 0.9 * 0.00256 / math.sqrt(8760.0)
    cand_paired = base + drift
    g_pass = gate1_sharpe_and_bootstrap(cand_paired, base, n_boot=200, boot_seed=BOOT_SEED)
    assert g_pass["passed"] is True
    assert g_pass["candidate_sharpe"] >= 1.75
    assert g_pass["ci90_lo"] > 0.0

    # Below the 1.75 floor even if it beats the baseline slightly.
    weak_y = _yearly_with_sharpe({2022: 1.2, 2023: 1.4, 2024: 1.3}, seed0=41)
    g_fail = gate1_sharpe_and_bootstrap(stitched(weak_y), base, n_boot=200, boot_seed=BOOT_SEED)
    assert g_fail["passed"] is False

    # Identical series: diff CI is exactly 0 -> lower bound is not > 0.
    g_same = gate1_sharpe_and_bootstrap(base, base, n_boot=200, boot_seed=BOOT_SEED)
    assert g_same["passed"] is False
    assert g_same["ci90_lo"] == 0.0


# ---------------------------------------------------------------------------
# Gate 2: max DD <= baseline AND monthly >= baseline
# ---------------------------------------------------------------------------


def test_gate2_pass_and_fail_synthetic() -> None:
    base = summarize_stitched(_series(0.0002, 0.003, exam.STITCHED_HOURS, 51))
    better = summarize_stitched(_series(0.0005, 0.002, exam.STITCHED_HOURS, 52))
    worse_dd = summarize_stitched(_series(0.0005, 0.006, exam.STITCHED_HOURS, 53))
    assert gate2_drawdown_and_monthly(better, base)["passed"] is True
    assert gate2_drawdown_and_monthly(worse_dd, base)["passed"] is False
    # Missing metric fails closed.
    assert gate2_drawdown_and_monthly({}, base)["passed"] is False
    assert gate2_drawdown_and_monthly(better, {})["passed"] is False
    # Shortened stitched series (t_hours != 26304) fails standalone too.
    short = summarize_stitched(_series(0.0005, 0.002, 8760, 52))
    assert gate2_drawdown_and_monthly(short, base)["passed"] is False


# ---------------------------------------------------------------------------
# Gate 3: >= 2/3 years and >= 2/3 seeds beat baseline
# ---------------------------------------------------------------------------


def test_gate3_pass_and_fail_synthetic() -> None:
    base_y = _yearly_with_sharpe({2022: 1.0, 2023: 1.0, 2024: 1.0}, seed0=61)
    good_mean = _yearly_with_sharpe({2022: 1.5, 2023: 1.5, 2024: 0.5}, seed0=71)
    seed_yearly = {s: _yearly_with_sharpe({2022: 1.5, 2023: 1.5, 2024: 0.5}, seed0=80 + s) for s in (11, 12, 13)}
    g_pass = gate3_years_and_seeds(good_mean, base_y, seed_yearly)
    assert g_pass["passed"] is True
    assert g_pass["years_passed"] == [2022, 2023]
    assert len(g_pass["seeds_passed"]) >= 2

    bad_mean = _yearly_with_sharpe({2022: 0.5, 2023: 0.5, 2024: 1.5}, seed0=91)
    bad_seeds = {s: _yearly_with_sharpe({2022: 0.5, 2023: 0.5, 2024: 1.5}, seed0=100 + s) for s in (11, 12, 13)}
    g_fail = gate3_years_and_seeds(bad_mean, base_y, bad_seeds)
    assert g_fail["passed"] is False


# ---------------------------------------------------------------------------
# Gate 4: 2x-cost Sharpe >, 0 liquidations, P30 < 5%
# ---------------------------------------------------------------------------


def test_gate4_pass_and_fail_synthetic() -> None:
    base2 = _stitched_target(1.0, 111)
    cand2_good = _stitched_target(1.6, 112)
    cand2_bad = _stitched_target(0.5, 113)
    calm = _stitched_target(2.0, 114, sd_hourly=0.0015)
    g_pass = gate4_cost_liquidation_p30(cand2_good, base2, calm, 0, n_mc_paths=300, mc_seed=7)
    assert g_pass["passed"] is True

    g_bad_cost = gate4_cost_liquidation_p30(cand2_bad, base2, calm, 0, n_mc_paths=300, mc_seed=7)
    assert g_bad_cost["passed"] is False

    g_liq = gate4_cost_liquidation_p30(cand2_good, base2, calm, 1, n_mc_paths=300, mc_seed=7)
    assert g_liq["passed"] is False

    # Wild series -> P30 must fail (or at least the gate must fail closed).
    wild = _series(0.0, 0.02, exam.STITCHED_HOURS, 115)
    g_wild = gate4_cost_liquidation_p30(cand2_good, base2, wild, 0, n_mc_paths=300, mc_seed=7)
    assert g_wild["passed"] is False
    assert g_wild["candidate_p30"] >= exam.P30_MAX

    # Fractional / bool liquidation counts must fail closed (never int()-truncated).
    assert gate4_cost_liquidation_p30(cand2_good, base2, calm, 0.5, n_mc_paths=100)["passed"] is False
    assert gate4_cost_liquidation_p30(cand2_good, base2, calm, True, n_mc_paths=100)["passed"] is False


# ---------------------------------------------------------------------------
# Gates 5-7
# ---------------------------------------------------------------------------


def test_gate5_pass_and_fail_synthetic() -> None:
    base = _stitched_target(1.2, 121)
    good = _stitched_target(1.8, 122)
    bad = _stitched_target(0.9, 123)
    assert gate5_ex_best_coin(good, base, "SOLUSDT")["passed"] is True
    assert gate5_ex_best_coin(bad, base, "SOLUSDT")["passed"] is False
    # Shortened series fails standalone even when its Sharpe beats the baseline.
    assert gate5_ex_best_coin(good[:8760], base[:8760], "SOLUSDT")["passed"] is False


def test_gate6_pass_and_fail_synthetic() -> None:
    lgbm = _stitched_target(1.3, 131)
    good = _stitched_target(1.9, 132)
    bad = _stitched_target(1.0, 133)
    assert gate6_beats_lightgbm(good, lgbm)["passed"] is True
    assert gate6_beats_lightgbm(bad, lgbm)["passed"] is False
    assert gate6_beats_lightgbm(good[:8760], lgbm[:8760])["passed"] is False


def test_gate7_pass_and_fail_synthetic() -> None:
    base = _stitched_target(1.2, 141)
    # Shuffled (no edge) must NOT beat baseline -> gate passes.
    shuffled_dead = _stitched_target(0.3, 142)
    assert gate7_shuffle_leakage_test(shuffled_dead, base)["passed"] is True
    # Shuffled still beats baseline -> leakage suspected -> gate fails.
    shuffled_alive = _stitched_target(2.0, 143)
    assert gate7_shuffle_leakage_test(shuffled_alive, base)["passed"] is False
    assert gate7_shuffle_leakage_test(shuffled_dead[:8760], base[:8760])["passed"] is False


# ---------------------------------------------------------------------------
# Full exam: K1 v2 vs itself must NOT pass; strong synthetic candidate passes
# ---------------------------------------------------------------------------


def _candidate_from_yearly(yearly: dict[int, float], seed0: int) -> CandidateSeries:
    per_seed = {s: _yearly_with_sharpe(yearly, seed0=seed0 + 10 * s) for s in (11, 12, 13)}
    seed_mean = {y: np.mean(np.vstack([per_seed[s][y] for s in sorted(per_seed)]), axis=0) for y in TEST_YEARS}
    return per_seed, seed_mean


def test_self_comparison_k1v2_vs_k1v2_fails() -> None:
    base = baseline_from_phase17_raw(RAW17)
    # Candidate = exact copy of the baseline (every seed identical).
    cand = CandidateSeries(
        seed_yearly={s: dict(base.yearly_1x) for s in (11, 12, 13)},
        yearly_cost2x_mean=dict(base.yearly_2x),
        ex_best_coin_yearly_mean=dict(base.yearly_1x),
        lightgbm_yearly_mean=dict(base.yearly_1x),
        shuffled_yearly_mean=dict(base.yearly_1x),
        liquidations=0,
        best_coin="SOLUSDT",
    )
    res = evaluate_exam(base, cand, n_boot=200, n_mc_paths=300)
    assert res["passed"] is False
    assert res["verdict"] == "KILL"
    assert res["gates"]["gate1_sharpe_ge_1p75_and_bootstrap_lo_gt_0"]["passed"] is False


def test_evaluate_exam_strong_synthetic_candidate_passes_all_gates() -> None:
    base_y = {2022: 0.8261, 2023: 2.1003, 2024: 1.4899}
    base_1x = _yearly_with_sharpe(base_y, seed0=201)
    base_2x = {y: _target_sharpe(base_1x[y], base_y[y] - 0.4) for y in TEST_YEARS}
    baseline = BaselineSeries(yearly_1x=base_1x, yearly_2x=base_2x, liquidations_1x=0)

    # Candidate seeds are paired drifts on the baseline (same hours), so the
    # paired bootstrap in gate 1 is tight, as in a real same-panel exam run.
    cand_targets = {2022: 2.3, 2023: 2.8, 2024: 2.5}
    per_seed: dict[int, dict[int, np.ndarray]] = {}
    for s in (11, 12, 13):
        per_seed[s] = {
            y: _target_sharpe(base_1x[y], cand_targets[y], sd_hourly=0.00256 * (0.95 + 0.02 * (s - 11)))
            for y in TEST_YEARS
        }
    seed_mean = {y: np.mean(np.vstack([per_seed[s][y] for s in sorted(per_seed)]), axis=0) for y in TEST_YEARS}
    cand_2x = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.3) for y in TEST_YEARS}
    ex_best = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.2) for y in TEST_YEARS}
    lgbm = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.6) for y in TEST_YEARS}
    shuffled = {y: _target_sharpe(seed_mean[y], 0.2) for y in TEST_YEARS}
    cand = CandidateSeries(
        seed_yearly=per_seed,
        yearly_cost2x_mean=cand_2x,
        ex_best_coin_yearly_mean=ex_best,
        lightgbm_yearly_mean=lgbm,
        shuffled_yearly_mean=shuffled,
        liquidations=0,
        best_coin="SOLUSDT",
    )
    res = evaluate_exam(baseline, cand, n_boot=200, n_mc_paths=500)
    for name, g in res["gates"].items():
        assert g["passed"] is True, f"{name} unexpectedly failed: {g}"
    assert res["passed"] is True
    assert res["verdict"] == "PASS"
    assert res["candidate_stitched"]["sharpe"] >= 1.75


def test_evaluate_exam_fails_closed_on_missing_cost2x_baseline() -> None:
    base = baseline_from_phase17_raw(RAW17)
    base.yearly_2x = {}
    cand = CandidateSeries(
        seed_yearly={s: dict(base.yearly_1x) for s in (11, 12, 13)},
        yearly_cost2x_mean=dict(base.yearly_1x),
        ex_best_coin_yearly_mean=dict(base.yearly_1x),
        lightgbm_yearly_mean=dict(base.yearly_1x),
        shuffled_yearly_mean=dict(base.yearly_1x),
        liquidations=0,
        best_coin="SOLUSDT",
    )
    res = evaluate_exam(base, cand, n_boot=100, n_mc_paths=100)
    assert res["gates"]["gate4_cost2x_and_no_liquidation_and_p30_lt_5pct"]["passed"] is False
    assert res["passed"] is False


# ---------------------------------------------------------------------------
# Fail-closed on PARTIAL non-finite input and on wrong seed set (auditor attacks)
# ---------------------------------------------------------------------------


def _strong_candidate_parts():
    """Strong synthetic candidate parts that pass all gates when clean."""
    base_y = {2022: 0.8261, 2023: 2.1003, 2024: 1.4899}
    base_1x = _yearly_with_sharpe(base_y, seed0=201)
    base_2x = {y: _target_sharpe(base_1x[y], base_y[y] - 0.4) for y in TEST_YEARS}
    baseline = BaselineSeries(yearly_1x=base_1x, yearly_2x=base_2x, liquidations_1x=0)
    cand_targets = {2022: 2.3, 2023: 2.8, 2024: 2.5}
    per_seed: dict[int, dict[int, np.ndarray]] = {}
    for s in (11, 12, 13):
        per_seed[s] = {
            y: _target_sharpe(base_1x[y], cand_targets[y], sd_hourly=0.00256 * (0.95 + 0.02 * (s - 11)))
            for y in TEST_YEARS
        }
    seed_mean = {y: np.mean(np.vstack([per_seed[s][y] for s in sorted(per_seed)]), axis=0) for y in TEST_YEARS}
    cand_2x = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.3) for y in TEST_YEARS}
    ex_best = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.2) for y in TEST_YEARS}
    lgbm = {y: _target_sharpe(seed_mean[y], cand_targets[y] - 0.6) for y in TEST_YEARS}
    shuffled = {y: _target_sharpe(seed_mean[y], 0.2) for y in TEST_YEARS}
    return baseline, per_seed, cand_2x, ex_best, lgbm, shuffled


def _corrupt_half_nan(yearly: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Auditor attack: half the hours NaN, drift added to the remaining half."""
    drift = 0.00256 / math.sqrt(8760.0)
    out: dict[int, np.ndarray] = {}
    for y, arr in yearly.items():
        a = np.array(arr, dtype=np.float64)
        a[::2] = np.nan
        a[1::2] += drift
        out[y] = a
    return out


def _candidate(seed_yearly, cand_2x, ex_best, lgbm, shuffled) -> CandidateSeries:
    return CandidateSeries(
        seed_yearly=seed_yearly,
        yearly_cost2x_mean=cand_2x,
        ex_best_coin_yearly_mean=ex_best,
        lightgbm_yearly_mean=lgbm,
        shuffled_yearly_mean=shuffled,
        liquidations=0,
        best_coin="SOLUSDT",
    )


def test_annualized_sharpe_partial_nan_is_nan() -> None:
    clean = _target_sharpe(_series(0.0, 0.003, 8760, 401), 1.5)
    assert annualized_sharpe(clean) == pytest.approx(1.5, abs=1e-9)
    partial = clean.copy()
    partial[::2] = np.nan
    partial[1::2] += 0.00256 / math.sqrt(8760.0)
    # Dropping NaNs would report ~2.47; fail-closed must report NaN.
    assert math.isnan(annualized_sharpe(partial))
    infed = clean.copy()
    infed[0] = np.inf
    assert math.isnan(annualized_sharpe(infed))


def test_summarize_stitched_partial_nan_is_nan() -> None:
    clean = _target_sharpe(_series(0.0, 0.003, 8760, 402), 1.5)
    partial = clean.copy()
    partial[::2] = np.nan
    s = summarize_stitched(partial)
    assert math.isnan(float(s["max_drawdown_pct"]))
    assert math.isnan(float(s["monthly_comp_return_pct"]))
    assert math.isnan(float(s["net_sharpe"]))


@pytest.mark.parametrize("corrupt_field", ["seed_yearly", "cost2x", "ex_best", "lgbm", "shuffled", "all"])
def test_partial_nan_candidate_fails_closed(corrupt_field: str) -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    if corrupt_field in ("seed_yearly", "all"):
        per_seed = {s: _corrupt_half_nan(per_seed[s]) for s in per_seed}
    if corrupt_field in ("cost2x", "all"):
        cand_2x = _corrupt_half_nan(cand_2x)
    if corrupt_field in ("ex_best", "all"):
        ex_best = _corrupt_half_nan(ex_best)
    if corrupt_field in ("lgbm", "all"):
        lgbm = _corrupt_half_nan(lgbm)
    if corrupt_field in ("shuffled", "all"):
        shuffled = _corrupt_half_nan(shuffled)
    res = evaluate_exam(baseline, _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    assert res["inputs_valid"] is False
    assert res["passed"] is False
    assert res["verdict"] == "KILL"


def test_single_nan_hour_fails_exam() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    seed_yearly = {s: {y: np.array(v, dtype=np.float64) for y, v in per_seed[s].items()} for s in per_seed}
    seed_yearly[11][2022][100] = np.nan
    res = evaluate_exam(baseline, _candidate(seed_yearly, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    assert res["passed"] is False
    assert res["verdict"] == "KILL"


def test_baseline_partial_nan_fails_exam() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    baseline.yearly_1x = _corrupt_half_nan(baseline.yearly_1x)
    res = evaluate_exam(baseline, _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    assert res["passed"] is False
    assert res["verdict"] == "KILL"


def test_gate3_rejects_two_seed_candidate() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    two_seed = {11: per_seed[11], 12: per_seed[12]}
    seeded_mean = {y: np.mean(np.vstack([two_seed[s][y] for s in sorted(two_seed)]), axis=0) for y in TEST_YEARS}
    g = gate3_years_and_seeds(seeded_mean, baseline.yearly_1x, two_seed)
    assert g["passed"] is False
    assert g["seeds_complete"] is False
    assert g["provided_seeds"] == [11, 12]
    res = evaluate_exam(baseline, _candidate(two_seed, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    assert res["passed"] is False
    assert res["verdict"] == "KILL"
    assert res["gates"]["gate3_years_and_seeds_majority"]["passed"] is False


def test_gate3_rejects_wrong_seed_labels_and_extra_seed() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    wrong_labels = {1: per_seed[11], 2: per_seed[12], 3: per_seed[13]}
    g = gate3_years_and_seeds(shuffled, baseline.yearly_1x, wrong_labels)
    assert g["passed"] is False
    four_seeds = dict(per_seed)
    four_seeds[14] = per_seed[11]
    res = evaluate_exam(baseline, _candidate(four_seeds, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    assert res["passed"] is False


def test_gates_fail_on_partial_nan_directly() -> None:
    base = _stitched_target(1.2, 501)
    good = _stitched_target(1.9, 502)
    bad = good.copy()
    bad[::2] = np.nan
    assert gate1_sharpe_and_bootstrap(bad, base, n_boot=50)["passed"] is False
    assert gate4_cost_liquidation_p30(bad, base, good, 0, n_mc_paths=100)["passed"] is False
    assert gate4_cost_liquidation_p30(good, base, bad, 0, n_mc_paths=100)["passed"] is False
    assert gate5_ex_best_coin(bad, base, "SOLUSDT")["passed"] is False
    assert gate6_beats_lightgbm(bad, base)["passed"] is False
    # A NaN-corrupted shuffle test is unverifiable -> must fail closed, not pass.
    assert gate7_shuffle_leakage_test(bad, base)["passed"] is False
    s = summarize_stitched(bad)
    assert gate2_drawdown_and_monthly(s, summarize_stitched(base))["passed"] is False


# ---------------------------------------------------------------------------
# Auditor round 2: missing/short seed years, extra 2025 key, short standalone
# gates, fractional liquidations -- all must be KILL, never an exception/PASS.
# ---------------------------------------------------------------------------


def _kill(res: dict) -> None:
    assert res["passed"] is False
    assert res["verdict"] == "KILL"
    assert res["inputs_valid"] is False


def test_missing_seed_year_is_kill_not_exception() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    for seed, year in ((12, 2023), (13, 2024), (11, 2022)):
        broken = {s: dict(v) for s, v in per_seed.items()}
        del broken[seed][year]
        # mean_over_seeds itself is strict...
        with pytest.raises(ValueError):
            mean_over_seeds(broken, year)
        # ...but evaluate_exam converts it to the KILL contract.
        res = evaluate_exam(baseline, _candidate(broken, cand_2x, ex_best, lgbm, shuffled), n_boot=50, n_mc_paths=100)
        _kill(res)
    # A wholly missing seed (11 deleted) likewise.
    broken = {12: per_seed[12], 13: per_seed[13]}
    res = evaluate_exam(baseline, _candidate(broken, cand_2x, ex_best, lgbm, shuffled), n_boot=50, n_mc_paths=100)
    _kill(res)


def test_short_seed_year_is_kill_not_exception() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    broken = {s: dict(v) for s, v in per_seed.items()}
    broken[12][2022] = broken[12][2022][:100]
    with pytest.raises(ValueError):
        mean_over_seeds(broken, 2022)
    res = evaluate_exam(baseline, _candidate(broken, cand_2x, ex_best, lgbm, shuffled), n_boot=50, n_mc_paths=100)
    _kill(res)


def test_extra_2025_key_is_kill_and_never_stitched() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    sealed = np.full(8760, 0.001, dtype=np.float64)
    # Auditor attack: 2025 series added to the candidate seeds only.
    ps = {s: dict(v) for s, v in per_seed.items()}
    for s in ps:
        ps[s][2025] = sealed
    res = evaluate_exam(baseline, _candidate(ps, cand_2x, ex_best, lgbm, shuffled), n_boot=100, n_mc_paths=200)
    _kill(res)
    # stitched() itself must never concatenate a sealed year.
    yearly = {2022: np.full(8760, 0.001), 2023: np.full(8760, 0.001), 2024: np.full(8784, 0.001), 2025: sealed}
    assert len(stitched(yearly)) == exam.STITCHED_HOURS
    # Extra 2025 in any other yearly mapping (baseline / cost2x / ex-best /
    # lightgbm / shuffled) is likewise invalid.
    for field in ("baseline_1x", "baseline_2x", "cost2x", "ex_best", "lgbm", "shuffled"):
        base2 = BaselineSeries(yearly_1x=dict(baseline.yearly_1x), yearly_2x=dict(baseline.yearly_2x))
        c2, eb, lg, sh = dict(cand_2x), dict(ex_best), dict(lgbm), dict(shuffled)
        if field == "baseline_1x":
            base2.yearly_1x[2025] = sealed
        elif field == "baseline_2x":
            base2.yearly_2x[2025] = sealed
        elif field == "cost2x":
            c2[2025] = sealed
        elif field == "ex_best":
            eb[2025] = sealed
        elif field == "lgbm":
            lg[2025] = sealed
        else:
            sh[2025] = sealed
        res2 = evaluate_exam(base2, _candidate(per_seed, c2, eb, lg, sh), n_boot=50, n_mc_paths=100)
        _kill(res2)


def test_shortened_series_fails_every_gate_standalone() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    short_mean = {y: per_seed[11][y][:500] for y in TEST_YEARS}
    short_base = {y: baseline.yearly_1x[y][:500] for y in TEST_YEARS}
    short_seeds = {s: {y: per_seed[s][y][:500] for y in TEST_YEARS} for s in per_seed}
    g3 = gate3_years_and_seeds(short_mean, short_base, short_seeds)
    assert g3["passed"] is False
    assert g3["seeds_complete"] is False
    cand_short = stitched(short_mean)
    base_short = stitched(short_base)
    assert gate1_sharpe_and_bootstrap(cand_short, base_short, n_boot=50)["passed"] is False
    assert gate4_cost_liquidation_p30(cand_short, base_short, cand_short, 0, n_mc_paths=50)["passed"] is False
    assert gate5_ex_best_coin(cand_short, base_short, "X")["passed"] is False
    assert gate6_beats_lightgbm(cand_short, base_short)["passed"] is False
    assert gate7_shuffle_leakage_test(cand_short, base_short)["passed"] is False
    assert gate2_drawdown_and_monthly(summarize_stitched(cand_short), summarize_stitched(base_short))["passed"] is False


def test_fractional_liquidations_is_kill() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    for liq in (0.5, 2.9, True, "0"):
        cand = _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled)
        cand.liquidations = liq  # type: ignore[assignment]
        res = evaluate_exam(baseline, cand, n_boot=50, n_mc_paths=100)
        assert res["passed"] is False
        assert res["verdict"] == "KILL"
        assert res["gates"]["gate4_cost2x_and_no_liquidation_and_p30_lt_5pct"]["passed"] is False


# ---------------------------------------------------------------------------
# Auditor round 3: type-broken inputs (None / str / non-mapping / 2-D / mixed
# keys) must produce the KILL contract, never an exception. "evaluate_exam
# never raises" only holds once the guarded stitch calls cover these paths.
# ---------------------------------------------------------------------------


def _expect_kill_contract(res: dict) -> None:
    assert res["passed"] is False
    assert res["verdict"] == "KILL"
    assert res["verdict_tr"] == "KILL"
    assert res["inputs_valid"] is False
    assert set(res["gates"].keys()) == set(exam.GATE_NAMES)
    assert len(res["gates"]) == 7
    assert res["input_errors"], "a KILL record must say why it failed closed"


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("seed_yearly", None),
        ("seed_yearly", [1, 2, 3]),
        ("seed_yearly", "oops"),
        ("seed_yearly", {11: None, 12: None, 13: None}),
        ("seed_yearly", {11: "oops", 12: "oops", 13: "oops"}),
        ("seed_yearly", {11: {}, 12: {}, 13: {}}),
        ("cost2x", None),
        ("cost2x", "oops"),
        ("cost2x", {2022: None, 2023: None, 2024: None}),
        ("ex_best", None),
        ("ex_best", "oops"),
        ("ex_best", {2022: None, 2023: None, 2024: None}),
        ("ex_best", {2022: "abc", 2023: "abc", 2024: "abc"}),
        ("lgbm", None),
        ("lgbm", {2022: None, 2023: None, 2024: None}),
        ("shuffled", None),
        ("shuffled", {2022: "abc", 2023: "abc", 2024: "abc"}),
        ("shuffled", {2022: [None], 2023: [None], 2024: [None]}),
        ("liq", None),
        ("liq", "0"),
        ("liq", np.bool_(False)),
        ("liq", np.float64(0.0)),
    ],
)
def test_type_broken_candidate_is_kill_not_exception(field: str, bad_value: object) -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    parts = {
        "seed_yearly": per_seed,
        "cost2x": cand_2x,
        "ex_best": ex_best,
        "lgbm": lgbm,
        "shuffled": shuffled,
    }
    if field == "liq":
        cand = _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled)
        cand.liquidations = bad_value  # type: ignore[assignment]
    else:
        parts[field] = bad_value
        cand = _candidate(parts["seed_yearly"], parts["cost2x"], parts["ex_best"], parts["lgbm"], parts["shuffled"])
    res = evaluate_exam(baseline, cand, n_boot=20, n_mc_paths=20)
    _expect_kill_contract(res)


@pytest.mark.parametrize("bad", [None, "abc", np.zeros((8760, 1)), [1.0, 2.0], 5.0, {"x": 1.0}])
def test_type_broken_seed_year_value_is_kill_not_exception(bad: object) -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    broken = {s: dict(v) for s, v in per_seed.items()}
    broken[12][2023] = bad  # type: ignore[assignment]
    res = evaluate_exam(baseline, _candidate(broken, cand_2x, ex_best, lgbm, shuffled), n_boot=20, n_mc_paths=20)
    _expect_kill_contract(res)


def test_mixed_type_extra_keys_are_kill_not_exception() -> None:
    """A mapping with both None and 2025 extra keys used to crash sorted(extra)."""
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    extra = np.zeros(5, dtype=np.float64)
    for field in ("cost2x", "ex_best", "lgbm", "shuffled"):
        m = dict({"cost2x": cand_2x, "ex_best": ex_best, "lgbm": lgbm, "shuffled": shuffled}[field])
        m[None] = extra
        m[2025] = extra
        parts = {"cost2x": cand_2x, "ex_best": ex_best, "lgbm": lgbm, "shuffled": shuffled}
        parts[field] = m
        res = evaluate_exam(
            baseline,
            _candidate(per_seed, parts["cost2x"], parts["ex_best"], parts["lgbm"], parts["shuffled"]),
            n_boot=20,
            n_mc_paths=20,
        )
        _expect_kill_contract(res)
    mixed = {s: dict(v) for s, v in per_seed.items()}
    mixed[None] = dict(per_seed[11])  # mixed-type seed keys
    res = evaluate_exam(baseline, _candidate(mixed, cand_2x, ex_best, lgbm, shuffled), n_boot=20, n_mc_paths=20)
    _expect_kill_contract(res)


def test_broken_baseline_is_kill_not_exception() -> None:
    _, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    cand = _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled)
    for base in (
        None,
        BaselineSeries(yearly_1x=None, yearly_2x=None),
        BaselineSeries(yearly_1x=[1, 2, 3], yearly_2x="oops"),
        BaselineSeries(yearly_1x={2022: None, 2023: None, 2024: None}, yearly_2x={2022: "x", 2023: "x", 2024: "x"}),
    ):
        res = evaluate_exam(base, cand, n_boot=20, n_mc_paths=20)  # type: ignore[arg-type]
        _expect_kill_contract(res)


def test_evaluate_exam_never_raises_on_missing_objects() -> None:
    res = evaluate_exam(None, None, n_boot=20, n_mc_paths=20)  # type: ignore[arg-type]
    _expect_kill_contract(res)
    assert all(g["passed"] is False for g in res["gates"].values())


def test_validate_exam_inputs_never_raises_on_type_broken_objects() -> None:
    ok, errs = exam._validate_exam_inputs(None, None)
    assert ok is False and errs
    ok, errs = exam._validate_exam_inputs(
        BaselineSeries(yearly_1x=None, yearly_2x=None),
        CandidateSeries(
            seed_yearly=None,  # type: ignore[arg-type]
            yearly_cost2x_mean=None,  # type: ignore[arg-type]
            ex_best_coin_yearly_mean=None,  # type: ignore[arg-type]
            lightgbm_yearly_mean=None,  # type: ignore[arg-type]
            shuffled_yearly_mean=None,  # type: ignore[arg-type]
            liquidations=None,  # type: ignore[arg-type]
            best_coin=None,  # type: ignore[arg-type]
        ),
    )
    assert ok is False
    assert len(errs) >= 7


@pytest.mark.parametrize(
    "bad_yearly",
    [None, "abc", [1, 2, 3], {2022: None}, {2022: "abc"}, {2022: np.zeros((8760, 1))}, {2022: [1.0, [2.0]]}],
)
def test_stitched_raises_valueerror_on_unsafe_input(bad_yearly: object) -> None:
    with pytest.raises(ValueError):
        stitched(bad_yearly)
    # Valid subset still stitches (missing years are caught by the gates' length check).
    assert len(stitched({2022: np.zeros(3)})) == 3


def test_mean_over_seeds_raises_valueerror_on_type_broken_input() -> None:
    _, per_seed, *_ = _strong_candidate_parts()
    with pytest.raises(ValueError):
        mean_over_seeds(None, 2022)
    with pytest.raises(ValueError):
        mean_over_seeds([1, 2, 3], 2022)
    with pytest.raises(ValueError):
        mean_over_seeds({11: None, 12: None, 13: None}, 2022)
    for bad in (None, "abc", np.zeros((8760, 1)), 5.0):
        broken = {s: dict(v) for s, v in per_seed.items()}
        broken[11][2022] = bad  # type: ignore[assignment]
        with pytest.raises(ValueError):
            mean_over_seeds(broken, 2022)


def test_gates_fail_not_raise_on_type_broken_inputs() -> None:
    assert math.isnan(annualized_sharpe(None))
    assert math.isnan(annualized_sharpe("abc"))
    assert math.isnan(annualized_sharpe([1.0, [2.0]]))
    assert math.isnan(annualized_sharpe(np.zeros((10, 1))))
    s = summarize_stitched(None)
    assert math.isnan(float(s["net_sharpe"]))
    s2 = summarize_stitched("abc")
    assert math.isnan(float(s2["max_drawdown_pct"]))
    assert gate1_sharpe_and_bootstrap(None, None, n_boot=10)["passed"] is False
    assert gate2_drawdown_and_monthly(None, None)["passed"] is False
    assert gate3_years_and_seeds(None, None, None)["passed"] is False
    assert gate3_years_and_seeds({2022: None, 2023: None, 2024: None}, {2022: "x", 2023: "x", 2024: "x"}, {None: "x"})["passed"] is False
    assert gate4_cost_liquidation_p30(None, None, None, 0, n_mc_paths=10)["passed"] is False
    assert gate5_ex_best_coin(None, None, "X")["passed"] is False
    assert gate6_beats_lightgbm("abc", None)["passed"] is False
    assert gate7_shuffle_leakage_test(None, "abc")["passed"] is False


def test_gate4_accepts_numpy_integer_zero_and_rejects_numpy_bool() -> None:
    base2 = _stitched_target(1.0, 611)
    cand2 = _stitched_target(1.6, 612)
    calm = _stitched_target(2.0, 613, sd_hourly=0.0015)
    assert gate4_cost_liquidation_p30(cand2, base2, calm, np.int64(0), n_mc_paths=200, mc_seed=7)["passed"] is True
    for bad in (np.bool_(False), np.float64(0.0), np.int64(1)):
        assert gate4_cost_liquidation_p30(cand2, base2, calm, bad, n_mc_paths=200, mc_seed=7)["passed"] is False


def test_exam_passes_with_numpy_integer_zero_liquidations() -> None:
    baseline, per_seed, cand_2x, ex_best, lgbm, shuffled = _strong_candidate_parts()
    cand = _candidate(per_seed, cand_2x, ex_best, lgbm, shuffled)
    cand.liquidations = np.int64(0)  # type: ignore[assignment]
    res = evaluate_exam(baseline, cand, n_boot=200, n_mc_paths=500)
    assert res["inputs_valid"] is True
    assert res["passed"] is True
    assert res["verdict"] == "PASS"


def test_evaluate_exam_outer_catch_and_run_gate_return_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("inner explosion")

    monkeypatch.setattr(exam, "_evaluate_exam", boom)
    res = evaluate_exam(None, None, n_boot=10, n_mc_paths=10)  # type: ignore[arg-type]
    assert res["passed"] is False
    assert res["verdict"] == "KILL"
    assert set(res["gates"].keys()) == set(exam.GATE_NAMES)
    assert all(g["passed"] is False for g in res["gates"].values())
    assert "inner explosion" in res["input_errors"][-1]

    def gate_boom(*_a: object, **_k: object) -> None:
        raise ValueError("gate exploded")

    g = exam._run_gate(gate_boom)
    assert g["passed"] is False
    assert "gate exploded" in g["error"]


def test_preregistration_draft_exists_and_is_unlocked() -> None:
    draft = REPO / "research" / "phase18" / "preregistration_draft.md"
    assert draft.exists()
    text = draft.read_text(encoding="utf-8")
    for needle in ("1,75", "14 gunluk", "7 gun", "KILL", "2025-01-01"):
        assert needle in text
    # Lock file must NOT be fabricated by the agent; the owner creates it.
    lock = REPO / "research" / "phase18" / "preregistration_draft.sha256"
    assert not lock.exists()


def test_annualized_sharpe_nan_on_degenerate_series() -> None:
    assert math.isnan(annualized_sharpe(np.zeros(100)))
    assert math.isnan(annualized_sharpe(np.full(100, np.nan)))
    assert annualized_sharpe(_target_sharpe(_series(0.0, 0.003, 8760, 401), 1.5)) == pytest.approx(1.5, abs=1e-9)


# Real K1 v2 reproduction on panel_v3 (only when the panel is in this checkout).
# Takes ~2 min (panel load + 6 backtest years); run explicitly with -m slow or by node id.


def test_k1v2_reproduction_on_panel_v3() -> None:
    if not (V3_PANEL_DIR / "hourly_panel.parquet").exists():
        pytest.skip("data/panel_v3/hourly_panel.parquet is not in this checkout")
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel(V3_PANEL_DIR, split_version="v3")
    # Seal: the loaded panel must never reach 2025-01-01.
    assert int(panel.ts_ms.max()) < to_utc_ms("2025-01-01 00:00:00Z")
    rep = baseline_report(exam.run_k1v2_baseline(panel))
    assert abs(rep["stitched_1x_sharpe"] - K1V2_STITCHED_SHARPE_REF) <= 0.0001
    assert rep["within_tolerance_0p0001"] is True
