"""Phase 18 exam harness (DESIGN.md section 6): rounds, bootstrap and acceptance gates.

Frozen protocol pieces (see research/phase18/preregistration_draft.md):
- 3 expanding rounds with a 7-day gap: train <= Dec 24, test = next calendar year.
- Inner hyperparameter selection uses only the last 6 months of each training window.
- Baseline is the frozen K1 v2 2x preset on panel_v3 (split_version="v3"), 10,000 USDT,
  top30_pit. Test years start from fresh cash; the stitched series is the concatenation
  of the three years' hourly net returns (Phase 17 walk-forward definition).
- Candidate primary series per year is the elementwise mean over the 3 seeds
  (DESIGN section 5: "Uc seed'in ortalamasi kullanilir").
- Paired 14-day block bootstrap (B=2000, seed=20261227), 90% CI for the Sharpe diff.
- P30 from the engine Monte Carlo (10,000 paths, seed=20260603) on the stitched series.

A gate with a missing or non-finite input FAILS (fail-closed): a single NaN/inf anywhere
in a required series fails the gate -- non-finite hours are never dropped and never
converted to 0. Series must also have exactly the expected hourly length per test year,
the candidate seed set must be exactly MODEL_SEEDS (11, 12, 13), and every yearly
mapping's key set must be exactly TEST_YEARS (2022, 2023, 2024): an unexpected key
(including 2025) or a missing year/seed makes the inputs invalid. The stitched gates
(1, 4, 5, 6, 7) and gate 2 (via summary ``t_hours``) likewise require the exact full
stitched length (26304 h), so a shortened series passes no gate standalone.
``mean_over_seeds`` raises ``ValueError`` on a missing/short/non-finite seed year, but
``evaluate_exam`` converts every such input error into ``inputs_valid=False`` and a
KILL verdict instead of propagating an exception. That includes type-broken fields
(``None`` / non-mapping / non-numeric values, ragged lists, 0-d or 2-D arrays,
mixed-type keys): ``stitched`` and ``mean_over_seeds`` raise ``ValueError`` (never
TypeError/AttributeError/IndexError), ``_validate_exam_inputs`` never raises, every
stitch call inside the exam is guarded, each gate is called through ``_run_gate``
(a gate that raises counts as failed), and ``evaluate_exam`` wraps the whole
evaluation in a last-resort ``try/except Exception`` that returns an all-gates-FAIL
KILL record. The overall verdict
is PASS ("GECTI") only when all seven gates pass and every input validates; otherwise
KILL. In particular a candidate identical to the baseline cannot pass (Sharpe 1.4880
< 1.75 and bootstrap lower bound 0).

This module is research code only: no orders, no keys, nothing dated >= 2025-01-01.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
from trade.data.splits import HOUR_MS, to_utc_ms
from trade.engine.metrics import mc_dd30_12m

# Reuse the exact Phase 17 implementations so the bootstrap/stitching definitions
# cannot drift from the run that produced the frozen 1.4880 reference.
from research.phase17.v3_engine import paired_block_bootstrap_sharpe_diff, summarize_hourly_series

BASELINE_PRESET: str = "k1v2_adaptive_carry_2x"
ACCOUNT_USDT: float = 10_000.0
UNIVERSE: str = "top30_pit"

#: Frozen Phase 17 stitched K1 v2 2x Sharpe (2022-2024, cost_mult=1.0) to reproduce.
K1V2_STITCHED_SHARPE_REF: float = 1.4880458191662016
K1V2_SHARPE_TOL: float = 0.0001

BOOT_BLOCK_H: int = 14 * 24
BOOT_N: int = 2000
BOOT_SEED: int = 20261227
MC_N_PATHS: int = 10_000
MC_SEED: int = 20260603

SHARPE_MIN: float = 1.75
P30_MAX: float = 0.05
YEARS_TO_BEAT: int = 2
SEEDS_TO_BEAT: int = 2
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)  # draft; frozen only when the owner locks the preregistration

SEALED_CUTOFF_MS: int = to_utc_ms("2025-01-01 00:00:00Z")


@dataclass(frozen=True)
class ExamRound:
    """One walk-forward round: expanding train window, 7-day gap, one test year."""

    index: int
    test_year: int
    train_start_utc: str
    train_end_utc: str  # inclusive last train hour (Dec 24, 23:00)
    test_start_utc: str
    test_end_utc: str


ROUNDS: tuple[ExamRound, ...] = (
    ExamRound(1, 2022, "2020-07-01 00:00:00Z", "2021-12-24 23:00:00Z", "2022-01-01 00:00:00Z", "2022-12-31 23:00:00Z"),
    ExamRound(2, 2023, "2020-07-01 00:00:00Z", "2022-12-24 23:00:00Z", "2023-01-01 00:00:00Z", "2023-12-31 23:00:00Z"),
    ExamRound(3, 2024, "2020-07-01 00:00:00Z", "2023-12-24 23:00:00Z", "2024-01-01 00:00:00Z", "2024-12-31 23:00:00Z"),
)

TEST_YEARS: tuple[int, ...] = tuple(r.test_year for r in ROUNDS)
GAP_DAYS: int = 7


def gap_hours(rnd: ExamRound) -> int:
    """Hours strictly between the last train hour and the test start (must be 7*24)."""
    return (to_utc_ms(rnd.test_start_utc) - to_utc_ms(rnd.train_end_utc)) // HOUR_MS - 1


def inner_validation_window(rnd: ExamRound) -> tuple[str, str]:
    """Last 6 calendar months of the training window, [start 00:00, train_end].

    Train end is Dec 24 23:00, so validation starts Jun 25 00:00
    (train_end minus 6 months, plus one hour, rounded to the next midnight).
    """
    import datetime as _dt

    end_ms = to_utc_ms(rnd.train_end_utc)
    end = _dt.datetime.fromtimestamp(end_ms / 1000, tz=_dt.timezone.utc)
    year, month = end.year, end.month - 6
    while month <= 0:
        month += 12
        year -= 1
    start = _dt.datetime(year, month, end.day, tzinfo=_dt.timezone.utc) + _dt.timedelta(days=1)
    fmt = "%Y-%m-%d %H:%M:%SZ"
    s = start.strftime(fmt)
    # The validation window must lie strictly inside training and before the seal.
    assert to_utc_ms(s) <= end_ms - HOUR_MS, "inner validation window escaped the training window"
    assert to_utc_ms(s) < SEALED_CUTOFF_MS
    return s, end.strftime(fmt)


def assert_all_before_seal(ts_ms: np.ndarray, context: str = "phase18.exam") -> None:
    """Fail closed if any timestamp is >= 2025-01-01 (the sealed Final slice)."""
    arr = np.asarray(ts_ms, dtype=np.int64)
    if arr.size == 0:
        raise ValueError(f"Empty timestamps passed to assert_all_before_seal ({context}).")
    if int(arr.max()) >= SEALED_CUTOFF_MS:
        raise RuntimeError(f"Sealed data reached in {context}: max ts >= 2025-01-01 00:00:00Z.")


def annualized_sharpe(hourly_r: Any) -> float:
    """Annualized Sharpe, fail-closed: any non-finite hour yields NaN.

    Non-finite values are never silently dropped (which would let a series with
    half its hours NaN and drift on the rest report a fabricated Sharpe), and
    never converted to 0. A series with < 2 finite hours also yields NaN, and
    any input that cannot be read as a 1-D numeric array (None, text, ragged
    lists, 2-D arrays) yields NaN instead of raising.
    """
    try:
        r = np.asarray(hourly_r, dtype=np.float64)
    except (TypeError, ValueError):
        return float("nan")
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return float("nan")
    return float(np.mean(r) / sd * math.sqrt(8760.0))


#: Expected hourly counts per test year (test years are full calendar years).
HOURS_PER_YEAR: dict[int, int] = {2022: 8760, 2023: 8760, 2024: 8784}

#: Exact stitched length (8760 + 8760 + 8784); stitched gates require it standalone.
STITCHED_HOURS: int = sum(HOURS_PER_YEAR[y] for y in TEST_YEARS)


def _all_finite(x: Any) -> bool:
    return bool(np.all(np.isfinite(np.asarray(x, dtype=np.float64))))


def _sorted_keys(mapping: Any) -> list[Any]:
    """Keys of a mapping in a total order that never raises for mixed key types."""
    try:
        keys = list(mapping.keys())
    except AttributeError:
        return []
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=lambda k: (type(k).__name__, repr(k)))


def _valid_series(x: Any, expected_len: int | None) -> bool:
    """Fail-closed series check: non-empty, all finite, exact expected length.

    ``expected_len=None`` means any non-empty all-finite length is accepted
    (used by the standalone synthetic gates, which are length-agnostic).
    """
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    if arr.ndim != 1 or arr.size == 0:
        return False
    if expected_len is not None and arr.size != int(expected_len):
        return False
    return bool(np.all(np.isfinite(arr)))


def stitched(yearly: Any) -> np.ndarray:
    """Concatenate the TEST_YEARS hourly returns in calendar order (Phase 17 definition).

    Only the frozen test years (2022, 2023, 2024) are included, in that order;
    any unexpected key (e.g. 2025, sealed data) is never concatenated. A missing
    year yields a shorter series, which the stitched gates reject on length.
    Unsafe input (not a mapping, or a year value that is not a 1-D numeric
    series) raises ``ValueError`` -- never TypeError/AttributeError -- so callers
    fail closed; ``evaluate_exam`` catches it into the KILL contract.
    """
    if not isinstance(yearly, dict):
        raise ValueError(
            f"stitched() expects a mapping of year -> series, got {type(yearly).__name__}"
        )
    parts: list[np.ndarray] = []
    for y in TEST_YEARS:
        if y not in yearly:
            continue
        try:
            arr = np.asarray(yearly[y], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"stitched(): year {y} is not a numeric series ({type(exc).__name__}: {exc})"
            ) from exc
        if arr.ndim != 1:
            raise ValueError(f"stitched(): year {y} must be a 1-D series, got shape {arr.shape}")
        parts.append(arr)
    if not parts:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(parts)


def mean_over_seeds(seed_yearly: Any, year: int) -> np.ndarray:
    """Elementwise mean of the seed series for one year (the candidate primary series).

    Strict/fail-loud: raises ``ValueError`` if ``seed_yearly`` is not a mapping,
    the seed set is not exactly MODEL_SEEDS, any seed entry is not a mapping or
    is missing ``year``, the series cannot be read as a numeric 1-D array,
    lengths are not exactly HOURS_PER_YEAR[year], or any value is non-finite.
    ``evaluate_exam`` catches this error and converts it to inputs_valid=False
    plus a KILL verdict (it never propagates out of the exam).
    """
    if not isinstance(seed_yearly, dict):
        raise ValueError(
            f"seed_yearly must be a mapping of seed -> yearly series, got {type(seed_yearly).__name__}"
        )
    if set(seed_yearly.keys()) != set(MODEL_SEEDS):
        raise ValueError(
            f"candidate seeds {_sorted_keys(seed_yearly)} != MODEL_SEEDS {sorted(MODEL_SEEDS)}"
        )
    if year not in HOURS_PER_YEAR:
        raise ValueError(f"unexpected year {year!r}; expected one of {sorted(HOURS_PER_YEAR)}")
    arrs: list[np.ndarray] = []
    for s in MODEL_SEEDS:
        yearly = seed_yearly.get(s)
        if not isinstance(yearly, dict):
            raise ValueError(
                f"candidate seed {s} yearly series is not a mapping (got {type(yearly).__name__})"
            )
        if year not in yearly:
            raise ValueError(f"candidate seed {s} missing year {year}")
        try:
            arr = np.asarray(yearly[year], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"candidate seed {s} year {year} is not a numeric series ({type(exc).__name__}: {exc})"
            ) from exc
        if arr.ndim != 1 or arr.size != HOURS_PER_YEAR[year]:
            raise ValueError(
                f"candidate seed {s} year {year} shape {arr.shape} != ({HOURS_PER_YEAR[year]},)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"candidate seed {s} year {year} contains non-finite values")
        arrs.append(arr)
    return np.mean(np.vstack(arrs), axis=0)


def summarize_stitched(hourly_r: Any) -> dict[str, Any]:
    """Stitched metrics without Monte Carlo (Sharpe, max DD, monthly compound return).

    Fail-closed: a series containing any non-finite hour yields NaN metrics
    (never silently NaN->0, which would fabricate a passing drawdown/return),
    and an input that cannot be read as a 1-D numeric array yields NaN metrics
    instead of raising.
    """
    nan_metrics = {
        "net_sharpe": float("nan"),
        "gross_sharpe": float("nan"),
        "max_drawdown_pct": float("nan"),
        "monthly_comp_return_pct": float("nan"),
        "ann_log_growth": float("nan"),
        "p_dd30_12m": float("nan"),
    }
    try:
        r = np.asarray(hourly_r, dtype=np.float64)
    except (TypeError, ValueError):
        return nan_metrics
    if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
        return nan_metrics
    return summarize_hourly_series(r, skip_mc=True)


def _is_exact_zero_count(value: Any) -> bool:
    """True only for an exact integer zero count.

    Python ``int`` and numpy integer scalars (``np.int64(0)``) are accepted;
    bools (``True``/``False``/``np.bool_``), floats (``0.5``/``0.0``) and
    strings are rejected -- a count is never truncated with ``int()``.
    """
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return int(value) == 0
    return False


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


@dataclass
class BaselineSeries:
    """K1 v2 2x reference: per-year hourly net returns at cost 1x and at cost 2x."""

    yearly_1x: dict[int, np.ndarray]
    yearly_2x: dict[int, np.ndarray] = field(default_factory=dict)
    liquidations_1x: int = 0


@dataclass
class CandidateSeries:
    """Candidate outputs the exam consumes (all series are hourly net returns)."""

    seed_yearly: dict[int, dict[int, np.ndarray]]  # seed -> year -> hourly (cost 1x)
    yearly_cost2x_mean: dict[int, np.ndarray]  # year -> seed-mean hourly at 2x cost
    ex_best_coin_yearly_mean: dict[int, np.ndarray]
    lightgbm_yearly_mean: dict[int, np.ndarray]
    shuffled_yearly_mean: dict[int, np.ndarray]
    liquidations: int = 0
    best_coin: str = ""


def _gate_result(passed: bool, **detail: Any) -> dict[str, Any]:
    return {"passed": bool(passed), **detail}


def gate1_sharpe_and_bootstrap(
    cand_hourly: np.ndarray,
    base_hourly: np.ndarray,
    *,
    n_boot: int = BOOT_N,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Gate 1: candidate Sharpe >= 1.75 AND paired-bootstrap 90% CI lower bound > 0.

    Fail-closed standalone: both series must be exactly STITCHED_HOURS long.
    """
    cand_sr = annualized_sharpe(cand_hourly)
    base_sr = annualized_sharpe(base_hourly)
    ok = _finite(cand_sr) and cand_sr >= SHARPE_MIN
    detail: dict[str, Any] = {"candidate_sharpe": cand_sr, "baseline_sharpe": base_sr, "sharpe_min": SHARPE_MIN}
    if (
        _valid_series(cand_hourly, STITCHED_HOURS)
        and _valid_series(base_hourly, STITCHED_HOURS)
        and len(cand_hourly) == len(base_hourly)
        and len(cand_hourly) > BOOT_BLOCK_H
    ):
        boot = paired_block_bootstrap_sharpe_diff(
            cand_hourly, base_hourly, block_len_h=BOOT_BLOCK_H, n_boot=n_boot, seed=boot_seed
        )
        detail.update({"bootstrap_obs_diff": boot["obs_diff"], "ci90_lo": boot["ci90_lo"], "ci90_hi": boot["ci90_hi"]})
        ok = ok and _finite(boot["ci90_lo"]) and float(boot["ci90_lo"]) > 0.0
    else:
        detail["bootstrap"] = "not_run_insufficient_or_mismatched_series"
        ok = False
    detail["bootstrap_n"] = int(n_boot)
    detail["bootstrap_seed"] = int(boot_seed)
    detail["block_days"] = BOOT_BLOCK_H // 24
    return _gate_result(ok, **detail)


def gate2_drawdown_and_monthly(cand_summary: Any, base_summary: Any) -> dict[str, Any]:
    """Gate 2: candidate max DD <= baseline max DD AND candidate monthly return >= baseline.

    Fail-closed even if a caller bypasses ``summarize_stitched``: any non-finite
    metric (e.g. from a Phase 17-style NaN->0 conversion) fails the gate, and a
    non-mapping summary is treated as an empty one (fails, never raises).
    """
    cand_summary = cand_summary if isinstance(cand_summary, dict) else {}
    base_summary = base_summary if isinstance(base_summary, dict) else {}
    c_dd, b_dd = cand_summary.get("max_drawdown_pct"), base_summary.get("max_drawdown_pct")
    c_mo, b_mo = cand_summary.get("monthly_comp_return_pct"), base_summary.get("monthly_comp_return_pct")
    # Fail-closed on length too: a shortened stitched series (whose summary
    # ``t_hours`` differs from the exact 26304 h) must not pass standalone.
    c_len, b_len = cand_summary.get("t_hours"), base_summary.get("t_hours")
    length_ok = c_len == STITCHED_HOURS and b_len == STITCHED_HOURS
    ok = (
        length_ok
        and _finite(c_dd) and _finite(b_dd) and float(c_dd) <= float(b_dd)
        and _finite(c_mo) and _finite(b_mo) and float(c_mo) >= float(b_mo)
    )
    return _gate_result(
        ok,
        candidate_max_dd_pct=c_dd,
        baseline_max_dd_pct=b_dd,
        candidate_monthly_comp_pct=c_mo,
        baseline_monthly_comp_pct=b_mo,
        candidate_t_hours=c_len,
        baseline_t_hours=b_len,
        expected_t_hours=STITCHED_HOURS,
    )


def _safe_year_sharpe(yearly: Any, year: int) -> float:
    """Sharpe of one year's series from a yearly mapping, or NaN if unusable (never raises)."""
    try:
        if not isinstance(yearly, dict) or year not in yearly:
            return float("nan")
        return annualized_sharpe(yearly[year])
    except Exception:
        return float("nan")


def _safe_stitched_sharpe(yearly: Any) -> float:
    """Stitched Sharpe of a yearly mapping, or NaN if it cannot be stitched (never raises)."""
    try:
        return annualized_sharpe(stitched(yearly))
    except Exception:
        return float("nan")


def _safe_stitched_len(yearly: Any) -> int:
    """Length of the stitched series, or -1 if the mapping cannot be stitched (never raises)."""
    try:
        return int(len(stitched(yearly)))
    except Exception:
        return -1


def _display_key(key: Any) -> Any:
    """Keys kept as-is when they are plain ints (not bools), shown by repr otherwise."""
    return key if isinstance(key, int) and not isinstance(key, bool) else repr(key)


def gate3_years_and_seeds(
    cand_yearly_mean: Any,
    base_yearly: Any,
    cand_seed_yearly: Any,
) -> dict[str, Any]:
    """Gate 3: >= 2/3 years (seed-mean Sharpe > baseline) AND >= 2/3 seeds (stitched Sharpe > baseline).

    Fail-closed: the candidate seed set must be exactly MODEL_SEEDS, every
    required year/seed series must be present, all-finite and (in ``evaluate_exam``)
    of the exact expected hourly length. A 2-seed candidate can never pass.
    Type-broken mappings (non-dict, non-numeric values, mixed-type keys) fail
    the gate instead of raising.
    """
    years_pass: list[int] = []
    per_year: dict[int, dict[str, float]] = {}
    for y in TEST_YEARS:
        c_sr = _safe_year_sharpe(cand_yearly_mean, y)
        b_sr = _safe_year_sharpe(base_yearly, y)
        per_year[y] = {"candidate_sharpe": c_sr, "baseline_sharpe": b_sr}
        if _finite(c_sr) and _finite(b_sr) and c_sr > b_sr:
            years_pass.append(y)
    base_stitched_sr = _safe_stitched_sharpe(base_yearly)
    seeds_pass: list[int] = []
    per_seed: dict[Any, float] = {}
    seed_dict: dict[Any, Any] = cand_seed_yearly if isinstance(cand_seed_yearly, dict) else {}
    seed_keys = _sorted_keys(seed_dict)
    for s in seed_keys:
        s_sr = _safe_stitched_sharpe(seed_dict[s])
        per_seed[_display_key(s)] = s_sr
        if _finite(s_sr) and _finite(base_stitched_sr) and s_sr > base_stitched_sr:
            seeds_pass.append(_display_key(s))
    # Fail-closed standalone: exact year/seed key sets, exact per-year lengths
    # and exact stitched lengths everywhere (a shortened series never passes).
    def _exact_yearly(yearly: Any) -> bool:
        try:
            if not isinstance(yearly, dict) or set(yearly.keys()) != set(TEST_YEARS):
                return False
            return all(_valid_series(yearly[y], HOURS_PER_YEAR[y]) for y in TEST_YEARS)
        except Exception:
            return False

    seeds_complete = (
        isinstance(cand_seed_yearly, dict)
        and set(seed_dict.keys()) == set(MODEL_SEEDS)
        and _exact_yearly(cand_yearly_mean)
        and _exact_yearly(base_yearly)
        and all(_exact_yearly(seed_dict.get(s)) for s in MODEL_SEEDS)
        and _safe_stitched_len(base_yearly) == STITCHED_HOURS
        and all(_safe_stitched_len(seed_dict[s]) == STITCHED_HOURS for s in MODEL_SEEDS)
    )
    ok = seeds_complete and len(years_pass) >= YEARS_TO_BEAT and len(seeds_pass) >= SEEDS_TO_BEAT
    return _gate_result(
        ok,
        years_passed=years_pass,
        seeds_passed=seeds_pass,
        per_year=per_year,
        per_seed_stitched_sharpe=per_seed,
        baseline_stitched_sharpe=base_stitched_sr,
        expected_seeds=list(MODEL_SEEDS),
        provided_seeds=[_display_key(s) for s in seed_keys],
        seeds_complete=bool(seeds_complete),
    )


def gate4_cost_liquidation_p30(
    cand_cost2x_hourly: np.ndarray,
    base_cost2x_hourly: np.ndarray,
    cand_hourly_1x: np.ndarray,
    liquidations: int,
    *,
    n_mc_paths: int = MC_N_PATHS,
    mc_seed: int = MC_SEED,
) -> dict[str, Any]:
    """Gate 4: at 2x cost candidate Sharpe > baseline Sharpe; liquidations == 0; P30 < 5%.

    Fail-closed: any non-finite hour in the 2x series or the 1x series (which
    feeds the MC) fails the gate -- ``mc_dd30_12m`` itself maps NaN->0, so
    partial NaN must be rejected before it is called. All three series must be
    exactly STITCHED_HOURS long, and ``liquidations`` must be exactly an
    integer 0 (a fractional count such as 0.5, a bool, or a string fails
    closed; counts are never truncated with ``int()``; ``np.int64(0)`` is a
    genuine integer zero and counts as 0).
    """
    c2_sr = annualized_sharpe(cand_cost2x_hourly)
    b2_sr = annualized_sharpe(base_cost2x_hourly)
    series_ok = (
        _valid_series(cand_cost2x_hourly, STITCHED_HOURS)
        and _valid_series(base_cost2x_hourly, STITCHED_HOURS)
        and _valid_series(cand_hourly_1x, STITCHED_HOURS)
    )
    liq_ok = _is_exact_zero_count(liquidations)
    if series_ok:
        p30 = mc_dd30_12m(np.asarray(cand_hourly_1x, dtype=np.float64), n_paths=n_mc_paths, seed=mc_seed)["p_dd30_12m"]
    else:
        p30 = float("nan")
    ok = (
        series_ok
        and _finite(c2_sr) and _finite(b2_sr) and c2_sr > b2_sr
        and liq_ok
        and _finite(p30) and float(p30) < P30_MAX
    )
    return _gate_result(
        ok,
        candidate_sharpe_cost2x=c2_sr,
        baseline_sharpe_cost2x=b2_sr,
        liquidations=liquidations,
        candidate_p30=p30,
        p30_max=P30_MAX,
        mc_n_paths=int(n_mc_paths),
        mc_seed=int(mc_seed),
    )


def gate5_ex_best_coin(cand_ex_best_hourly: np.ndarray, base_hourly: np.ndarray, best_coin: str) -> dict[str, Any]:
    """Gate 5: without its best coin the candidate still beats the baseline Sharpe.

    Fail-closed standalone: both series must be exactly STITCHED_HOURS long.
    """
    c_sr = annualized_sharpe(cand_ex_best_hourly)
    b_sr = annualized_sharpe(base_hourly)
    ok = _valid_series(cand_ex_best_hourly, STITCHED_HOURS) and _valid_series(base_hourly, STITCHED_HOURS) and _finite(c_sr) and _finite(b_sr) and c_sr > b_sr
    return _gate_result(ok, candidate_sharpe_ex_best=c_sr, baseline_sharpe=b_sr, best_coin=best_coin)


def gate6_beats_lightgbm(cand_hourly: np.ndarray, lgbm_hourly: np.ndarray) -> dict[str, Any]:
    """Gate 6: candidate Sharpe > same-data LightGBM Sharpe (fail-closed).

    Fail-closed standalone: both series must be exactly STITCHED_HOURS long.
    """
    c_sr = annualized_sharpe(cand_hourly)
    l_sr = annualized_sharpe(lgbm_hourly)
    ok = _valid_series(cand_hourly, STITCHED_HOURS) and _valid_series(lgbm_hourly, STITCHED_HOURS) and _finite(c_sr) and _finite(l_sr) and c_sr > l_sr
    return _gate_result(ok, candidate_sharpe=c_sr, lightgbm_sharpe=l_sr)


def gate7_shuffle_leakage_test(shuffled_hourly: np.ndarray, base_hourly: np.ndarray) -> dict[str, Any]:
    """Gate 7: with time-shuffled inputs the superiority must vanish (shuffled <= baseline).

    If the shuffled candidate still beats the baseline, information leaked and the gate FAILS.
    Fail-closed: any non-finite hour in either series fails the gate (an unverifiable
    shuffle test cannot count as evidence of no leakage). Both series must also
    be exactly STITCHED_HOURS long.
    """
    s_sr = annualized_sharpe(shuffled_hourly)
    b_sr = annualized_sharpe(base_hourly)
    ok = _valid_series(shuffled_hourly, STITCHED_HOURS) and _valid_series(base_hourly, STITCHED_HOURS) and _finite(s_sr) and _finite(b_sr) and s_sr <= b_sr
    return _gate_result(ok, shuffled_sharpe=s_sr, baseline_sharpe=b_sr)


GATE_NAMES: tuple[str, ...] = (
    "gate1_sharpe_ge_1p75_and_bootstrap_lo_gt_0",
    "gate2_maxdd_le_and_monthly_ge",
    "gate3_years_and_seeds_majority",
    "gate4_cost2x_and_no_liquidation_and_p30_lt_5pct",
    "gate5_ex_best_coin_still_beats_baseline",
    "gate6_beats_lightgbm",
    "gate7_shuffled_superiority_vanishes",
)


def _validate_exam_inputs(baseline: Any, candidate: Any) -> tuple[bool, list[str]]:
    """Fail-closed structural validation for ``evaluate_exam``.

    Requires: seed set == MODEL_SEEDS exactly; every yearly mapping's key set
    is exactly TEST_YEARS (an unexpected key such as 2025 or None, or a missing
    year, is invalid -- ``stitched()`` never concatenates sealed years); every
    required series has exactly HOURS_PER_YEAR[year] hours and is all-finite.
    A fractional/bool/string liquidation count is *flagged* here as invalid
    (``inputs_valid=False``) but never silently truncated by ``int()``; the
    exam still routes it to Gate 4 (which fails closed on any non-integer-0
    count) and the overall verdict stays KILL. Type-broken objects (``None``
    fields, non-mappings, non-numeric series, mixed-type keys) are recorded as
    errors instead of raising. Returns (ok, errors) with one entry per
    violation so the report shows *why* the exam failed closed.
    """
    errors: list[str] = []

    def check_yearly(label: str, yearly: Any) -> None:
        if not isinstance(yearly, dict):
            errors.append(f"{label} is not a mapping (got {type(yearly).__name__})")
            return
        try:
            extra = [k for k in yearly.keys() if k not in TEST_YEARS]
        except Exception as exc:  # pragma: no cover - exotic key objects
            errors.append(f"{label} keys could not be inspected ({type(exc).__name__}: {exc})")
            return
        if extra:
            shown = sorted(extra, key=lambda k: (type(k).__name__, repr(k)))
            errors.append(
                f"{label} has unexpected years {shown!r} (expected exactly {sorted(TEST_YEARS)})"
            )
        for y in TEST_YEARS:
            if y not in yearly:
                errors.append(f"{label}[{y}] missing")
                continue
            if not _valid_series(yearly[y], HOURS_PER_YEAR[y]):
                errors.append(f"{label}[{y}] not all-finite or length != {HOURS_PER_YEAR[y]}")

    seed_yearly = getattr(candidate, "seed_yearly", None)
    if not isinstance(seed_yearly, dict):
        errors.append(f"candidate.seed_yearly is not a mapping (got {type(seed_yearly).__name__})")
    else:
        try:
            seed_keys = _sorted_keys(seed_yearly)
            if set(seed_yearly.keys()) != set(MODEL_SEEDS):
                errors.append(f"candidate seeds {seed_keys!r} != MODEL_SEEDS {sorted(MODEL_SEEDS)}")
            for s in seed_keys:
                check_yearly(f"candidate.seed_yearly[{s!r}]", seed_yearly[s])
        except Exception as exc:  # pragma: no cover - exotic key objects
            errors.append(
                f"candidate.seed_yearly could not be inspected ({type(exc).__name__}: {exc})"
            )
    check_yearly("baseline.yearly_1x", getattr(baseline, "yearly_1x", None))
    check_yearly("baseline.yearly_2x", getattr(baseline, "yearly_2x", None))
    check_yearly("candidate.yearly_cost2x_mean", getattr(candidate, "yearly_cost2x_mean", None))
    check_yearly(
        "candidate.ex_best_coin_yearly_mean", getattr(candidate, "ex_best_coin_yearly_mean", None)
    )
    check_yearly("candidate.lightgbm_yearly_mean", getattr(candidate, "lightgbm_yearly_mean", None))
    check_yearly("candidate.shuffled_yearly_mean", getattr(candidate, "shuffled_yearly_mean", None))
    liquidations = getattr(candidate, "liquidations", None)
    if not _is_exact_zero_count(liquidations):
        errors.append(f"candidate liquidations {liquidations!r} is not exactly integer 0")
    return (len(errors) == 0, errors)


def _nan_stitched_block() -> dict[str, Any]:
    return {"sharpe": float("nan"), "max_dd_pct": float("nan"), "monthly_comp_pct": float("nan")}


def _run_gate(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Call one gate; a gate that raises counts as FAILED (fail-closed)."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return _gate_result(False, error=f"{type(exc).__name__}: {exc}")


def _aborted_exam_result(exc: BaseException, input_errors: list[str] | None = None) -> dict[str, Any]:
    """Last-resort KILL record when evaluating the exam raised unexpectedly."""
    err = f"exam aborted: {type(exc).__name__}: {exc}"
    return {
        "passed": False,
        "inputs_valid": False,
        "input_errors": [*(input_errors or []), err],
        "verdict": "KILL",
        "verdict_tr": "KILL",
        "gates": {name: _gate_result(False, error=err) for name in GATE_NAMES},
        "candidate_stitched": _nan_stitched_block(),
        "baseline_stitched": _nan_stitched_block(),
        "best_coin": "",
    }


def evaluate_exam(
    baseline: BaselineSeries,
    candidate: CandidateSeries,
    *,
    n_boot: int = BOOT_N,
    boot_seed: int = BOOT_SEED,
    n_mc_paths: int = MC_N_PATHS,
    mc_seed: int = MC_SEED,
) -> dict[str, Any]:
    """Evaluate all seven acceptance gates. Returns per-gate verdicts + overall PASS/KILL.

    Fail-closed input validation runs first: every required yearly series must be
    present, exactly the expected hourly length for its year, and all-finite, and
    the seed set must be exactly MODEL_SEEDS. Any violation marks
    ``inputs_valid=False`` and forces FAIL for every gate that depends on the bad
    input (all seven when the primary series are bad), so no partial-NaN or
    2-seed candidate can ever return PASS. ``mean_over_seeds`` errors (missing /
    short / non-finite seed year) and type-broken fields (None, non-mapping or
    non-numeric values, mixed-type keys, ragged / 0-d / 2-D arrays) are caught
    here and converted to the same KILL contract: every stitch call is guarded,
    each gate runs through ``_run_gate``, and the whole body sits in a
    last-resort ``try/except Exception``. This function never raises for bad
    exam inputs.
    """
    try:
        return _evaluate_exam(
            baseline,
            candidate,
            n_boot=n_boot,
            boot_seed=boot_seed,
            n_mc_paths=n_mc_paths,
            mc_seed=mc_seed,
        )
    except Exception as exc:
        return _aborted_exam_result(exc)


def _evaluate_exam(
    baseline: Any,
    candidate: Any,
    *,
    n_boot: int,
    boot_seed: int,
    n_mc_paths: int,
    mc_seed: int,
) -> dict[str, Any]:
    try:
        inputs_ok, input_errors = _validate_exam_inputs(baseline, candidate)
    except Exception as exc:  # pragma: no cover - validator is already defensive
        inputs_ok, input_errors = False, [f"input validation failed: {type(exc).__name__}: {exc}"]

    def record(msg: str) -> None:
        if msg not in input_errors:
            input_errors.append(msg)

    def stitch_checked(yearly: Any, label: str) -> tuple[np.ndarray, bool]:
        """Stitch with the KILL contract: bad input records an error and yields []."""
        try:
            return stitched(yearly), True
        except Exception as exc:
            record(f"{label}: {type(exc).__name__}: {exc}")
            return np.empty(0, dtype=np.float64), False

    seed_yearly = getattr(candidate, "seed_yearly", None)
    cand_yearly_mean: dict[int, np.ndarray] = {}
    for y in TEST_YEARS:
        try:
            cand_yearly_mean[y] = mean_over_seeds(seed_yearly, y)
        except Exception as exc:
            record(f"candidate seed-mean {y}: {type(exc).__name__}: {exc}")
            inputs_ok = False
    cand_hourly = stitched(cand_yearly_mean)  # dict of validated 1-D arrays (or empty)

    baseline_1x = getattr(baseline, "yearly_1x", None)
    baseline_2x = getattr(baseline, "yearly_2x", None)
    base_hourly, ok_b1 = stitch_checked(baseline_1x, "baseline.yearly_1x")
    base_cost2x, ok_b2 = stitch_checked(baseline_2x, "baseline.yearly_2x")
    cand_cost2x, ok_c2 = stitch_checked(
        getattr(candidate, "yearly_cost2x_mean", None), "candidate.yearly_cost2x_mean"
    )
    ex_best_hourly, ok_ex = stitch_checked(
        getattr(candidate, "ex_best_coin_yearly_mean", None), "candidate.ex_best_coin_yearly_mean"
    )
    lgbm_hourly, ok_lg = stitch_checked(
        getattr(candidate, "lightgbm_yearly_mean", None), "candidate.lightgbm_yearly_mean"
    )
    shuffled_hourly, ok_sh = stitch_checked(
        getattr(candidate, "shuffled_yearly_mean", None), "candidate.shuffled_yearly_mean"
    )
    inputs_ok = inputs_ok and all((ok_b1, ok_b2, ok_c2, ok_ex, ok_lg, ok_sh))

    cand_summary = summarize_stitched(cand_hourly)
    base_summary = summarize_stitched(base_hourly)
    liquidations = getattr(candidate, "liquidations", None)
    best_coin_raw = getattr(candidate, "best_coin", "")
    best_coin = best_coin_raw if isinstance(best_coin_raw, str) else repr(best_coin_raw)

    gates: dict[str, dict[str, Any]] = {
        GATE_NAMES[0]: _run_gate(
            gate1_sharpe_and_bootstrap, cand_hourly, base_hourly, n_boot=n_boot, boot_seed=boot_seed
        ),
        GATE_NAMES[1]: _run_gate(gate2_drawdown_and_monthly, cand_summary, base_summary),
        GATE_NAMES[2]: _run_gate(gate3_years_and_seeds, cand_yearly_mean, baseline_1x, seed_yearly),
        GATE_NAMES[3]: _run_gate(
            gate4_cost_liquidation_p30,
            cand_cost2x,
            base_cost2x,
            cand_hourly,
            liquidations,
            n_mc_paths=n_mc_paths,
            mc_seed=mc_seed,
        ),
        GATE_NAMES[4]: _run_gate(gate5_ex_best_coin, ex_best_hourly, base_hourly, best_coin),
        GATE_NAMES[5]: _run_gate(gate6_beats_lightgbm, cand_hourly, lgbm_hourly),
        GATE_NAMES[6]: _run_gate(gate7_shuffle_leakage_test, shuffled_hourly, base_hourly),
    }
    passed = all(bool(g["passed"]) for g in gates.values()) and inputs_ok
    return {
        "passed": passed,
        "inputs_valid": bool(inputs_ok),
        "input_errors": input_errors,
        "verdict": "PASS" if passed else "KILL",
        "verdict_tr": "GECTI" if passed else "KILL",
        "gates": gates,
        "candidate_stitched": {
            "sharpe": cand_summary.get("net_sharpe"),
            "max_dd_pct": cand_summary.get("max_drawdown_pct"),
            "monthly_comp_pct": cand_summary.get("monthly_comp_return_pct"),
        },
        "baseline_stitched": {
            "sharpe": base_summary.get("net_sharpe"),
            "max_dd_pct": base_summary.get("max_drawdown_pct"),
            "monthly_comp_pct": base_summary.get("monthly_comp_return_pct"),
        },
        "best_coin": best_coin,
    }


# ---------------------------------------------------------------------------
# K1 v2 2x baseline reproduction on panel_v3 (split_version="v3")
# ---------------------------------------------------------------------------


def _year_idx(panel: Any, year: int) -> tuple[int, int]:
    s_ms = to_utc_ms(f"{year}-01-01 00:00:00Z")
    e_ms = to_utc_ms(f"{year}-12-31 23:00:00Z")
    ts0 = int(panel.ts_ms[0])
    return (s_ms - ts0) // HOUR_MS, (e_ms - ts0) // HOUR_MS


def run_k1v2_baseline(panel: Any, *, years: tuple[int, ...] = TEST_YEARS) -> BaselineSeries:
    """Re-run the frozen K1 v2 2x preset per test year at cost 1x and 2x (fresh cash each year)."""
    from trade.engine.backtest import BacktestEngine

    assert_all_before_seal(np.asarray(panel.ts_ms), "phase18.run_k1v2_baseline")
    strat = get_strategy_preset(BASELINE_PRESET)
    engine = BacktestEngine(panel=panel)
    yearly_1x: dict[int, np.ndarray] = {}
    yearly_2x: dict[int, np.ndarray] = {}
    liquidations = 0
    for year in years:
        s_idx, e_idx = _year_idx(panel, year)
        assert_all_before_seal(np.asarray(panel.ts_ms[s_idx : e_idx + 1]), f"phase18.baseline.{year}")
        for cost_mult, store in ((1.0, yearly_1x), (2.0, yearly_2x)):
            cfg = BacktestConfig(
                strategy=strat,
                account=AccountConfig(ACCOUNT_USDT, UNIVERSE),  # type: ignore[arg-type]
                slice_name="selection",
                cost=CostConfig(cost_mult=cost_mult),
                skip_mc=True,
            )
            res = engine.run(cfg, start_idx_override=int(s_idx), end_idx_override=int(e_idx))
            store[year] = np.asarray(res.hourly_net_r, dtype=np.float64)
            if cost_mult == 1.0:
                liquidations += int(res.metrics["liquidations"])
    return BaselineSeries(yearly_1x=yearly_1x, yearly_2x=yearly_2x, liquidations_1x=liquidations)


def baseline_report(baseline: BaselineSeries) -> dict[str, Any]:
    """Compact JSON-able reproduction report (metrics only, no hourly arrays)."""
    per_year: dict[str, Any] = {}
    for y in TEST_YEARS:
        per_year[str(y)] = {
            "sharpe_1x": annualized_sharpe(baseline.yearly_1x[y]),
            "sharpe_2x_cost": annualized_sharpe(baseline.yearly_2x[y]) if y in baseline.yearly_2x else None,
            "n_hours": int(len(baseline.yearly_1x[y])),
        }
    stitched_1x = summarize_stitched(stitched(baseline.yearly_1x))
    stitched_2x = summarize_stitched(stitched(baseline.yearly_2x)) if baseline.yearly_2x else {}
    sharpe_1x = float(stitched_1x["net_sharpe"])
    return {
        "preset": BASELINE_PRESET,
        "account_usdt": ACCOUNT_USDT,
        "universe": UNIVERSE,
        "panel_split_version": "v3",
        "per_year": per_year,
        "stitched_1x_sharpe": sharpe_1x,
        "stitched_2x_cost_sharpe": float(stitched_2x["net_sharpe"]) if stitched_2x else None,
        "reference_sharpe_phase17": K1V2_STITCHED_SHARPE_REF,
        "sharpe_diff_vs_reference": sharpe_1x - K1V2_STITCHED_SHARPE_REF,
        "within_tolerance_0p0001": bool(abs(sharpe_1x - K1V2_STITCHED_SHARPE_REF) <= K1V2_SHARPE_TOL),
        "stitched_1x_max_dd_pct": float(stitched_1x["max_drawdown_pct"]),
        "stitched_1x_monthly_comp_pct": float(stitched_1x["monthly_comp_return_pct"]),
        "liquidations_1x": int(baseline.liquidations_1x),
        "sealed_cutoff": "2025-01-01 00:00:00Z (no data >= cutoff was read)",
    }


def baseline_from_phase17_raw(raw_path: Path) -> BaselineSeries:
    """Rebuild the baseline hourly series from the stored Phase 17 walk-forward raw output."""
    import json

    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    yearly_1x: dict[int, np.ndarray] = {}
    yearly_2x: dict[int, np.ndarray] = {}
    liquidations = 0
    for year in TEST_YEARS:
        job = next(
            j for j in raw["jobs"] if j["window_id"] == f"test_{year}" and j["arm"] == "V2_E2_off"
        )
        yearly_1x[year] = np.asarray(job["hourly_net_r_1x"], dtype=np.float64)
        yearly_2x[year] = np.asarray(job["hourly_net_r_2x"], dtype=np.float64)
        liquidations += int(job["liquidations_1x"])
    return BaselineSeries(yearly_1x=yearly_1x, yearly_2x=yearly_2x, liquidations_1x=liquidations)


if __name__ == "__main__":  # pragma: no cover - manual reproduction runner
    import argparse
    import json as _json

    from trade.data.panel import load_unsealed_panel

    ap = argparse.ArgumentParser(description="Phase 18: reproduce K1 v2 2x 2022-2024 baseline on panel_v3.")
    ap.add_argument("--panel-dir", type=Path, default=Path("data/panel_v3"))
    ap.add_argument("--out", type=Path, default=Path("research/phase18/k1v2_baseline_2022_2024.json"))
    args = ap.parse_args()
    panel = load_unsealed_panel(args.panel_dir, split_version="v3")
    report = baseline_report(run_k1v2_baseline(panel))
    args.out.write_text(_json.dumps(report, indent=2), encoding="utf-8")
    print(_json.dumps(report, indent=2))
