"""Phase 15 Step 2 tests: leverage-scaled CPPI parameters (src/risk/stops.py)."""

from __future__ import annotations

import pytest

from trade.risk.stops import compute_cppi_mult, scaled_cppi_params


def test_scaled_params_baseline_1x() -> None:
    p = scaled_cppi_params(1.0)
    assert p == {"cppi_dd_start": 0.08, "cppi_dd_limit": 0.35, "cppi_floor": 0.35}


def test_scaled_params_2x_and_cap() -> None:
    p2 = scaled_cppi_params(2.0)
    assert p2["cppi_dd_start"] == pytest.approx(0.16)
    assert p2["cppi_dd_limit"] == pytest.approx(0.70)
    p3 = scaled_cppi_params(3.0)
    assert p3["cppi_dd_start"] == pytest.approx(0.24)
    assert p3["cppi_dd_limit"] == pytest.approx(0.95)  # capped


def test_scaled_params_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        scaled_cppi_params(0.0)
    with pytest.raises(ValueError):
        scaled_cppi_params(20.0)  # dd_start (1.6) >= capped dd_limit (0.95)


def test_cppi_mult_deadband_unchanged() -> None:
    assert compute_cppi_mult(1.0, 1.0, dd_limit=0.35, floor=0.35, dd_start=0.08) == 1.0
    assert compute_cppi_mult(0.90, 1.0, dd_limit=0.35, floor=0.35, dd_start=0.08) == pytest.approx((0.35 - 0.10) / 0.27)
    assert compute_cppi_mult(0.50, 1.0, dd_limit=0.35, floor=0.35, dd_start=0.08) == 0.35
