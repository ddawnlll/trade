"""Shared guard for tests that genuinely fit LightGBM (issue #9).

LightGBM is an optional research dependency, declared under the ``dev``
extra in ``pyproject.toml`` and installed on Modal.  It is deliberately
NOT a hard runtime dependency, so a checkout without it (e.g. a minimal
CI install) must skip these tests with a visible reason instead of
dying with ``ModuleNotFoundError``/``OSError`` at import.  This mirrors
the existing convention for panel-backed tests (see ``tests/conftest.py``):
the skip names the missing optional package; no assertion is weakened.
"""

from __future__ import annotations

import importlib.util

import pytest


def require_lightgbm() -> None:
    """Skip the calling test when lightgbm is not importable here."""
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("lightgbm not installed in this checkout (optional dev dep)")
    try:
        import lightgbm  # noqa: F401
    except Exception as exc:  # pragma: no cover - broken optional install
        pytest.skip(f"lightgbm present but not importable here: {type(exc).__name__}: {exc}")
