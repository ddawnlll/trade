"""A missing data panel may skip a test; nothing else may."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("panel_conftest", Path(__file__).with_name("conftest.py"))
assert _SPEC and _SPEC.loader
conf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(conf)


def test_only_the_absent_panel_counts_as_missing(tmp_path: Path) -> None:
    panel = tmp_path / "hourly_panel.parquet"
    assert conf.is_missing_panel(FileNotFoundError(str(panel)), panel)
    assert conf.is_missing_panel(FileNotFoundError(2, "No such file", str(panel)), panel)
    assert not conf.is_missing_panel(FileNotFoundError(str(tmp_path / "other.parquet")), panel)
    assert not conf.is_missing_panel(AssertionError(str(panel)), panel)
    panel.touch()
    assert not conf.is_missing_panel(FileNotFoundError(str(panel)), panel)
