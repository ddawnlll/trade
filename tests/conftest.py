"""Skip panel-backed tests, with a visible reason, on checkouts without the local data panel.

The hourly panel is gitignored, so a fresh clone does not have it. Only a FileNotFoundError for
that exact file, while it is really absent, becomes a skip. Every other failure stays a failure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

PANEL = Path(__file__).resolve().parents[1] / "data" / "unsealed_panel" / "hourly_panel.parquet"


def is_missing_panel(exc: BaseException, panel: Path = PANEL) -> bool:
    return isinstance(exc, FileNotFoundError) and str(panel) in f"{exc} {exc.filename}" and not panel.exists()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    outcome = yield
    if call.excinfo is not None and is_missing_panel(call.excinfo.value):
        report = outcome.get_result()
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "Skipped: data/unsealed_panel/hourly_panel.parquet is not in this checkout")
