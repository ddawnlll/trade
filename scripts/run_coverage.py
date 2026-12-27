"""Run every test file in parallel workers and enforce the coverage floors below.

Usage: .venv/bin/python scripts/run_coverage.py [workers]

Exits non-zero if any test file fails or any floor is broken. Raise floors as coverage grows;
never lower them to make a change pass.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import coverage

ROOT = Path(__file__).resolve().parents[1]
PYTEST_NO_TESTS_COLLECTED = 5  # whole file skipped, e.g. nautilus_trader not installed

# Percent floors for the code paper trading and risk control depend on.
FLOORS: dict[str, float] = {
    "src/trade/data/binance_public.py": 98.0,
    "src/trade/data/splits.py": 98.0,
    "src/trade/risk/breaker.py": 98.0,
    "src/trade/risk/costs.py": 98.0,
    "src/trade/risk/margin.py": 98.0,
    "src/trade/risk/stops.py": 97.0,
    "src/trade/portfolio/rounding.py": 95.0,
    "src/trade/engine/paper.py": 95.0,
    "src/trade/engine/backtest.py": 90.0,
    "src/trade/cli.py": 98.0,
}


def _run_file(test: Path, rcfile: Path) -> tuple[Path, int, str]:
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    cmd = [sys.executable, "-m", "coverage", "run", f"--rcfile={rcfile}", "-m", "pytest", str(test), "-rs"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    return test, r.returncode, r.stdout + r.stderr


def main() -> int:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tests = sorted((ROOT / "tests").glob("test_*.py"))
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        rcfile = Path(tmp) / "rc"
        rcfile.write_text(f"[run]\nsource = {ROOT / 'src' / 'trade'}\nparallel = True\ndata_file = {tmp}/.coverage\n")
        with ThreadPoolExecutor(workers) as pool:
            for test, code, out in pool.map(lambda t: _run_file(t, rcfile), tests):
                if code == PYTEST_NO_TESTS_COLLECTED:
                    print(f"SKIP {test.name}")
                elif code != 0:
                    failed = True
                    print(f"FAIL {test.name}\n{out}")
        cov = coverage.Coverage(config_file=str(rcfile))
        cov.combine()
        total = cov.report(sort="miss", show_missing=True)
        for rel, floor in FLOORS.items():
            pct = cov.report(morfs=[str(ROOT / rel)], file=io.StringIO())
            if pct < floor:
                failed = True
                print(f"FLOOR BROKEN {rel}: {pct:.1f}% < {floor:.1f}%")
    print(f"{'FAILED' if failed else 'OK'}: {len(tests)} test files, total coverage {total:.1f}%")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
