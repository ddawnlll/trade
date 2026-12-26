"""Enable ``python -m trade`` CLI invocation."""

from __future__ import annotations

from trade.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
