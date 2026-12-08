#!/usr/bin/env python3
"""Backward-compatible repository wrapper for Excel/flat dataset exports."""

import sys
from pathlib import Path

# A source checkout should keep working before `pip install -e .`, as the
# original standalone script did.
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from meta_screening.excel_exports import main


if __name__ == "__main__":
    main()
