#!/usr/bin/env python3
"""Backward-compatible source-checkout wrapper for the packaged audit."""

from meta_screening.truncation_audit import *  # noqa: F403
from meta_screening.truncation_audit import main


if __name__ == "__main__":
    raise SystemExit(main())
