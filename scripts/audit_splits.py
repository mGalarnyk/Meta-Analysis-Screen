#!/usr/bin/env python3
"""Backward-compatible entry point; prefer `meta-screening audit` or `-m meta_screening.audit_splits`."""

from meta_screening.audit_splits import main

if __name__ == "__main__":
    main()
