#!/usr/bin/env python3
"""Download the reference snapshot for the legacy screening scripts."""
from meta_screening.download_dataset import main, LEGACY_REPO

if __name__ == '__main__':
    raise SystemExit(main(default_repo=LEGACY_REPO))
