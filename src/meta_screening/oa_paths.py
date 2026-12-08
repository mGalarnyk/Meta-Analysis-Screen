"""Shared OA paths for preparation, preflight, retrieval and provenance."""

from pathlib import Path

DEFAULT_OA_CSV = "data/oa/oa_file_list.csv"


def oa_paths(cfg=None):
    value = str((cfg or {}).get("paths", {}).get("oa_file_list", DEFAULT_OA_CSV))
    csv = Path(value).expanduser()
    # Existing installations remain usable until their generated files are moved.
    if (
        value == DEFAULT_OA_CSV
        and not csv.exists()
        and not csv.with_name("oa_pmid_to_pmcid.pkl").exists()
    ):
        legacy = Path("oa_file_list.csv")
        if legacy.exists() or Path("oa_pmid_to_pmcid.pkl").exists():
            csv = legacy
    return csv, csv.with_name("oa_pmid_to_pmcid.pkl")
