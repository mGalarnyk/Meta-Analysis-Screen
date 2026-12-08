import pandas as pd

from meta_screening.truncation_audit import cross_check_against_raw


def test_raw_cross_check_accounts_for_documented_citation_cleanup():
    raw = pd.DataFrame(
        [
            {
                "meta_id": "1",
                "pmid": "2",
                "abstract": "Finding [1, 2] remains.",
                "introduction": "",
                "methods": "",
                "results": "",
                "discussion": "",
                "conclusion": "",
                "other": "",
            }
        ]
    )
    split = raw.copy()
    split.loc[0, "abstract"] = "Finding remains."

    checked = cross_check_against_raw(split, raw, min_ratio=0.9)

    assert checked.loc[0, "raw_char_ratio"] == 1.0
    assert bool(checked.loc[0, "possible_truncation_vs_raw"]) is False


def test_raw_cross_check_still_flags_real_text_loss():
    raw = pd.DataFrame(
        [{"meta_id": "1", "pmid": "2", "abstract": "A" * 100}]
    )
    split = pd.DataFrame(
        [{"meta_id": "1", "pmid": "2", "abstract": "A" * 50}]
    )

    checked = cross_check_against_raw(split, raw, min_ratio=0.9)

    assert checked.loc[0, "raw_char_ratio"] == 0.5
    assert bool(checked.loc[0, "possible_truncation_vs_raw"]) is True
