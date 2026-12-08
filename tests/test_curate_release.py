"""Regression checks for release-time identity pruning."""

from scripts import curate_release


def row(review, candidate, label="0", **fields):
    return {"target_meta_pmid": review, "pmid": candidate, "label": label, **fields}


def test_identity_isolation_checks_cross_role_aliases_and_other_arm_holdouts():
    def target(pmid):
        return {("pmid", pmid), ("doi", "10.1000/shared")} if pmid == "20" else {("pmid", pmid)}

    cohorts = {
        "nemotron": {
            "train": [row("10", "101", doi="https://doi.org/10.1000/Shared"), row("30", "901")],
            "validation": [],
            "test": [row("20", "102", "1"), row("20", "104")],
        },
        "qwen": {
            "train": [row("40", "20")],
            "validation": [row("50", "901", "1"), row("50", "105")],
            "test": [],
        },
    }
    reasons = curate_release.identity_exclusions(cohorts, {arm: target for arm in cohorts})
    assert reasons == {
        "nemotron": {
            ("10", "101"): "cross_split_candidate_target_identity",
            ("30", "901"): "other_arm_heldout_identity",
        },
        "qwen": {("40", "20"): "other_arm_heldout_identity"},
    }


def test_identity_isolation_never_reassigns_a_pair_between_splits():
    cohorts = {"qwen": {
        "train": [row("10", "101", pmcid="PMC1001"), row("11", "103")],
        "validation": [],
        "test": [row("20", "102", pmcid="1001")],
    }}
    reasons = curate_release.identity_exclusions(cohorts, {"qwen": lambda pmid: {("pmid", pmid)}})
    assert reasons == {"qwen": {("10", "101"): "cross_split_candidate_identity"}}
