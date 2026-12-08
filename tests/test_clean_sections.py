import hashlib
import json

import pandas as pd
import pytest

from meta_screening.clean_sections import audited_changes, complete_pairs, reassign_other, render_blocks


def block(text, path, section="other", kind="text"):
    return {"text": text, "source_path": path, "section": section, "kind": kind}


def test_reassigns_explicit_body_sections_and_keeps_ancillary_text_in_other():
    blocks = [
        block("## Search Strategy", "/body/sec[0]/title", kind="heading"),
        block("We searched PubMed.", "/body/sec[0]/p[1]"),
        block("### Sources", "/body/sec[0]/sec[2]/title", kind="heading"),
        block("We also searched Embase.", "/body/sec[0]/sec[2]/p[0]"),
        block("### Funding", "/body/sec[0]/sec[3]/title", kind="heading"),
        block("The grant supported this study.", "/body/sec[0]/sec[3]/p[0]"),
        block("## Unrelated", "/body/sec[1]/title", kind="heading"),
        block("Results: Five studies met the criteria.", "/body/sec[1]/p[1]"),
        block("This remains unclassified.", "/body/sec[1]/p[2]"),
        block("## Concluding remarks", "/body/sec[2]/title", "conclusion", "heading"),
        block("## Implications for practice", "/body/sec[3]/title", kind="heading"),
        block("The findings have limited applicability.", "/body/sec[3]/p[1]"),
        block("## Discussions", "/body/sec[4]/title", kind="heading"),
        block("The result agrees with earlier studies.", "/body/sec[4]/p[0]"),
        block("## Literature Search", "/back/app[0]/sec[0]/title", kind="heading"),
    ]

    fields, moves = reassign_other(blocks)

    assert fields["methods"] == "## Search Strategy\n\nWe searched PubMed.\n\n### Sources\n\nWe also searched Embase."
    assert fields["results"] == "Results: Five studies met the criteria."
    assert fields["discussion"] == ("## Implications for practice\n\nThe findings have limited applicability."
                                    "\n\n## Discussions\n\nThe result agrees with earlier studies.")
    assert fields["discussion_conclusion"].startswith("## Concluding remarks\n\n## Implications for practice")
    assert fields["other"] == ("### Funding\n\nThe grant supported this study.\n\n## Unrelated"
                               "\n\nThis remains unclassified.\n\n## Literature Search")
    assert {move["section"] for move in moves} == {"methods", "results", "discussion"}
    assert fields["full_text"] == "\n\n".join(item["text"] for item in blocks)


def test_drops_incomplete_rows_and_single_class_groups_within_each_split():
    rows = []
    for split, target, label, discussion in [
        ("train", "1", "0", "Discussion."), ("train", "1", "1", None),
        ("train", "2", "0", "Discussion."), ("train", "2", "1", "Discussion."),
        ("test", "1", "1", "Discussion."),
    ]:
        rows.append({"split": split, "target_meta_pmid": target, "label": label,
                     "introduction": "Introduction.", "methods": "Methods.", "results": "Results.",
                     "discussion": discussion, "conclusion": "Conclusion."})
    frame = pd.DataFrame(rows)

    keep, reasons = complete_pairs(frame)

    assert keep.tolist() == [False, False, True, True, False]
    assert reasons.tolist() == ["single_label_review", "missing_sections", "", "", "single_label_review"]


def test_heading_only_and_null_sentinels_are_missing():
    rows = []
    for methods, label in [("## Methods", "0"), ("NA", "1"), ("NaN", "0"), ("Study procedures.", "1")]:
        rows.append({"split": "train", "target_meta_pmid": "1", "label": label,
                     "introduction": "Introduction.", "methods": methods, "results": "Results.",
                     "discussion": "Discussion.", "conclusion": "Conclusion."})
    keep, reasons = complete_pairs(pd.DataFrame(rows))
    assert not keep.any()
    assert reasons.tolist() == ["missing_sections", "missing_sections", "missing_sections", "single_label_review"]


def test_repairs_mislabeled_heading_and_protects_ancillary_descendants():
    blocks = [
        block("## Search strategy", "/body/sec[0]/title", "introduction", "heading"),
        block("We searched PubMed.", "/body/sec[0]/p[1]", "introduction"),
        block("### Supporting information", "/body/sec[0]/sec[2]/title", "methods", "heading"),
        block("#### Statistical analyses", "/body/sec[0]/sec[2]/sec[1]/title", "methods", "heading"),
        block("See supplement.", "/body/sec[0]/sec[2]/sec[1]/p[1]", "methods"),
        block("### Primary results", "/body/sec[0]/sec[3]/title", "methods", "heading"),
        block("Five trials were eligible.", "/body/sec[0]/sec[3]/p[1]", "methods"),
    ]
    fields, _ = reassign_other(blocks)
    assert fields["methods"] == "## Search strategy\n\nWe searched PubMed."
    assert fields["results"] == "### Primary results\n\nFive trials were eligible."
    assert fields["other"].endswith("See supplement.")
    assert not fields["introduction"]
    assert fields["full_text"] == "\n\n".join(b["text"] for b in blocks)


@pytest.mark.parametrize("heading", [
    "ACKNOWLEGMENTS",
    "Acknowledgements",
    "Availability of supporting data",
    "Ethics, consent and permissions",
    "Ethical approval",
    "Patient and public involvement",
])
def test_moves_nested_back_matter_out_of_conclusion(heading):
    blocks = [
        block("## Conclusion", "/body/sec[0]/title", "conclusion", "heading"),
        block("The results support further research.", "/body/sec[0]/p[1]", "conclusion"),
        block(f"### {heading}", "/body/sec[0]/sec[2]/title", "conclusion", "heading"),
        block("Further information about this study.", "/body/sec[0]/sec[2]/p[1]", "conclusion"),
    ]

    fields, moves = reassign_other(blocks)

    assert fields["conclusion"] == "## Conclusion\n\nThe results support further research."
    assert fields["discussion_conclusion"] == fields["conclusion"]
    assert fields["other"] == f"### {heading}\n\nFurther information about this study."
    assert fields["full_text"] == render_blocks(blocks)["full_text"]
    assert moves[0]["heading"] == heading
    assert moves[0]["blocks"] == 2


def test_moves_supplementary_caption_and_legend_without_moving_conclusion_prose():
    blocks = [
        block("## Conclusion", "/body/sec[0]/title", "conclusion", "heading"),
        block("The outcome is shown in Supplementary Fig. 1.", "/body/sec[0]/p[1]", "conclusion"),
        block("Supplementary Fig. 1. Study outcomes.", "/body/sec[0]/p[2]", "conclusion"),
        block("Participants were grouped by risk. CV, cardiovascular; BP, blood pressure.",
              "/body/sec[0]/p[3]", "conclusion"),
        block("Supplementary Table S1: Baseline data.", "/body/sec[0]/p[4]", "conclusion"),
        block("Future research should validate these results.", "/body/sec[0]/p[5]", "conclusion"),
    ]

    fields, moves = reassign_other(blocks)

    assert fields["conclusion"] == "\n\n".join(blocks[i]["text"] for i in (0, 1, 5))
    assert fields["discussion_conclusion"] == fields["conclusion"]
    assert fields["other"] == "\n\n".join(blocks[i]["text"] for i in (2, 3, 4))
    assert fields["full_text"] == render_blocks(blocks)["full_text"]
    assert sum(move["blocks"] for move in moves) == 3


def test_keeps_ethical_approval_in_methods():
    blocks = [
        block("## Methods", "/body/sec[0]/title", "methods", "heading"),
        block("### Ethical approval", "/body/sec[0]/sec[1]/title", "methods", "heading"),
        block("The review board approved the protocol.", "/body/sec[0]/sec[1]/p[1]", "methods"),
    ]

    fields, moves = reassign_other(blocks)

    assert fields == render_blocks(blocks)
    assert not moves


def test_requires_checksum_valid_source_block_before_reassigning_its_text(tmp_path):
    blocks = [
        block("## Search strategy", "/body/sec[0]/title", kind="heading"),
        block("We searched PubMed.", "/body/sec[0]/p[1]"),
    ]
    frame = pd.DataFrame([{"pmid": "1", "pmcid": "2", **render_blocks(blocks)}])
    for item in blocks:
        item["sha256"] = hashlib.sha256(item["text"].encode()).hexdigest()
    audit = tmp_path / "audit.jsonl"
    record = {"event": "parsed_article", "pmid": "1", "pmcid": "2", "parse": {"blocks": blocks}}
    audit.write_text(json.dumps(record) + "\n")
    changes, _ = audited_changes(frame, audit)
    assert changes["1", "2"]["methods"].endswith("We searched PubMed.")
    blocks[1]["sha256"] = "0" * 64
    audit.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="checksum"):
        audited_changes(frame, audit)


def test_explicit_terminal_conclusion_is_recovered_without_swallowing_discussion():
    source = [
        block("## Discussion", "/body/sec[0]/title", "discussion", "heading"),
        block("In conclusion, the earlier study reported a benefit.", "/body/sec[0]/p[1]", "discussion"),
        block("The estimate in this study has limitations.", "/body/sec[0]/p[2]", "discussion"),
        block("In conclusion, the effect was uncertain.", "/body/sec[0]/p[3]", "discussion"),
        block("## Funding", "/body/sec[1]/title", "other", "heading"),
        block("There was no external support.", "/body/sec[1]/p[1]"),
    ]
    fields, moves = reassign_other(source)
    assert fields["conclusion"] == "In conclusion, the effect was uncertain."
    assert "earlier study" in fields["discussion"]
    assert fields["discussion"].endswith("has limitations.")
    assert fields["discussion_conclusion"].endswith(fields["conclusion"])
    assert fields["full_text"] == "\n\n".join(b["text"] for b in source)
    assert moves[0]["source_path"] == "/body/sec[0]/p[3]"

    dedicated_conclusion = [
        block("## Conclusion", "/body/sec[2]/title", "conclusion", "heading"),
        block("We recommend further evaluation.", "/body/sec[2]/p[1]", "conclusion"),
    ]
    kept, _ = reassign_other(source + dedicated_conclusion)
    assert kept["conclusion"] == "## Conclusion\n\nWe recommend further evaluation."
