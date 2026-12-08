"""Offline checks for saved citation membership and conservative JATS screening."""

import hashlib
import json

import pytest

from meta_screening.generation_quality import fingerprint
from scripts import release_citations


def save_source(root, kind, identity, data):
    content = data.encode()
    digest = hashlib.sha256(content).hexdigest()
    path = root / f"{kind}-{digest}.data"
    path.write_bytes(content)
    (root / f"{kind}-request-{fingerprint(identity)}.json").write_text(
        json.dumps({"path": path.name, "sha256": digest})
    )
    return path


def archive(root, *, xml=True, refs=None, article_pmid="123", article_pmcid="456"):
    save_source(root, "details", ["123", True], json.dumps({
        "pmid": "123", "doi": "10.1234/review", "reference_pmids": ["101"],
        "target_meta_article_types": "Journal Article; Systematic Review",
    }))
    save_source(root, "pubmed", "123", '{"PMID":"123", "PMC":"PMC456"}')
    if not xml:
        return None
    if refs is None:
        refs = """<back><ref-list><ref><element-citation>
            <pub-id pub-id-type="pmid">102</pub-id>
            <pub-id pub-id-type="doi">https://doi.org/10.1234/CITED</pub-id>
            <pub-id pub-id-type="pmcid">PMC789</pub-id>
            <article-title>Evaluation of medication safety in the original trial</article-title>
        </element-citation></ref></ref-list></back>"""
    return save_source(root, "pmc", ["456"], f"""
        <pmc-articleset xmlns:xlink="http://www.w3.org/1999/xlink"
                        xmlns="https://jats.example">
          <article><front><article-meta>
            <article-id pub-id-type="pmid">{article_pmid}</article-id>
            <article-id pub-id-type="pmc">{article_pmcid}</article-id>
            <article-id pub-id-type="doi">10.1234/review</article-id>
          </article-meta></front>{refs}</article>
        </pmc-articleset>
    """.strip())


@pytest.mark.parametrize(("fields", "reason"), [
    ({"pmid": "102"}, "jats_cited_pmid"),
    ({"doi": "https://doi.org/10.1234/cited"}, "jats_cited_doi"),
    ({"pmcid": "789"}, "jats_cited_pmcid"),
    ({"title": "Evaluation of medication safety in the original trial."}, "jats_cited_title"),
    ({"pmid": "101"}, "elink_cited_as_negative"),
    ({"doi": "10.1234/review"}, "candidate_is_target"),
    ({"pmid": "999"}, None),
])
def test_detects_citation_sources_and_identity_aliases(tmp_path, fields, reason):
    archive(tmp_path)
    review = release_citations.load_review(tmp_path, "123")
    assert review.status == "verified"
    assert review.target_pmcid == "456"
    assert review.target_doi == "10.1234/review"
    assert review.bibliography_entries == review.identified_references == 1
    row = {"target_meta_pmid": "123", "pmid": "100", "label": "0", **fields}
    assert release_citations.check_label(row, review) == reason


def test_positive_requires_saved_elink_membership(tmp_path):
    archive(tmp_path)
    review = release_citations.load_review(tmp_path, 123)
    row = {"target_meta_pmid": "123", "label": 1, "pmid": "101"}
    assert release_citations.check_label(row, review) is None
    row["pmid"] = "102"
    assert release_citations.check_label(row, review) == "positive_missing_from_elink"


@pytest.mark.parametrize(("xml", "refs", "reason"), [
    (False, None, "missing_target_jats"),
    (True, "<back><ref-list><ref><label>1</label></ref></ref-list></back>", "no_usable_jats_bibliography"),
])
def test_missing_bibliography_disqualifies_review(tmp_path, xml, refs, reason):
    archive(tmp_path, xml=xml, refs=refs)
    review = release_citations.load_review(tmp_path, "123")
    assert review.status == "unavailable"
    assert review.reason == reason
    assert release_citations.check_label(
        {"target_meta_pmid": "123", "pmid": "101", "label": 1}, review
    ) == reason


@pytest.mark.parametrize(("article_pmid", "article_pmcid"), [("555", "456"), ("123", "555")])
def test_jats_must_belong_to_both_target_identifiers(tmp_path, article_pmid, article_pmcid):
    archive(tmp_path, article_pmid=article_pmid, article_pmcid=article_pmcid)
    with pytest.raises(ValueError, match="identity"):
        release_citations.load_review(tmp_path, "123")


def test_modified_snapshot_fails_closed(tmp_path):
    path = archive(tmp_path)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        release_citations.load_review(tmp_path, "123")


def test_target_jats_ignores_nonbibliography_and_uninformative_titles(tmp_path):
    archive(tmp_path, refs="""<body><sec><pub-id pub-id-type="pmid">102</pub-id></sec></body>
        <back><ref-list><ref><mixed-citation><article-title>Editorial</article-title>
        <ext-link xlink:href="https://pubmed.ncbi.nlm.nih.gov/988/"/>
        </mixed-citation></ref></ref-list></back>""")
    review = release_citations.load_review(tmp_path, "123")
    assert review.jats_pmids == {"988"}
    assert not review.jats_titles


def test_retracted_target_is_excluded_even_with_a_resolved_bibliography(tmp_path):
    archive(tmp_path)
    save_source(tmp_path, "details", ["123", True], json.dumps({
        "pmid": "123", "title": "An otherwise suitable systematic review",
        "reference_pmids": ["101"],
        "target_meta_article_types": "Journal Article; Retracted Publication; Systematic Review",
    }))
    review = release_citations.load_review(tmp_path, "123")
    assert review.status == "unavailable"
    assert review.reason == "ineligible_target_publication_type"


@pytest.mark.parametrize(("title", "types", "reason"), [
    ("RETRACTED: A candidate", ["Journal Article"], "retracted_or_withdrawn_candidate"),
    ("A candidate", ["Journal Article", "Retracted Publication"], "retracted_or_withdrawn_candidate"),
    ("A candidate", ["Retraction of Publication"], "retracted_or_withdrawn_candidate"),
    ("Withdrawal of consent in a cohort", ["Journal Article"], None),
])
def test_candidate_publication_exclusion_uses_exact_source_flags(tmp_path, title, types, reason):
    save_source(tmp_path, "pubmed", "456", json.dumps({"PMID": "456", "TI": title, "PT": types}))
    assert release_citations.candidate_publication_exclusion(tmp_path, "456") == reason


def test_linked_notice_flags_retraction_without_publication_type(tmp_path):
    save_source(tmp_path, "pubmed", "456", json.dumps({
        "PMID": "456", "TI": "A candidate", "PT": ["Journal Article"], "RIN": ["PMID: 457"],
    }))
    assert release_citations.candidate_publication_exclusion(tmp_path, "456") == "retracted_or_withdrawn_candidate"
