"""Verify frozen PubMed and JATS evidence for a local release candidate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from meta_screening.generation_quality import fingerprint


_RETRACTION_TYPES = {
    "retracted publication", "withdrawn publication", "retraction of publication", "expression of concern",
}
_TARGET_EXCLUSION_TYPES = _RETRACTION_TYPES | {
    "editorial", "published erratum", "clinical trial protocol", "study protocol",
}
_TARGET_EXCLUSION_JATS = {
    "editorial", "study-protocol", "protocol", "correction", "retraction", "expression-of-concern",
}
_WITHDRAWN_PREFIX = re.compile(
    r"^\s*(?:retracted|withdrawn)(?:\s+article)?\s*[:–—]", re.IGNORECASE
)


@dataclass(frozen=True)
class ReviewEvidence:
    status: str
    reason: str | None
    target_pmid: str
    target_pmcid: str = ""
    target_doi: str = ""
    elink_pmids: frozenset[str] = frozenset()
    jats_pmids: frozenset[str] = frozenset()
    jats_pmcids: frozenset[str] = frozenset()
    jats_dois: frozenset[str] = frozenset()
    jats_titles: frozenset[str] = frozenset()
    bibliography_entries: int = 0
    identified_references: int = 0
    publication_types: tuple[str, ...] = ()
    jats_article_type: str = ""


def normalize_pmid(value):
    value = str(value or "").strip()
    return value if re.fullmatch(r"[0-9]+", value) else ""


def normalize_pmcid(value):
    return normalize_pmid(str(value or "").strip().upper().removeprefix("PMC"))


def normalize_doi(value):
    value = unquote(str(value or "").strip()).casefold()
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value)
    return value if re.fullmatch(r"10\.\d{4,}/\S+", value) else ""


def normalize_title(value):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(value or "")).casefold())
    result = " ".join(words)
    return result if len(words) >= 6 and len(result) >= 30 else ""


def _source(sources, kind, identity):
    index = sources / f"{kind}-request-{fingerprint(identity)}.json"
    if not index.is_file():
        return None
    try:
        entry = json.loads(index.read_bytes())
        digest = entry["sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid checksum")
        if entry["path"] != f"{kind}-{digest}.data":
            raise ValueError("invalid source path")
        content = (sources / entry["path"]).read_bytes()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid saved source index {index}: {exc}") from exc
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Saved source checksum mismatch: {index}")
    return content


def _json_source(sources, kind, identity):
    data = _source(sources, kind, identity)
    if data is None:
        return None
    try:
        value = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"Invalid {kind} JSON for {identity}") from exc
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"Invalid {kind} response for {identity}")
    return value


def _medline_publication_types(pubmed, pmid):
    types = pubmed.get("PT", [])
    if not isinstance(types, list) or any(not isinstance(item, str) for item in types):
        raise ValueError(f"Invalid saved MEDLINE publication types for {pmid}")
    return {item.strip().casefold() for item in types}


def _retracted_or_withdrawn(publication_types, title, linked_retraction):
    return bool(
        _RETRACTION_TYPES.intersection(publication_types) or _WITHDRAWN_PREFIX.match(title) or linked_retraction
    )


def candidate_publication_exclusion(sources: Path, pmid: str) -> str | None:
    """Check explicit retraction or withdrawal in the saved candidate MEDLINE record."""
    pmid = normalize_pmid(pmid)
    if not pmid:
        raise ValueError("A numeric candidate PMID is required")
    pubmed = _json_source(Path(sources), "pubmed", pmid)
    if pubmed is None:
        return "missing_candidate_pubmed"
    if normalize_pmid(pubmed.get("PMID")) != pmid:
        raise ValueError(f"Saved candidate MEDLINE identity mismatch for {pmid}")
    if _retracted_or_withdrawn(
        _medline_publication_types(pubmed, pmid), pubmed.get("TI") or "", pubmed.get("RIN"),
    ):
        return "retracted_or_withdrawn_candidate"
    return None


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]


def _children(element, tag):
    return (node for node in element if _tag(node) == tag)


def _article_ids(article):
    return {
        item.get("pub-id-type", "").casefold(): "".join(item.itertext()).strip()
        for front in _children(article, "front")
        for meta in _children(front, "article-meta")
        for item in _children(meta, "article-id")
    }


def _links(node):
    """Recognize standard source URLs embedded in citations."""
    href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("href") or "".join(node.itertext()).strip()
    try:
        url = urlsplit(href)
    except ValueError:
        return None, ""
    host = (url.hostname or "").casefold()
    if host in {"doi.org", "dx.doi.org"}:
        return "doi", normalize_doi(href)
    if host in {"pubmed.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"}:
        match = re.fullmatch(r"/(?:pubmed/)?([0-9]+)/?", url.path)
        if match:
            return "pmid", match.group(1)
    if host in {"pmc.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"}:
        match = re.fullmatch(r"/(?:pmc/)?articles/PMC([0-9]+)/?", url.path, re.IGNORECASE)
        if match:
            return "pmcid", match.group(1)
    return None, ""


def _reference_ids(ref):
    normalize = {
        "pmid": normalize_pmid, "doi": normalize_doi,
        "pmcid": normalize_pmcid, "pmc": normalize_pmcid,
    }
    for node in ref.iter():
        tag = _tag(node)
        if tag == "pub-id":
            kind = node.get("pub-id-type", "").casefold()
            if kind in normalize:
                yield "pmcid" if kind == "pmc" else kind, normalize[kind]("".join(node.itertext()))
        elif tag == "article-title":
            yield "title", normalize_title("".join(node.itertext()))
        elif tag in {"ext-link", "uri"}:
            yield _links(node)


def _bibliography(article):
    def references(node, in_list=False):
        tag = _tag(node)
        if tag in {"sub-article", "response"}:
            return
        if tag == "ref" and in_list:
            yield node
            return
        for child in node:
            yield from references(child, in_list or tag == "ref-list")

    collected = {key: set() for key in ("pmid", "pmcid", "doi", "title")}
    total = usable = 0
    for ref in references(article):
        total += 1
        identifiers = [(kind, value) for kind, value in _reference_ids(ref) if value]
        usable += bool(identifiers)
        for kind, value in identifiers:
            collected[kind].add(value)
    return total, usable, collected


def load_review(sources: Path, target: str) -> ReviewEvidence:
    """Load a review whose saved bibliographies and identifiers can be checked."""
    sources = Path(sources)
    target = normalize_pmid(target)
    if not target:
        raise ValueError("A numeric target PMID is required")
    details = _json_source(sources, "details", [target, True])
    if details is None:
        return ReviewEvidence("unavailable", "missing_target_details", target)
    if normalize_pmid(details.get("pmid")) != target:
        raise ValueError(f"Saved PubMed details identity mismatch for {target}")
    references = details.get("reference_pmids")
    if not isinstance(references, list) or any(not normalize_pmid(ref) for ref in references):
        raise ValueError(f"Invalid saved ELink bibliography for {target}")
    metadata = {
        "elink_pmids": frozenset(map(normalize_pmid, references)),
        "target_doi": normalize_doi(details.get("doi")),
        "publication_types": tuple(filter(None, map(str.strip, details.get("target_meta_article_types", "").split(";")))),
    }
    pubmed = _json_source(sources, "pubmed", target) or {}
    if pubmed.get("PMID") and normalize_pmid(pubmed["PMID"]) != target:
        raise ValueError(f"Saved MEDLINE identity mismatch for {target}")
    publication_types = {item.casefold() for item in metadata["publication_types"]}
    publication_types.update(_medline_publication_types(pubmed, target))
    pmcid = normalize_pmcid(pubmed.get("PMC"))
    if not pmcid:
        candidates = {
            normalize_pmcid(item.split()[0]) for field in ("AID", "OID")
            for item in pubmed.get(field, []) if item.startswith("PMC")
        } - {""}
        if len(candidates) > 1:
            raise ValueError(f"Conflicting saved PMC identity for {target}")
        pmcid = next(iter(candidates), "")
    title = pubmed.get("TI") or details.get("title") or ""
    if _TARGET_EXCLUSION_TYPES & publication_types or _retracted_or_withdrawn(
        publication_types, title, pubmed.get("RIN"),
    ):
        return ReviewEvidence("unavailable", "ineligible_target_publication_type", target, pmcid, **metadata)
    xml = _source(sources, "pmc", [pmcid]) if pmcid else None
    if xml is None:
        return ReviewEvidence("unavailable", "missing_target_jats", target, pmcid, **metadata)
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid saved JATS for {target}") from exc
    articles = [root] if _tag(root) == "article" else list(_children(root, "article"))
    exact = []
    for article in articles:
        identifiers = _article_ids(article)
        xml_pmcid = normalize_pmcid(identifiers.get("pmcid") or identifiers.get("pmc"))
        if normalize_pmid(identifiers.get("pmid")) == target and xml_pmcid == pmcid:
            exact.append((article, identifiers))
    if len(exact) != 1:
        raise ValueError(f"Saved JATS target PMID/PMCID identity mismatch for {target}")
    article, identifiers = exact[0]
    xml_doi = normalize_doi(identifiers.get("doi"))
    if xml_doi and metadata["target_doi"] and xml_doi != metadata["target_doi"]:
        raise ValueError(f"Saved JATS target DOI identity mismatch for {target}")
    metadata["target_doi"] = xml_doi or metadata["target_doi"]
    jats_article_type = article.get("article-type", "")
    if jats_article_type.strip().casefold() in _TARGET_EXCLUSION_JATS:
        return ReviewEvidence(
            "unavailable", "ineligible_target_publication_type", target, pmcid,
            jats_article_type=jats_article_type, **metadata,
        )
    total, usable, ids = _bibliography(article)
    reason = "no_usable_jats_bibliography" if not usable else None
    return ReviewEvidence(
        "unavailable" if reason else "verified", reason, target, pmcid, **metadata,
        jats_pmids=frozenset(ids["pmid"]), jats_pmcids=frozenset(ids["pmcid"]),
        jats_dois=frozenset(ids["doi"]), jats_titles=frozenset(ids["title"]),
        bibliography_entries=total, identified_references=usable,
        jats_article_type=jats_article_type,
    )


def check_label(row: Mapping, review: ReviewEvidence) -> str | None:
    """Return a stable exclusion reason for a conflicting or unsupported label."""
    if review.status != "verified":
        return review.reason or "unverified_target_bibliography"
    if normalize_pmid(row.get("target_meta_pmid")) != review.target_pmid:
        return "row_target_identity_mismatch"
    pmid = normalize_pmid(row.get("pmid"))
    pmcid = normalize_pmcid(row.get("pmcid"))
    doi = normalize_doi(row.get("doi"))
    if not pmid:
        return "missing_candidate_pmid"
    if pmid == review.target_pmid or (pmcid and pmcid == review.target_pmcid) or (doi and doi == review.target_doi):
        return "candidate_is_target"
    label = str(row.get("label"))
    if label == "1":
        return None if pmid in review.elink_pmids else "positive_missing_from_elink"
    if label != "0":
        return "invalid_citation_label"
    if pmid in review.elink_pmids:
        return "elink_cited_as_negative"
    for kind, value, identifiers in (
        ("pmid", pmid, review.jats_pmids),
        ("pmcid", pmcid, review.jats_pmcids),
        ("doi", doi, review.jats_dois),
        ("title", normalize_title(row.get("title")), review.jats_titles),
    ):
        if value and value in identifiers:
            return f"jats_cited_{kind}"
    return None
