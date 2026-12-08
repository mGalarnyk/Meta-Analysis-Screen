"""Validate generated rows against scope decisions and source-order sidecars."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .generation_quality import BuildAudit
from .retrieval_core import _candidate_publication_bounds


def audit_rows(frame, directory):
    directory = Path(directory)
    audit = BuildAudit(directory)
    parsed, targets, candidates, questions = {}, {}, {}, {}
    target_dates, candidate_checks = {}, {}
    for line in (directory / "generation_audit.jsonl").open(encoding="utf-8"):
        event = json.loads(line)
        if event["event"] == "target_date_check":
            target_dates[event["pmid"]] = event
        if event["event"] == "candidate_crosscheck":
            candidate_checks[(event["target_meta_pmid"], event["pmid"])] = event
        if event["event"] == "parsed_article":
            parsed[event["pmid"]] = event
        if event["event"] == "scope_decision":
            stage, identity = event["stage"], event["identity"]
            if stage == "target":
                targets[identity] = event
            elif stage in {"candidate", "candidate_body", "candidate_evidence"}:
                candidates[tuple(identity)] = event
        if event["event"] == "llm_response" and event["stage"] == "question_fidelity":
            try:
                questions[event["identity"]] = json.loads(
                    event["sources"]["proposed_profile"]
                )["question"]
            except (KeyError, ValueError, TypeError):
                pass
    failures = []
    licenses = {}
    for _, row in frame.iterrows():
        pmid, target = str(row["pmid"]), str(row["target_meta_pmid"])
        reasons = []
        source = parsed.get(pmid)
        if not source:
            reasons.append("missing_parse_provenance")
        else:
            parse = source["parse"]
            ordered = "\n\n".join(block["text"] for block in parse["blocks"])
            if ordered != row["full_text"]:
                reasons.append("full_text_differs_from_source_order")
            if parse.get("missing_source_blocks"):
                reasons.append("source_content_missing")
            if any(
                w.get("reason") == "table_cells_unavailable"
                for w in parse.get("warnings", [])
            ):
                reasons.append("table_cells_unavailable")
            if source["pmcid"] != str(row["pmcid"]):
                reasons.append("pmcid_mismatch")
            for section in [
                "abstract",
                "introduction",
                "methods",
                "results",
                "discussion",
                "conclusion",
                "other",
            ]:
                expected = "\n\n".join(
                    b["text"] for b in parse["blocks"] if b["section"] == section
                )
                if str(row.get(section, "")) != expected:
                    reasons.append("section_source_mismatch:" + section)
            evidence = parse.get("licenses", [])
            # Conservative automatic publication allowlist; all other licenses
            # require a separately documented disposition before publication.
            allowed = any(
                re.fullmatch(
                    r"https?://creativecommons.org/(?:licenses/by/[\d.]+/?|publicdomain/zero/1.0/?)",
                    item.get("url", "").strip(),
                )
                for item in evidence
            )
            licenses[pmid] = {
                "pmid": pmid,
                "pmcid": str(row["pmcid"]),
                "doi": str(row.get("doi", "")),
                "title": str(row["title"]),
                "authors": str(row.get("authors", "")),
                "source_url": str(row.get("url", "")),
                "evidence": evidence,
                "publication_disposition": "allowlisted"
                if allowed
                else "review_required",
            }
        target_scope = targets.get(target, {})
        candidate_scope = candidates.get((target, pmid), {})
        if target_scope.get("decision") != "accept":
            reasons.append("target_scope_not_verified")
        if candidate_scope.get("decision") != "accept":
            reasons.append("candidate_scope_not_verified")
        for name, scope in [("target", target_scope), ("candidate", candidate_scope)]:
            population = scope.get("population", {})
            if population.get("status") not in {
                "human",
                "mixed_human",
            } or not population.get("quotes"):
                reasons.append(name + "_human_population_not_verified")
        date_check = target_dates.get(target, {})
        if (
            date_check.get("decision") != "accept"
            or date_check.get("selected_date") != row["target_meta_pub_date"]
        ):
            reasons.append("target_publication_boundary_not_verified")
        crosscheck = candidate_checks.get((target, pmid), {})
        mesh = {
            str(term).lstrip("*").split("/")[0]
            for term in crosscheck.get("mesh_terms", [])
        }
        if "Animals" in mesh and "Humans" not in mesh:
            reasons.append("candidate_indexed_non_human_only")
        bounds = _candidate_publication_bounds(row.to_dict())
        if (
            crosscheck.get("decision") != "accept"
            or not bounds["latest"]
            or bounds["latest"] > row["target_meta_pub_date"]
            or not crosscheck.get("pubmed_ceiling")
            or crosscheck["pubmed_ceiling"] > row["target_meta_pub_date"]
        ):
            reasons.append("candidate_temporal_provenance_not_verified")
        if questions.get(target) != row["research_question"]:
            reasons.append("question_not_grounded_profile")
        details = audit.load_source("details", [target, True])
        if details is None:
            reasons.append("missing_bibliography_source")
        else:
            cited = pmid in json.loads(details)["reference_pmids"]
            if cited != (str(row["label"]) == "1"):
                reasons.append("citation_label_mismatch")
        if reasons:
            failures.append(
                {"pmid": pmid, "target_meta_pmid": target, "reasons": reasons}
            )
    manifest = {
        "policy": "cc0_or_cc_by_explicit_license_url_otherwise_review",
        "papers": list(licenses.values()),
    }
    (directory / "license_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report = {
        "passed": not failures,
        "rows_checked": len(frame),
        "failures": failures,
        "license_review_required": sum(
            x["publication_disposition"] == "review_required" for x in licenses.values()
        ),
        "human_review_status": "pending",
    }
    (directory / "quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
