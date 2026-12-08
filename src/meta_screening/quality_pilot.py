"""Generate an auditable development pilot without creating evaluation splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml

from . import dataset_builder as builder
from . import retrieval_core as core
from .excel_exports import RELEASE_COLUMNS
from .generation_quality import BuildAudit, ScopeVerifier, fingerprint
from .llm_cache import LLMCache
from .ordered_article import PARSER_VERSION
from .prepare_dataset import _add_benchmark_usable_columns, _normalize_candidate_dates
from .text_fields import add_llama3_token_counts, add_merged_text_fields

REVIEW_FIELDS = [
    "target_topic_fit",
    "question_fidelity",
    "candidate_topic_fit",
    "candidate_review_fit",
    "candidate_question_fit",
    "section_assignment",
    "full_text_order",
    "content_complete",
    "identity",
    "citation_membership",
    "publication_date",
    "temporal_eligibility",
    "captions",
    "ancillary_content",
    "overall",
    "notes",
]


def inspect_recorded_reviews(run, target_pmids, candidate_pmids=()):
    """Inspect a bounded set of identities using saved sources and decisions."""
    targets = dict.fromkeys(map(str, target_pmids))
    candidates = dict.fromkeys(map(str, candidate_pmids))
    identities = set(targets) | set(candidates)
    if not targets or any(re.fullmatch(r"[0-9]{1,12}", value) is None for value in identities):
        raise ValueError("Supply numeric target and candidate PMIDs.")
    splits = Path(run) / "splits"
    directory = splits / "quality"
    if not (directory / "sources").is_dir():
        raise ValueError(f"Saved source snapshots are unavailable in {directory}.")
    audit = BuildAudit(directory, replay=True)

    def read_saved(kind, identity):
        pointer = audit.sources / f"{kind}-request-{fingerprint(identity)}.json"
        return json.loads(audit.load_source(kind, identity)) if pointer.is_file() else None

    checkpoint = {}
    with (splits / "checkpoint/progress.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("target_pmid") in targets:
                checkpoint[event["target_pmid"]] = event
    decisions = {pmid: [] for pmid in targets}
    recorded_candidates = {pmid: [] for pmid in candidates}
    with (directory / "generation_audit.jsonl").open("rb") as handle:
        for line in handle:
            if not line.startswith((b'{"event": "scope_decision"', b'{"event": "profile_rejected"',
                                    b'{"event": "parsed_article"')):
                continue
            event = json.loads(line)
            identity = event.get("identity")
            if isinstance(identity, str) and identity in decisions:
                decisions[identity].append({
                    key: event[key] for key in ("event", "stage", "decision", "reason", "detail") if key in event
                })
            if event.get("event") == "parsed_article" and event.get("pmid") in candidates:
                events = recorded_candidates[event["pmid"]]
                dates = event.get("dates")
                if dates and dates not in events:
                    events.append(dates)

    dates_by_pmid = {pmid: [] for pmid in identities}
    date_pattern = re.compile(
        rb">\s*(?:" + b"|".join(pmid.encode() for pmid in sorted(identities)) + rb")\s*</(?:[\w.-]+:)?article-id\s*>"
    )
    for snapshot in sorted(audit.sources.glob("pmc-*.data")):
        content = snapshot.read_bytes()
        if not date_pattern.search(content):
            continue
        digest = hashlib.sha256(content).hexdigest()
        if snapshot.name != f"pmc-{digest}.data":
            raise ValueError(f"Saved PMC snapshot checksum mismatch: {snapshot}")
        for article in core._split_articles(content):
            value = core._extract_metadata(article)
            pmid = value["pmid"]
            if pmid not in dates_by_pmid:
                continue
            date = {
                "date": value["pub_date"],
                "precision": value["pub_date_precision"],
                "events": value.get("_date_evidence"),
            }
            if not any(all(item[key] == val for key, val in date.items()) for item in dates_by_pmid[pmid]):
                dates_by_pmid[pmid].append({**date, "source_sha256": digest})

    reference_lists = {}
    for pmid in targets:
        pubmed = read_saved("pubmed", pmid) or {}
        detail = read_saved("details", [pmid, True])
        refs = set((detail or {}).get("reference_pmids", ()))
        reference_lists[pmid] = refs
        previous = checkpoint.get(pmid, {})
        targets[pmid] = {
            "title": pubmed.get("TI"),
            "topic": previous.get("topic_id"),
            "recorded_status": previous.get("status"),
            "recorded_dates": read_saved("target_dates", pmid),
            "medline_dates": {key: pubmed[key] for key in ("DEP", "DP") if key in pubmed},
            "current_jats_dates": dates_by_pmid[pmid],
            "reference_count": len(refs) if detail is not None else None,
            "verification": decisions[pmid],
            "negative_collection": previous.get("negative_collection"),
        }
    for pmid in candidates:
        candidates[pmid] = {
            "cited_by_targets": [target for target, refs in reference_lists.items() if pmid in refs],
            "recorded_jats_dates": recorded_candidates[pmid],
            "current_jats_dates": dates_by_pmid[pmid],
        }
    return {"targets": targets, "candidates": candidates}


def write_review_materials(sample, out, audit):
    """Write source-complete HTML and contextual, blank human judgments."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sample = sample.fillna("").astype(str)
    with (out / "adjudication.csv").open("w", newline="", encoding="utf-8") as handle:
        context = [
            "topic_id",
            "topic_name",
            "meta_id",
            "target_meta_pmid",
            "target_meta_title",
            "pmid",
            "title",
            "label",
            "pmcid",
            "research_question",
            "topic_research_question",
        ]
        if "debug_split" in sample.columns:
            context.insert(0, "debug_split")
        keys = [
            "review_id",
            *context,
            "candidate_pubmed_url",
            "target_pubmed_url",
            *REVIEW_FIELDS,
        ]
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for i, (_, row) in enumerate(sample.iterrows(), start=1):
            writer.writerow(
                {
                    "review_id": i,
                    **{k: row[k] for k in context},
                    "candidate_pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{row.pmid}/",
                    "target_pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{row.target_meta_pmid}/",
                }
            )
    pages = []
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        details_bytes = audit.load_source("details", [row.target_meta_pmid, True])
        details = json.loads(details_bytes) if details_bytes else {}
        date_bytes = audit.load_source("target_dates", row.target_meta_pmid)
        target_dates = json.loads(date_bytes) if date_bytes else {}
        esc = html.escape
        pages.append(
            f'<article id="row-{i}"><h2>{i}. {esc(row.title)}</h2>'
            f"<p>Assigned topic: {esc(row.topic_name)} ({esc(row.topic_id)}) | "
            f"Candidate PMID {esc(row.pmid)} | Citation label {esc(row.label)}</p>"
            f'<p><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC{esc(row.pmcid)}/">Candidate source HTML/PDF</a> | '
            f'<a href="https://pubmed.ncbi.nlm.nih.gov/{esc(row.target_meta_pmid)}/">Target review</a></p>'
            f"<h3>Target review</h3><p>{esc(row.target_meta_title)}</p><pre>{esc(details.get('abstract', ''))}</pre>"
            f"<h3>Generated question</h3><p>{esc(row.research_question)}</p>"
            f"<p>Candidate publication: {esc(row.pub_date)} ({esc(row.pub_date_precision)}); "
            f"target publication boundary: {esc(row.target_meta_pub_date)} "
            f"({esc(target_dates.get('precision', details.get('target_meta_pub_date_precision', '')))})</p>"
            f"<h3>Full text in source order</h3><pre>{esc(row.full_text)}</pre>"
            + "".join(
                f"<details><summary>{key}</summary><pre>{esc(row[key])}</pre></details>"
                for key in core.SECTION_KEYS
            )
            + "</article>"
        )
    (out / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Generation quality review</title>'
        "<style>body{max-width:1000px;margin:40px auto;font:17px/1.55 system-ui;padding:0 24px}pre{white-space:pre-wrap;"
        "overflow-wrap:anywhere;font:16px/1.6 Georgia}article{border-top:2px solid #bbb;margin-top:60px}summary{cursor:pointer}"
        "nav{display:flex;gap:12px;flex-wrap:wrap}</style>"
        f"<h1>{len(sample)}-row generation quality review</h1>"
        "<p>Human judgments are pending. Text below is untruncated. Use the source links to verify it.</p><nav>"
        + "".join(f'<a href="#row-{i + 1}">{i + 1}</a>' for i in range(len(sample)))
        + "</nav>"
        + "".join(pages),
        encoding="utf-8",
    )


def load_priority_targets(directory, topic_ids):
    """Use earlier development target IDs for revalidation, never its labels."""
    state_file = Path(directory) / "state.json"
    content = state_file.read_bytes()
    state = json.loads(content)
    targets = {topic_id: [] for topic_id in topic_ids}
    for item in state["accepted"]:
        topic_id, pmid = item["topic_id"], item["pmid"]
        if (
            topic_id not in targets
            or not isinstance(pmid, str)
            or not pmid.isascii()
            or not pmid.isdigit()
        ):
            raise ValueError("Invalid priority target identity")
        if pmid not in targets[topic_id]:
            targets[topic_id].append(pmid)
    return targets, hashlib.sha256(content).hexdigest()


def sample_review(frame, rows=25, seed=42):
    """Balance topics and labels while representing at least three reviews/topic."""
    topics = sorted(frame.topic_id.unique())
    if rows < 6 * len(topics):
        raise ValueError("Need at least six review rows per topic")
    rng = random.Random(seed)
    selected = []
    used_pmids = set()
    for i, topic in enumerate(topics):
        quota = rows // len(topics) + (i < rows % len(topics))
        part = frame[frame.topic_id == topic]
        metas = sorted(part.meta_id.unique(), key=str)
        rng.shuffle(metas)
        if len(metas) < 3:
            raise ValueError(
                f"Pilot has fewer than three accepted target reviews for {topic}"
            )
        chosen = []
        for meta_id in metas[:3]:
            for label in ["0", "1"]:
                candidates = part[
                    (part.meta_id == meta_id) & (part.label.astype(str) == label)
                ]
                choices = [
                    idx
                    for idx in candidates.index
                    if str(frame.loc[idx, "pmid"]) not in used_pmids
                ]
                if not choices:
                    raise ValueError(
                        "Cannot sample both labels without duplicate candidate papers"
                    )
                idx = rng.choice(sorted(choices))
                chosen.append(idx)
                used_pmids.add(str(frame.loc[idx, "pmid"]))
        while len(chosen) < quota:
            counts = frame.loc[chosen, "meta_id"].value_counts()
            candidates = [
                idx
                for idx in part.index
                if str(frame.loc[idx, "pmid"]) not in used_pmids
                and counts.get(frame.loc[idx, "meta_id"], 0) < 3
            ]
            if not candidates:
                raise ValueError("Insufficient diverse review sample")
            idx = rng.choice(sorted(candidates))
            chosen.append(idx)
            used_pmids.add(str(frame.loc[idx, "pmid"]))
        selected.extend(chosen)
    return frame.loc[selected].reset_index(drop=True)


def write_bundle(frame, out, audit, *, rows, seed, tokenizer):
    sample = sample_review(frame, rows, seed)
    sample = _normalize_candidate_dates(sample)
    sample = _add_benchmark_usable_columns(sample)
    sample = add_merged_text_fields(sample)
    sample["article_type_norm"] = sample.article_type.str.lower()
    from .prepare_dataset import _candidate_is_evidence_synthesis

    sample["candidate_is_evidence_synthesis"] = sample.apply(
        _candidate_is_evidence_synthesis, axis=1
    )
    sample = add_llama3_token_counts(sample, tokenizer, batch_size=8)
    missing = set(RELEASE_COLUMNS) - set(sample.columns)
    if missing:
        raise ValueError(f"Pilot is missing canonical fields: {sorted(missing)}")
    sample = sample[RELEASE_COLUMNS].fillna("").astype(str)
    sample.to_csv(out / "review_25.csv", index=False)
    # Same nullable-string canonical schema as a full release.
    from .release_artifacts import csv_to_canonical_parquet

    csv_to_canonical_parquet(out / "review_25.csv", out / "review_25.parquet")
    write_review_materials(sample, out, audit)
    manifest = {
        "status": "awaiting_manual_review",
        "rows": len(sample),
        "seed": seed,
        "schema_columns": len(RELEASE_COLUMNS),
        "parser_version": PARSER_VERSION,
        "topic_counts": sample.topic_id.value_counts().to_dict(),
        "label_counts": sample.label.value_counts().to_dict(),
        "development_target_pmids": sorted(frame.target_meta_pmid.unique()),
        "development_candidate_pmids": sorted(frame.pmid.unique()),
        "files": {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in [
                "review_25.csv",
                "review_25.parquet",
                "adjudication.csv",
                "review.html",
            ]
        },
    }
    (out / "review_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def run(args):
    out = Path(args.out)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if not cfg.get("generation_quality", {}).get("enabled"):
        raise ValueError("Pilot requires enabled generation quality gates")
    builder._require_config(cfg)
    targeted = list(dict.fromkeys(getattr(args, "target_pmid", ())))
    if targeted and (
        len(cfg["topics"]) != 1
        or len(targeted) > args.max_targets_per_topic
        or any(not isinstance(pmid, str) or re.fullmatch(r"[0-9]{1,12}", pmid) is None for pmid in targeted)
    ):
        raise ValueError("Explicit target diagnosis requires one topic and valid PMIDs within the review cap.")
    out.mkdir(parents=True, exist_ok=True)
    generation = builder._apply_config_to_core(cfg)
    import ollama

    name = (
        generation["model"]
        if ":" in generation["model"]
        else generation["model"] + ":latest"
    )
    generation["model_digest"] = next(
        (
            m.get("digest")
            for m in ollama.list().get("models", [])
            if m.get("model", m.get("name")) == name
        ),
        None,
    )
    if cfg["llm"].get("expected_digest") not in (None, generation["model_digest"]):
        raise ValueError(
            "Installed generation model digest differs from the historical profile"
        )
    if not generation["model_digest"]:
        raise ValueError("Cannot pin generation model")
    from .provenance import _package_code_sha256

    priority_run = getattr(args, "prioritize_run", None)
    priority, priority_hash = (
        load_priority_targets(priority_run, [t["topic_id"] for t in cfg["topics"]])
        if priority_run
        else ({}, None)
    )
    identity = {
        "config": cfg,
        "generation": generation,
        "code_sha256": _package_code_sha256()[1],
        "seed": args.seed,
        "rows": args.rows,
        "max_targets_per_topic": args.max_targets_per_topic,
        "accepted_targets_per_topic": args.accepted_targets_per_topic,
        "exclusions": {
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in args.exclude
        },
    }
    stop_at_minimum = getattr(args, "stop_at_minimum_nonrefs", False)
    identity["stop_at_minimum_nonrefs"] = stop_at_minimum
    if targeted:
        identity["explicit_diagnostic_pmids"] = targeted
    if priority_run:
        identity["priority_source"] = {
            "directory": str(priority_run),
            "state_sha256": priority_hash,
            "targets": priority,
        }
    run_file = out / "run_manifest.json"
    if run_file.exists() and json.loads(run_file.read_text()) != identity:
        raise ValueError(
            "Pilot resume configuration/code mismatch; use a new output directory"
        )
    run_file.write_text(json.dumps(identity, indent=2))
    (out / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    audit = BuildAudit(out / "quality")
    core.BUILD_AUDIT = audit
    cache = LLMCache(out / "llm_cache.jsonl")
    core.load_oa_index(csv_path=cfg["paths"]["oa_file_list"], auto_download=False)
    if not core._oa_index_loaded:
        raise ValueError("OA index is required")
    excluded_targets, excluded_candidates = set(), set()
    from .config_inputs import manifest_bytes

    for value in cfg.get("generation_quality", {}).get("development_manifests", []):
        manifest = json.loads(manifest_bytes(str(value)))
        excluded_targets.update(str(p) for p in manifest["development_target_pmids"])
        excluded_candidates.update(
            str(p) for p in manifest["development_candidate_pmids"]
        )
    for source in args.exclude:
        path = Path(source)
        if path.suffix == ".parquet":
            old = pd.read_parquet(path, columns=["target_meta_pmid", "pmid"])
        else:
            old = pd.read_csv(
                path, dtype=str, encoding="utf-8", encoding_errors="replace"
            )
        excluded_targets.update(old.target_meta_pmid.astype(str))
        excluded_candidates.update(old.pmid.astype(str))
    audit.record(
        "development_exclusions",
        targets=sorted(excluded_targets),
        candidates=sorted(excluded_candidates),
    )
    state_path = out / "state.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"attempted": [], "accepted": [], "next_meta_id": 1}
    )
    raw = out / "pilot_raw.csv"
    outcomes = state.setdefault("diagnostic_outcomes", {}) if targeted else None
    shortfalls = []
    for topic in cfg["topics"]:
        count = sum(item["topic_id"] == topic["topic_id"] for item in state["accepted"])
        if targeted:
            targets = targeted
        else:
            query = builder._with_target_date_filter(
                topic["target_meta_query"], cfg["dataset"]["target_meta_cutoff"]
            )
            search_identity = [topic["topic_id"], query, args.max_targets_per_topic]
            saved = audit.load_source("search", search_identity)
            targets = (
                json.loads(saved)
                if saved
                else core.search_meta_analyses(args.max_targets_per_topic, [query])
            )
            if saved is None:
                audit.save_source("search", search_identity, json.dumps(targets))
            random.Random(args.seed).shuffle(targets)
            prioritized = [
                pmid for pmid in priority.get(topic["topic_id"], []) if pmid in targets
            ]
            targets = prioritized + [pmid for pmid in targets if pmid not in prioritized]
        for pmid in targets:
            if not targeted and count >= args.accepted_targets_per_topic:
                break
            if pmid in state["attempted"]:
                continue
            if pmid in excluded_targets:
                if targeted:
                    outcomes[pmid] = {"status": "excluded_target"}
                continue
            details = core.get_paper_details(pmid)
            if not details:
                audit.record("target_unavailable", pmid=pmid)
                if targeted:
                    outcomes[pmid] = {"status": "target_unavailable"}
                continue
            gate = ScopeVerifier(
                topic, core.call_llama3, cache, generation["model"], audit, generation
            )
            meta_id = state["next_meta_id"]
            rows = []
            text = details["title"] + "\n" + details.get("abstract", "")
            affordable = (
                len(details["reference_pmids"]) >= core.MIN_REFS_TOTAL
                and sum(
                    p in core._oa_index and p not in excluded_candidates
                    for p in details["reference_pmids"]
                )
                >= core.MIN_USABLE_REFS
            )
            diagnostics = builder._title_gate_diagnostics(topic, text)
            audit.record(
                "target_precheck",
                pmid=pmid,
                topic_id=topic["topic_id"],
                sufficient_oa_references=affordable,
                topic_gate=diagnostics,
            )
            collection = {}
            scope = gate.target(details) if affordable and diagnostics["accepted"] else None
            if scope and scope["decision"] == "accept":
                rows = core.process_meta_analysis(
                    meta_id,
                    pmid,
                    timeout_seconds=cfg["retrieval"]["timeout"],
                    batch_size=cfg["retrieval"]["batch_size"],
                    target_meta_cutoff=cfg["dataset"]["target_meta_cutoff"],
                    details=details,
                    verifier=gate,
                    cache=cache,
                    excluded_candidates=excluded_candidates,
                    stop_at_minimum_nonrefs=stop_at_minimum,
                    collection_report=collection if targeted else None,
                )
            # Exclude development and held-out candidate identities only from
            # the audit pool; never relabel citations or use their text to tune.
            rows = [
                row
                for row in rows
                if str(row[core.CSV_HEADER.index("pmid")]) not in excluded_candidates
            ]
            accepted = bool(rows and {row[-1] for row in rows} == {0, 1})
            if accepted:
                target_dir = out / "targets"
                target_dir.mkdir(exist_ok=True)
                target_file = target_dir / f"{pmid}.csv"
                temporary = target_file.with_suffix(".tmp")
                with temporary.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(builder.CSV_HEADER)
                    writer.writerows(
                        builder._insert_topic_columns(row, topic, generation["model"])
                        for row in rows
                    )
                temporary.replace(target_file)
                state["accepted"].append(
                    {"pmid": pmid, "topic_id": topic["topic_id"], "meta_id": meta_id}
                )
                count += 1
            if targeted:
                outcomes[pmid] = {
                    "status": "accepted" if accepted else "rejected",
                    "source_date": details.get("target_meta_pub_date"),
                    "date_precision": details.get("target_meta_pub_date_precision"),
                    "date_source": details.get("target_meta_pub_date_source"),
                    "topic_gate": diagnostics,
                    "sufficient_oa_references": affordable,
                    "target_scope": scope,
                    "negative_collection": collection,
                    "pair_count": len(rows) if accepted else 0,
                }
            state["attempted"].append(pmid)
            state["next_meta_id"] += 1
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2))
            tmp.replace(state_path)
            print(
                f"Pilot {topic['topic_id']}: {count}/{args.accepted_targets_per_topic} accepted target reviews",
                flush=True,
            )
        if count < args.accepted_targets_per_topic:
            shortfalls.append(
                f"{topic['topic_id']}: {count}/{args.accepted_targets_per_topic}"
            )
    if targeted:
        passed = any(item["status"] == "accepted" for item in outcomes.values())
        result = {
            "scope": "explicit_review_diagnostic",
            "passed": passed,
            "topic": cfg["topics"][0]["topic_id"],
            "targets": outcomes,
        }
        report = out / "target_diagnostics.json"
        report.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Target diagnostics: {report}", flush=True)
        return 0 if passed else 2
    if shortfalls:
        raise RuntimeError(
            "Insufficient qualified target reviews: "
            + "; ".join(shortfalls)
            + ". All topics were attempted. Inspect audit; do not weaken quality gates."
        )
    frame = pd.concat(
        [
            pd.read_csv(
                out / "targets" / f"{item['pmid']}.csv",
                dtype=str,
                keep_default_na=False,
            )
            for item in state["accepted"]
        ],
        ignore_index=True,
    )
    frame.to_csv(raw, index=False)
    from .quality_audit import audit_rows

    quality = audit_rows(frame, out / "quality")
    if not quality["passed"]:
        raise ValueError(f"Pilot source verification failed: {quality['failures'][:3]}")
    report = write_bundle(
        frame, out, audit, rows=args.rows, seed=args.seed, tokenizer=args.tokenizer
    )
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-targets-per-topic", type=int, default=30)
    parser.add_argument("--accepted-targets-per-topic", type=int, default=3)
    parser.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--target-pmid", action="append", default=[],
                        help="Diagnose explicit reviews in a single-topic config; repeatable.")
    parser.add_argument(
        "--prioritize-run",
        help="Revalidate target IDs from an earlier development pilot first.",
    )
    parser.add_argument(
        "--stop-at-minimum-nonrefs",
        action="store_true",
        help="Stop the development pool at the verified uncited minimum; production defaults are unchanged.",
    )
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
