#!/usr/bin/env python3
"""Config-driven multi-topic dataset builder.

This dataset builder keeps the working retrieval/parsing implementation, but adds:
  * YAML config;
  * configurable Ollama model;
  * one or multiple topic/research-question definitions;
  * topic columns in the raw CSV;
  * one raw dataset followed by topic-aware train/validation/test splitting.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: pyyaml. Install with `pip install pyyaml` "
        "or add `pyyaml` to requirements.txt."
    ) from exc

from . import retrieval_core as core
from .generation_quality import BuildAudit, ScopeVerifier, QUALITY_VERSION, TEMPORAL_POLICY
from .config_inputs import manifest_bytes
from .llm_cache import LLMCache
from .progress_ledger import ProgressLedger

def _norm_gate_text(value: str) -> str:
    return " ".join(str(value or "").lower().replace("-", " ").split())


def _as_phrase_list(values) -> list[str]:
    if not values:
        return []
    out = []
    seen = set()
    for value in values:
        phrase = _norm_gate_text(value)
        if phrase and phrase not in seen:
            seen.add(phrase)
            out.append(phrase)
    return out


def _topic_terms_from_groups(topic: dict) -> list[str]:
    terms = []
    for group in topic.get("topic_term_groups", []) or []:
        if isinstance(group, list):
            terms.extend(group)
    return _as_phrase_list(terms)


def _phrase_in_norm_text(phrase: str, text_norm: str) -> bool:
    """Boundary-aware phrase match on normalized text.

    Prevents short terms like "rat" from matching inside "stratification",
    "comparative", "trial", etc.
    """
    phrase_norm = _norm_gate_text(phrase)
    if not phrase_norm:
        return False

    # Match phrase as a sequence of complete normalized tokens.
    pattern = r"(?<!\w)" + re.escape(phrase_norm) + r"(?!\w)"
    return re.search(pattern, text_norm) is not None


def _title_gate_diagnostics(topic: dict, title: str) -> dict:
    title_norm = _norm_gate_text(title)

    required_terms = _as_phrase_list(topic.get("target_title_required_any", []))
    excluded_terms = _as_phrase_list(topic.get("target_title_exclude_any", []))
    topic_terms = _topic_terms_from_groups(topic)

    required_hits = [t for t in required_terms if _phrase_in_norm_text(t, title_norm)]
    topic_term_hits = [t for t in topic_terms if _phrase_in_norm_text(t, title_norm)]
    excluded_hits = [t for t in excluded_terms if _phrase_in_norm_text(t, title_norm)]

    groups = topic.get("required_concept_groups", [])
    group_matches = [[term for term in group if _phrase_in_norm_text(term, title_norm)] for group in groups]
    accepted = (all(group_matches) if groups else (bool(required_hits) or bool(topic_term_hits))) and not bool(excluded_hits)

    if excluded_hits:
        reason = "matched_exclusion_term"
    elif groups and not all(group_matches):
        reason = "missing_required_concept_group"
    elif not groups and not required_hits and not topic_term_hits:
        reason = "no_required_or_topic_term_match"
    else:
        reason = "accepted"

    return {
        "accepted": accepted,
        "reason": reason,
        "required_hits": required_hits,
        "topic_term_hits": topic_term_hits,
        "excluded_hits": excluded_hits,
        "required_terms_count": len(required_terms),
        "topic_terms_count": len(topic_terms),
        "excluded_terms_count": len(excluded_terms),
    }



TOPIC_KEYS = [
    "topic_id",
    "topic_name",
    "topic_research_question",
    "topic_query",
    "llm_model",
]

CSV_HEADER = ["meta_id"] + TOPIC_KEYS + core.CSV_HEADER[1:]

TASK_DEFINITION = "citation_conditioned_relevance_prioritization"
POSITIVE_LABEL_DEFINITION = "successfully resolved paper cited by the target review"
NEGATIVE_LABEL_DEFINITION = (
    "temporally eligible PubMed hard negative not cited by the target review"
)


def _load_config(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config is empty or invalid: {path}")
    return cfg


def _require_config(cfg: Dict[str, Any]) -> None:
    required_top = ["paths", "llm", "retrieval", "split", "topics"]
    missing = [k for k in required_top if k not in cfg]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    from .execution import verification_workers
    verification_workers(cfg)
    quality = cfg.get("generation_quality", {})
    if quality.get("enabled"):
        if quality.get("version") != QUALITY_VERSION or quality.get("temporal_policy") != TEMPORAL_POLICY:
            raise ValueError("Unsupported generation-quality version or temporal policy")
        if not quality.get("development_manifests"):
            raise ValueError("Quality generation requires its exact development exclusion manifest")
        for value in quality["development_manifests"]:
            manifest_bytes(str(value))
        for key in ("provider", "model", "temperature", "seed"):
            if key not in cfg.get("llm", {}):
                raise ValueError(f"Quality generation requires explicit llm.{key}")

    if not cfg["topics"]:
        raise ValueError("Config must define at least one topic.")

    if quality.get("enabled") and any(not t.get("scope_policy") or not t.get("required_concept_groups") for t in cfg["topics"]):
        raise ValueError("Quality generation requires topic policies and mandatory concept groups")

    for i, topic in enumerate(cfg["topics"]):
        for key in ["topic_id", "topic_name", "topic_research_question", "target_meta_query"]:
            if key not in topic or not str(topic[key]).strip():
                raise ValueError(f"Topic {i} missing required key: {key}")


def _apply_config_to_core(cfg: Dict[str, Any], *, offline=False) -> Dict[str, Any]:
    retrieval = cfg.get("retrieval", {})
    llm = cfg.get("llm", {})
    entrez = cfg.get("entrez", {})

    model = str(llm.get("model", "llama3"))
    temperature = float(llm.get("temperature", 0.0))
    seed = int(llm.get("seed", 42))
    provider = str(llm.get("provider", "ollama"))
    think = llm.get("think")
    if provider.lower() != "ollama":
        raise ValueError(f"Unsupported llm.provider: {provider!r}; expected 'ollama'.")
    if temperature < 0:
        raise ValueError("llm.temperature must be non-negative.")
    if think is not None and not isinstance(think, bool) and not (isinstance(think, str) and think.strip()):
        raise ValueError("llm.think must be a boolean or an Ollama reasoning level.")

    # Entrez credentials come from env/.env. Config specifies env variable names.
    email_env = entrez.get("email_env", "NCBI_EMAIL")
    api_key_env = entrez.get("api_key_env", "NCBI_API_KEY")

    core.Entrez.email = os.environ.get(email_env, core.Entrez.email)
    core.Entrez.api_key = os.environ.get(api_key_env, core.Entrez.api_key)

    if not offline and not core.Entrez.email:
        raise SystemExit(
            f"NCBI email is required. Set {email_env} in your shell or .env."
        )

    # Override retrieval constants from config.
    core.OLLAMA_MODEL = model
    core.OLLAMA_TEMPERATURE = temperature
    core.OLLAMA_SEED = seed
    core.OLLAMA_THINK = think
    core.DEFAULT_TIMEOUT = int(retrieval.get("timeout", core.DEFAULT_TIMEOUT))
    core.BATCH_SIZE = int(retrieval.get("batch_size", core.BATCH_SIZE))
    core.MIN_REFS_TOTAL = int(retrieval.get("min_refs_total", core.MIN_REFS_TOTAL))
    core.MIN_USABLE_REFS = int(retrieval.get("min_usable_refs", core.MIN_USABLE_REFS))
    core.NONREF_MULTIPLIER = int(retrieval.get("nonref_multiplier", core.NONREF_MULTIPLIER))
    core.NONREF_ACCEPT_FRACTION = float(
        retrieval.get("nonref_accept_fraction", core.NONREF_ACCEPT_FRACTION)
    )
    from .execution import verification_workers
    core.VERIFICATION_WORKERS = verification_workers(cfg)
    core.MIN_NONREFS = int(retrieval.get("min_nonrefs", 10))
    core.NONREF_SEARCH_PAGE_SIZE = int(retrieval.get("nonref_search_page_size", 200))
    core.NONREF_SEARCH_MAX_RECORDS = int(retrieval.get("nonref_search_max_records", 9999))
    if (core.NONREF_MULTIPLIER < 1 or core.MIN_NONREFS < 1 or
            core.NONREF_SEARCH_PAGE_SIZE < 1 or not 1 <= core.NONREF_SEARCH_MAX_RECORDS <= 9999):
        raise ValueError("Negative retrieval requires positive sizes and a search record limit of 1-9999")
    core.MIN_BODY_CHARS = int(retrieval.get("min_body_chars", core.MIN_BODY_CHARS))

    core._rl = core._make_rate_limiter()

    return {
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "seed": seed,
        **({"think": think} if think is not None else {}),
    }


def _insert_topic_columns(row: List[Any], topic: Dict[str, Any], llm_model: str) -> List[Any]:
    topic_values = [
        topic["topic_id"],
        topic["topic_name"],
        topic["topic_research_question"],
        topic["target_meta_query"],
        llm_model,
    ]
    return [row[0]] + topic_values + row[1:]


def _pubmed_date_filter(cutoff: str) -> str:
    """Return PubMed publication-date filter for target meta-analysis search."""
    y, m, d = cutoff.split("-")
    return f'("{y}/{m}/{d}"[Date - Publication] : "3000"[Date - Publication])'


def _with_target_date_filter(query: str, cutoff: str) -> str:
    """Intersect every target-review query with the configured lower cutoff."""
    date_filter = _pubmed_date_filter(cutoff)
    return f"({query}) AND {date_filter}"


def _passes_target_title_gate(title: str, topic: Dict[str, Any]) -> bool:
    """Diagnostic-aware topic gate on the target meta-analysis title."""
    return bool(_title_gate_diagnostics(topic, title)["accepted"])



def _write_skip_report(split_dir: Path, skipped_records: list[dict]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)

    import csv
    import json

    json_path = split_dir / "target_meta_skip_report.json"
    csv_path = split_dir / "target_meta_skip_report.csv"

    json_path.write_text(
        json.dumps(skipped_records, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    fieldnames = [
        "topic_id",
        "topic_name",
        "pmid",
        "title",
        "skip_reason",
        "required_hits",
        "topic_term_hits",
        "excluded_hits",
        "required_terms_count",
        "topic_terms_count",
        "excluded_terms_count",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in skipped_records:
            out = dict(row)
            for key in ["required_hits", "topic_term_hits", "excluded_hits"]:
                out[key] = "; ".join(out.get(key, []) or [])
            writer.writerow({k: out.get(k, "") for k in fieldnames})

    print(f"[skip-report] wrote {json_path}")
    print(f"[skip-report] wrote {csv_path}")


def build_dataset(
    cfg: Dict[str, Any],
    output_file: Path,
    split_dir: Path,
    num_per_topic: int,
    overwrite: bool,
    *,
    recorded_split_dir: Path | None = None,
) -> Dict[str, Any]:
    _require_config(cfg)
    llm_generation = _apply_config_to_core(cfg, offline=recorded_split_dir is not None)
    llm_model = str(llm_generation["model"])

    paths = cfg["paths"]
    retrieval = cfg["retrieval"]
    dataset = cfg.get("dataset", {})
    split = cfg["split"]

    target_meta_cutoff = str(dataset.get("target_meta_cutoff", "2024-01-01"))
    configured_task = str(dataset.get("task_definition", TASK_DEFINITION))
    if configured_task != TASK_DEFINITION:
        raise ValueError(
            f"dataset.task_definition must be {TASK_DEFINITION!r}; got {configured_task!r}."
        )
    oa_file_list = str(paths.get("oa_file_list", core.OA_FILE_LIST_CSV))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = split_dir / "checkpoint"
    ledger_path = checkpoint_dir / "progress.jsonl"
    llm_cache_path = checkpoint_dir / "llm_cache.jsonl"
    run_config_path = checkpoint_dir / "run_config.json"

    quality_enabled = bool(cfg.get("generation_quality", {}).get("enabled"))
    recorded_checkpoint = None
    if recorded_split_dir is not None:
        if not quality_enabled:
            raise ValueError("Recorded generation replay requires source-grounded generation.")
        recorded_checkpoint = json.loads((recorded_split_dir / "checkpoint/run_config.json").read_text())
        llm_generation["model_digest"] = recorded_checkpoint["llm_generation"]["model_digest"]
    elif quality_enabled:
        import ollama
        model_info = ollama.list()
        model_name = llm_model if ":" in llm_model else llm_model + ":latest"
        models = model_info.get("models", [])
        digest = next((m.get("digest") for m in models if m.get("model", m.get("name")) == model_name), None)
        if not digest:
            raise ValueError(f"Cannot pin installed generation model {model_name}")
        if cfg.get("llm", {}).get("expected_digest") not in (None, digest):
            raise ValueError("Installed generation model digest differs from the configured historical digest")
        llm_generation["model_digest"] = digest
    quality_config = cfg.get("generation_quality", {})
    source_cache_dirs = quality_config.get("source_cache_dirs", [])
    llm_cache_files = quality_config.get("llm_cache_files", [])
    if recorded_split_dir is not None:
        source_cache_dirs = [recorded_split_dir / "quality"]
        llm_cache_files = [recorded_split_dir / "checkpoint/llm_cache.jsonl"]
    for cache_path in [*source_cache_dirs, *llm_cache_files]:
        if not Path(cache_path).exists():
            raise ValueError(f"Configured read-only cache is missing: {cache_path}")
    core.BUILD_AUDIT = BuildAudit(
        split_dir / "quality", source_cache_dirs, replay=recorded_split_dir is not None,
    ) if quality_enabled else None
    core.TARGET_SEARCH_REPORTS = []
    from .build_identity import checkpoint_identity, recover_raw
    checkpoint_config = checkpoint_identity(cfg, num_per_topic, llm_generation)
    if recorded_checkpoint is not None and checkpoint_config != recorded_checkpoint:
        raise ValueError("Replay needs the recorded configuration, package code, exclusions, and OA index.")

    if overwrite:
        if output_file.exists():
            print(f"[overwrite] Removing existing raw CSV: {output_file}")
            output_file.unlink()
        for stale in (ledger_path, llm_cache_path, run_config_path):
            if stale.exists():
                print(f"[overwrite] Removing existing checkpoint file: {stale}")
                stale.unlink()

    if run_config_path.exists():
        existing_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        if existing_config != checkpoint_config:
            raise SystemExit(
                "Checkpoint configuration mismatch. Resume requires the same LLM "
                "model/temperature/seed, target count, cutoff, and topic IDs used "
                f"to start the run. Existing settings: {run_config_path}"
            )
    else:
        run_config_path.parent.mkdir(parents=True, exist_ok=True)
        run_config_path.write_text(
            json.dumps(checkpoint_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    ledger = ProgressLedger(ledger_path)
    ledger_path.touch(exist_ok=True)  # Resume is available even before the first target resolves.
    llm_cache = LLMCache(llm_cache_path, llm_cache_files, record_empty=quality_enabled,
                         replay=recorded_split_dir is not None)
    if ledger.seen_target_pmids():
        print(f"[resume] Found checkpoint with {len(ledger.seen_target_pmids())} "
              f"already-attempted target meta-analyses; they will not be reprocessed.")

    print("=" * 80)
    print("Config-driven multi-topic meta-analysis dataset builder")
    print("=" * 80)
    print(f"Output raw CSV        : {output_file}")
    print(f"Split dir             : {split_dir}")
    print(f"Ollama model          : {llm_model}")
    print(f"Ollama temperature    : {llm_generation['temperature']}")
    print(f"Ollama seed           : {llm_generation['seed']}")
    print(f"Verification workers  : {core.VERIFICATION_WORKERS}")
    print(f"Target meta cutoff    : {target_meta_cutoff}")
    print(f"Topics                : {len(cfg['topics'])}")
    print(f"Num target metas/topic: {num_per_topic}")
    print()

    core.load_oa_index(csv_path=oa_file_list, auto_download=False)
    if not core._oa_index_loaded:
        raise SystemExit(
            "No OA index loaded. Run meta-screening prepare-oa-index --oa-source pubmed first."
        )

    if not overwrite:
        recover_raw(output_file, ledger)
    file_exists = output_file.exists() and output_file.stat().st_size > 0
    total_rows = 0
    total_successful = 0
    total_skipped = 0
    topic_reports = []
    skipped_records = []

    global_seen_target_pmids = set()
    development_candidates = set()
    for manifest_path in cfg.get("generation_quality", {}).get("development_manifests", []):
        manifest = json.loads(manifest_bytes(str(manifest_path)))
        global_seen_target_pmids.update(str(p) for p in manifest["development_target_pmids"])
        development_candidates.update(str(p) for p in manifest["development_candidate_pmids"])
    meta_id = 0

    for topic in cfg["topics"]:
        topic_id = topic["topic_id"]
        topic_name = topic["topic_name"]
        topic_query = _with_target_date_filter(topic["target_meta_query"], target_meta_cutoff)

        print("\n" + "#" * 80)
        print(f"TOPIC: {topic_id} -- {topic_name}")
        print("#" * 80)

        search_identity = [topic_query, num_per_topic]
        saved_search = core.BUILD_AUDIT.load_source("target_search", search_identity) if quality_enabled else None
        if saved_search is not None:
            pmids = json.loads(saved_search)
        else:
            pmids = core.search_meta_analyses(max_results=num_per_topic, topic_queries=[topic_query])
            if quality_enabled:
                core.BUILD_AUDIT.save_source("target_search", search_identity, json.dumps(pmids))

        topic_successful = 0
        topic_skipped = 0
        topic_rows = 0
        topic_duplicates = 0

        for pmid in pmids:
            # Avoid leaking the same target meta-analysis into multiple topic
            # splits, and skip anything already resolved by a prior (possibly
            # crashed) run of this same build -- checkpoint state is loaded
            # into global_seen_target_pmids above.
            if pmid in global_seen_target_pmids:
                topic_duplicates += 1
                print(f"[SKIP] Target PMID {pmid} excluded or already seen in the search results.")
                continue
            global_seen_target_pmids.add(pmid)

            # Derive the same ordinal on replay and resume, including rejected
            # targets between two committed reviews.
            meta_id += 1
            if ledger.is_terminal(pmid):
                print(f"[SKIP] Target PMID {pmid} already resolved in checkpoint "
                      f"({ledger.status(pmid)}); not reprocessing.")
                continue

            details_for_gate = core.get_paper_details(pmid)
            if not details_for_gate:
                ledger.mark(pmid, "skipped:no_details", topic_id=topic_id)
                topic_skipped += 1
                total_skipped += 1
                continue

            gate_title = details_for_gate.get("title", "")
            gate_text = gate_title + ("\n" + details_for_gate.get("abstract", "") if quality_enabled else "")
            gate_diag = _title_gate_diagnostics(topic, gate_text)
            if not gate_diag["accepted"]:
                skipped_records.append({
                    "topic_id": topic.get("topic_id", ""),
                    "topic_name": topic.get("topic_name", ""),
                    "pmid": pmid,
                    "title": gate_title,
                    "skip_reason": f'topic_gate:{gate_diag["reason"]}',
                    "required_hits": gate_diag["required_hits"],
                    "topic_term_hits": gate_diag["topic_term_hits"],
                    "excluded_hits": gate_diag["excluded_hits"],
                    "required_terms_count": gate_diag["required_terms_count"],
                    "topic_terms_count": gate_diag["topic_terms_count"],
                    "excluded_terms_count": gate_diag["excluded_terms_count"],
                })
                print(
                    f"[SKIP] Topic gate rejected target PMID {pmid}: "
                    f"{gate_diag['reason']} | "
                    f"required_hits={gate_diag['required_hits']} | "
                    f"topic_term_hits={gate_diag['topic_term_hits']} | "
                    f"excluded_hits={gate_diag['excluded_hits']} | "
                    f"title={gate_title}"
                )
                ledger.mark(
                    pmid,
                    f'skipped:topic_gate:{gate_diag["reason"]}',
                    topic_id=topic_id,
                )
                topic_skipped += 1
                total_skipped += 1
                continue

            verifier = None
            if quality_enabled:
                verifier = ScopeVerifier(topic, core.call_llama3, llm_cache, llm_model,
                                         core.BUILD_AUDIT, llm_generation)
                target_decision = verifier.target(details_for_gate)
                if target_decision["decision"] != "accept":
                    ledger.mark(pmid, "skipped:target_scope:" + target_decision["decision"], topic_id=topic_id)
                    topic_skipped += 1
                    total_skipped += 1
                    continue

            collection_report = {}
            rows = core.process_meta_analysis(
                meta_id=meta_id,
                pmid=pmid,
                timeout_seconds=int(retrieval.get("timeout", core.DEFAULT_TIMEOUT)),
                batch_size=int(retrieval.get("batch_size", core.BATCH_SIZE)),
                target_meta_cutoff=target_meta_cutoff,
                cache=llm_cache,
                details=details_for_gate,
                **({"verifier": verifier, "excluded_candidates": development_candidates,
                    "collection_report": collection_report} if verifier else {}),
            )

            if rows:
                rows = [_insert_topic_columns(r, topic, llm_model) for r in rows]
                mode = "a" if file_exists else "w"
                with output_file.open(mode, newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(CSV_HEADER)
                        file_exists = True
                    writer.writerows(rows)
                    f.flush()
                    os.fsync(f.fileno())

                date_provenance = {
                    "meta_id": meta_id,
                    "topic_id": topic_id,
                    "target_meta_pmid": pmid,
                    "normalized_date": details_for_gate.get("target_meta_pub_date", ""),
                    "floor": details_for_gate.get("target_meta_pub_date", ""),
                    "precision": details_for_gate.get("target_meta_pub_date_precision", ""),
                    "ceiling": details_for_gate.get("target_meta_pub_date_ceiling", ""),
                    "source": details_for_gate.get("target_meta_pub_date_source", ""),
                    "raw": details_for_gate.get("target_meta_pub_date_raw", ""),
                }
                ledger.mark(
                    pmid,
                    "committed",
                    meta_id=meta_id,
                    rows=len(rows),
                    raw_end_offset=output_file.stat().st_size,
                    topic_id=topic_id,
                    target_date_provenance=date_provenance,
                    **({"negative_collection": collection_report} if collection_report else {}),
                )
                topic_successful += 1
                topic_rows += len(rows)
                total_successful += 1
                total_rows += len(rows)
                print(f"[OK] Topic {topic_id}: saved {len(rows)} rows for meta_id {meta_id}")
            else:
                ledger.mark(
                    pmid,
                    "dropped:process_meta_analysis_empty",
                    topic_id=topic_id,
                    **({"negative_collection": collection_report} if collection_report else {}),
                )
                topic_skipped += 1
                total_skipped += 1

        topic_reports.append({
            "topic_id": topic_id,
            "topic_name": topic_name,
            "target_pmids_retrieved": len(pmids),
            "successful_meta_analyses": topic_successful,
            "skipped_meta_analyses": topic_skipped,
            "duplicate_target_pmids_skipped": topic_duplicates,
            "rows": topic_rows,
            "successful_meta_analyses_this_invocation": topic_successful,
            "rows_this_invocation": topic_rows,
        })

    # A resumed run must publish cumulative counts, not merely counts from the
    # final invocation. The append-only ledger is the authoritative record of
    # committed targets and their row counts.
    committed_records = []
    for target_pmid in sorted(ledger.seen_target_pmids()):
        record = ledger.get(target_pmid) or {}
        if record.get("status") == "committed":
            committed_records.append(record)

    cumulative_by_topic: dict[str, dict[str, int]] = {}
    for record in committed_records:
        record_topic = str(record.get("topic_id", ""))
        bucket = cumulative_by_topic.setdefault(record_topic, {"targets": 0, "rows": 0})
        bucket["targets"] += 1
        bucket["rows"] += int(record.get("rows", 0))
    for topic_report in topic_reports:
        cumulative = cumulative_by_topic.get(
            str(topic_report["topic_id"]), {"targets": 0, "rows": 0}
        )
        topic_report["successful_meta_analyses"] = cumulative["targets"]
        topic_report["rows"] = cumulative["rows"]

    target_date_provenance = sorted(
        [
            record["target_date_provenance"]
            for record in committed_records
            if isinstance(record.get("target_date_provenance"), dict)
        ],
        key=lambda entry: (int(entry.get("meta_id", 0)), str(entry.get("target_meta_pmid", ""))),
    )

    print("\n" + "=" * 80)
    print("RAW BUILD SUMMARY")
    print("=" * 80)
    print(f"Successful targets this invocation: {total_successful}")
    print(f"Skipped targets this invocation   : {total_skipped}")
    print(f"Rows added this invocation         : {total_rows}")
    print(f"Successful targets cumulative      : {len(committed_records)}")
    print(f"Rows cumulative                    : {sum(int(r.get('rows', 0)) for r in committed_records)}")
    print(f"Raw CSV                         : {output_file}")

    if skipped_records:
        _write_skip_report(split_dir, skipped_records)

    if not output_file.exists():
        raise SystemExit(
            "No raw CSV was created. Increase num_meta_analyses_per_topic "
            "or inspect target_meta_skip_report.csv."
        )

    if quality_enabled:
        import pandas as pd
        from .quality_audit import audit_rows
        quality = audit_rows(pd.read_csv(output_file, dtype=str, keep_default_na=False), split_dir / "quality")
        if not quality["passed"]:
            raise ValueError(f"Source quality audit failed: {quality['failures'][:3]}")

    from . import prepare_dataset

    split_report = prepare_dataset.prepare_dataset(
        input_csv=output_file,
        out_dir=split_dir,
        cutoff=target_meta_cutoff,
        group_col="meta_id",
        topic_col="topic_id",
        val_frac=float(split.get("val_frac", 0.15)),
        test_frac=float(split.get("test_frac", 0.15)),
        seed=int(split.get("seed", 42)),
        min_meta_analyses_per_topic=int(split.get("min_meta_analyses_per_topic", 3)),
    )

    report = {
        "raw_csv": str(output_file),
        "split_dir": str(split_dir),
        "llm_model": llm_model,
        "llm_generation": llm_generation,
        "execution": {"verification_workers": core.VERIFICATION_WORKERS,
                      "parse_cache_hits": core.BUILD_AUDIT.parse_cache_hits if core.BUILD_AUDIT else 0,
                      "parse_cache_misses": core.BUILD_AUDIT.parse_cache_misses if core.BUILD_AUDIT else 0},
        "target_meta_cutoff": target_meta_cutoff,
        "task_definition": configured_task,
        "generation_quality": cfg.get("generation_quality", {}),
        "checkpoint_fingerprint": checkpoint_config,
        "label_definitions": {
            "1": POSITIVE_LABEL_DEFINITION,
            "0": NEGATIVE_LABEL_DEFINITION,
        },
        "candidate_temporal_policy": {
            "query_ceiling": "per-target earliest possible publication date",
            "positive": "latest possible candidate date must be on or before target floor",
            "negative": "latest possible candidate date must be on or before target floor",
        },
        "target_date_provenance": target_date_provenance,
        "successful_target_meta_analyses": len(committed_records),
        "num_meta_analyses_per_topic": num_per_topic,
        "topic_reports": topic_reports,
        "target_search_reports": core.TARGET_SEARCH_REPORTS,
        "split_report": split_report,
    }

    collections = [ledger.get(p)["negative_collection"] for p in sorted(ledger.seen_target_pmids())
                   if ledger.get(p).get("negative_collection")]
    if quality_enabled:
        from collections import Counter
        retained = [r["negative_collection"] for r in committed_records if r.get("negative_collection")]
        report["negative_collection"] = {
            "policy": "ratio_target_or_search_exhaustion",
            "negative_multiplier": core.NONREF_MULTIPLIER,
            "minimum_negatives": core.MIN_NONREFS,
            "search_page_size": core.NONREF_SEARCH_PAGE_SIZE,
            "search_max_records_per_query": core.NONREF_SEARCH_MAX_RECORDS,
            "stop_reason_counts": dict(Counter(c["stop_reason"] for c in collections)),
            "retained_reviews_with_shortfall": sum(c["negative_shortfall"] > 0 for c in retained),
            "retained_positive_count": sum(c["positive_count"] for c in retained),
            "retained_negative_count": sum(c["accepted_negatives"] for c in retained),
            "per_review": collections,
        }
        goals = dataset.get("expansion_goals", {})
        if goals:
            import pandas as pd
            clean_rows = clean_reviews = positives = negatives = 0
            for name in ("train", "validation", "test"):
                clean = pd.read_csv(split_dir / f"{name}_clean.csv", usecols=["meta_id", "label"], dtype=str)
                clean_rows += len(clean)
                clean_reviews += clean.meta_id.nunique()
                positives += int((clean.label == "1").sum())
                negatives += int((clean.label == "0").sum())
            report["expansion_size_check"] = {
                "goals": goals, "clean_pairs": clean_rows, "clean_reviews": clean_reviews,
                "positive_count": positives, "negative_count": negatives,
                "positive_prevalence": positives / clean_rows if clean_rows else None,
                "minimum_pairs_met": clean_rows >= int(goals.get("minimum_clean_pairs", 0)),
                "minimum_reviews_met": clean_reviews >= int(goals.get("minimum_target_reviews", 0)),
                "interpretation": "Planning goals only; no quality gate or class quota is relaxed to meet them",
            }
            if not all(report["expansion_size_check"][k] for k in ("minimum_pairs_met", "minimum_reviews_met")):
                print("[SIZE SHORTFALL] Expanded corpus is below the planning goal; inspect retrieval/attrition before promotion.")

    report_path = split_dir / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build config-driven multi-topic meta-analysis dataset")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--num-per-topic", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = _load_config(args.config)

    output = args.output or Path(cfg["paths"]["raw_csv"])
    split_dir = args.split_dir or Path(cfg["paths"]["split_dir"])
    num_per_topic = args.num_per_topic or int(cfg["retrieval"].get("num_meta_analyses_per_topic", 100))

    try:
        build_dataset(
            cfg=cfg,
            output_file=output,
            split_dir=split_dir,
            num_per_topic=num_per_topic,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        from .transient import is_transient_error
        if not is_transient_error(exc):
            raise
        marker = split_dir / "checkpoint/retryable_error.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"retryable": True, "error_type": type(exc).__name__,
                                      "current_target_committed": False}) + "\n")
        print("[retryable] Temporary upstream failure. Committed progress is safe; resume after 10 seconds.", flush=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
