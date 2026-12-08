"""Resolved inputs and raw-write recovery for a fresh, versioned build."""

import hashlib
import json
import os
from pathlib import Path

from .config_inputs import manifest_bytes, package_fingerprint
from .generation_quality import fingerprint, QUALITY_VERSION, TEMPORAL_POLICY
from .ordered_article import PARSER_VERSION


def checkpoint_identity(cfg, num_per_topic, generation):
    from .provenance import _effective_oa_source, _sha256_file

    oa_source = _effective_oa_source(cfg)
    return {
        "oa_index_sha256": _sha256_file(oa_source) if oa_source else None,
        "checkpoint_format": 2,
        "llm_generation": generation,
        "num_meta_analyses_per_topic": int(num_per_topic),
        "target_meta_cutoff": str(
            cfg.get("dataset", {}).get("target_meta_cutoff", "2024-01-01")
        ),
        "task_definition": str(
            cfg.get("dataset", {}).get(
                "task_definition", "citation_conditioned_relevance_prioritization"
            )
        ),
        "topic_ids": [str(t["topic_id"]) for t in cfg["topics"]],
        "configuration_sha256": fingerprint(cfg),
        "parser_version": PARSER_VERSION,
        "quality_version": QUALITY_VERSION,
        "temporal_policy": TEMPORAL_POLICY,
        "development_manifests_sha256": {
            str(p): hashlib.sha256(manifest_bytes(str(p))).hexdigest()
            for p in cfg.get("generation_quality", {}).get("development_manifests", [])
        },
        "code_sha256": package_fingerprint(),
        "read_only_llm_cache_sha256": {
            str(p): _sha256_file(Path(p))
            for p in cfg.get("generation_quality", {}).get("llm_cache_files", [])
        },
    }


def verify_checkpoint(path, expected):
    if not path.is_file():
        raise ValueError("Missing checkpoint identity; cannot safely resume this run")
    if json.loads(path.read_text()) != expected:
        raise ValueError(
            "Checkpoint inputs differ: preserve this run and start a fresh output directory. "
            "Resume requires identical code/resources, configuration, exclusions and model digest."
        )


def recover_raw(raw, ledger):
    """Discard only the uncommitted tail after an interrupted CSV write."""
    committed = ledger.committed_records()
    if any("raw_end_offset" not in v for v in committed):
        raise ValueError(
            "Checkpoint lacks raw commit offsets; cannot safely resume this older run"
        )
    offset = max((int(v["raw_end_offset"]) for v in committed), default=0)
    size = raw.stat().st_size if raw.exists() else 0
    if size < offset:
        raise ValueError(
            "Raw CSV is shorter than its committed checkpoint; restore the original file"
        )
    if size > offset:
        with raw.open("r+b") as handle:
            handle.truncate(offset)
            handle.flush()
            os.fsync(handle.fileno())
        print(
            "[resume] Removed an uncommitted raw CSV tail; committed reviews are preserved."
        )
