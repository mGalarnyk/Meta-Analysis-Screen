"""Compare two canonical dataset snapshots without treating drift as failure."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq


SPLITS = ["train", "validation", "test"]
COMPARE_COLUMNS = ["target_meta_pmid", "pmid", "label", "topic_id"]


def _json_key(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _response_summary(response: str | None) -> tuple[str, str | None, str | None]:
    def digest(value):
        return hashlib.sha256(_json_key(value).encode()).hexdigest()

    exact = digest(response)
    try:
        parsed = json.loads(response)
    except (TypeError, ValueError):
        return exact, None, None
    decision = parsed.get("decision") if isinstance(parsed, dict) else None
    return exact, digest(parsed), decision


def _recorded_evidence(path: Path) -> tuple[dict, dict]:
    sources = defaultdict(dict)
    responses = defaultdict(dict)
    with path.open("rb") as handle:
        for line in handle:
            # The audit writer places the event first. Avoid decoding the
            # large parsed-article events, which this comparison does not use.
            if not line.startswith((b'{"event": "source"', b'{"event": "llm_response"')):
                continue
            item = json.loads(line)
            identity = _json_key(item["identity"])
            if item["event"] == "source":
                sources[item["kind"]][identity] = item["sha256"]
            else:
                request = (identity, item["prompt_hash"], item["model"], _json_key(item["settings"]))
                responses[item["stage"]][request] = _response_summary(item["response"])
    return sources, responses


def _read_snapshot(directory: Path, kind: str, digest: str):
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("Invalid recorded source checksum")
    path = directory / "quality" / "sources" / f"{kind}-{digest}.data"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Recorded source checksum mismatch: {path}")
    return json.loads(content)


def _ordered_id_changes(pairs) -> dict[str, int]:
    counts = {"shared_records": 0, "changed_order_same_membership": 0, "changed_membership": 0}
    for before, after in pairs:
        counts["shared_records"] += 1
        if before != after:
            reason = "changed_order_same_membership" if set(before) == set(after) else "changed_membership"
            counts[reason] += 1
    return counts


def compare_recorded_inputs(
    baseline_dir: Path, candidate_dir: Path, *, common_reviews: set[str] | None = None,
) -> dict:
    """Compare recorded requests, citations and model decisions without calling providers."""
    directories = (baseline_dir, candidate_dir)
    journals = [directory / "quality" / "generation_audit.jsonl" for directory in directories]
    if not all(path.is_file() for path in journals):
        return {
            "available": False,
            "reason": "Both quality/generation_audit.jsonl files are required.",
        }
    (old_sources, old_responses), (new_sources, new_responses) = map(_recorded_evidence, journals)
    sources, searches, citations, model_outputs = {}, {}, {}, {}
    for kind in sorted(old_sources.keys() | new_sources.keys()):
        old, new = old_sources[kind], new_sources[kind]
        common = old.keys() & new.keys()
        sources[kind] = {
            "baseline_requests": len(old), "candidate_requests": len(new),
            "shared_requests": len(common),
            "changed_body_bytes": sum(old[key] != new[key] for key in common),
        }
        if kind in {"target_search", "candidate_search", "details"}:
            id_pairs = []
            retained_citations = []
            for key in sorted(common):
                if kind == "details":
                    pmid, include_references = json.loads(key)
                    if not include_references:
                        continue
                before, after = (
                    _read_snapshot(directory, kind, digest)
                    for directory, digest in zip(directories, (old[key], new[key]))
                )
                if kind == "candidate_search":
                    before, after = before["IdList"], after["IdList"]
                if kind == "details":
                    if before is None or after is None:
                        continue
                    before, after = before["reference_pmids"], after["reference_pmids"]
                    if common_reviews is not None and pmid in common_reviews:
                        retained_citations.append((before, after))
                id_pairs.append((before, after))
            if kind == "details":
                citations = {"all_shared_targets": _ordered_id_changes(id_pairs)}
                if common_reviews is not None:
                    citations["common_retained_targets"] = _ordered_id_changes(retained_citations)
            else:
                searches[kind] = _ordered_id_changes(id_pairs)

    for stage in sorted(old_responses.keys() | new_responses.keys()):
        old, new = old_responses[stage], new_responses[stage]
        matched = old.keys() & new.keys()
        report = {
            "baseline_requests": len(old), "candidate_requests": len(new),
            "matched_prompt_model_settings": len(matched),
            "different_response_bytes": 0, "different_response_json": 0,
            "both_decisions_present": 0, "different_decisions": 0,
        }
        for key in matched:
            old_bytes, old_json, old_decision = old[key]
            new_bytes, new_json, new_decision = new[key]
            report["different_response_bytes"] += old_bytes != new_bytes
            report["different_response_json"] += old_json != new_json
            if old_decision is not None and new_decision is not None:
                report["both_decisions_present"] += 1
                report["different_decisions"] += old_decision != new_decision
        model_outputs[stage] = report
    return {
        "available": True, "source_requests": sources, "search_results": searches,
        "citations": citations, "model_outputs": model_outputs,
        "interpretation": (
            "Source requests are matched by recorded identity. Model responses are matched by "
            "stage, call identity, prompt hash, model and recorded settings. JSON comparison "
            "ignores whitespace and key order and still counts differences in reasons or evidence."
        ),
    }


def _load_llm_cache(split_dir: Path) -> tuple[Path, dict[str, dict]]:
    path = split_dir / "checkpoint" / "llm_cache.jsonl"
    records: dict[str, dict] = {}
    if not path.exists():
        return path, records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = record.get("key")
            if key:
                records[str(key)] = record
    return path, records


def _llm_role(key: str) -> str:
    if key.endswith(":research_question"):
        return "research_question"
    if ":search_query:" in key:
        return "search_query"
    return "other"


def _compare_llm_caches(baseline_dir: Path, candidate_dir: Path) -> dict:
    baseline_path, baseline = _load_llm_cache(baseline_dir)
    candidate_path, candidate = _load_llm_cache(candidate_dir)
    if not baseline_path.exists() or not candidate_path.exists():
        return {
            "available": False,
            "baseline_cache": str(baseline_path),
            "candidate_cache": str(candidate_path),
            "reason": "Both checkpoint/llm_cache.jsonl files are required.",
        }

    shared_keys = set(baseline) & set(candidate)
    identical_prompt_keys = {
        key
        for key in shared_keys
        if baseline[key].get("prompt_hash") == candidate[key].get("prompt_hash")
        and baseline[key].get("model") == candidate[key].get("model")
    }
    identical_response_keys = {
        key
        for key in identical_prompt_keys
        if baseline[key].get("response") == candidate[key].get("response")
    }

    by_role = {}
    for role in ["research_question", "search_query", "other"]:
        role_prompts = {key for key in identical_prompt_keys if _llm_role(key) == role}
        role_identical = role_prompts & identical_response_keys
        by_role[role] = {
            "identical_prompt_keys": len(role_prompts),
            "identical_responses": len(role_identical),
            "different_responses": len(role_prompts - role_identical),
            "exact_response_rate": (
                round(len(role_identical) / len(role_prompts), 6)
                if role_prompts else None
            ),
        }

    return {
        "available": True,
        "baseline_cache": str(baseline_path),
        "candidate_cache": str(candidate_path),
        "baseline_entries": len(baseline),
        "candidate_entries": len(candidate),
        "shared_keys": len(shared_keys),
        "baseline_only_keys": len(set(baseline) - set(candidate)),
        "candidate_only_keys": len(set(candidate) - set(baseline)),
        "identical_prompt_and_model_keys": len(identical_prompt_keys),
        "prompt_or_model_mismatch_keys": len(shared_keys - identical_prompt_keys),
        "identical_responses": len(identical_response_keys),
        "different_responses": len(identical_prompt_keys - identical_response_keys),
        "exact_response_rate_for_identical_prompts": (
            round(len(identical_response_keys) / len(identical_prompt_keys), 6)
            if identical_prompt_keys else None
        ),
        "by_role": by_role,
    }


def _load_split(path: Path) -> dict[str, list[str | None]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical split: {path}")
    return pq.read_table(path, columns=COMPARE_COLUMNS).to_pydict()


def _pair_metric(old: set[tuple], new: set[tuple]) -> dict:
    shared = len(old & new)
    union = len(old | new)
    return {
        "baseline": len(old),
        "candidate": len(new),
        "shared": shared,
        "jaccard": round(shared / union, 4) if union else 1.0,
        "candidate_recall_of_baseline": round(shared / len(old), 4) if old else 1.0,
    }


def _load_run(split_dir: Path) -> dict:
    by_review: dict[str, set[tuple[str, str]]] = defaultdict(set)
    split_data = {}
    all_reviews: set[str] = set()
    all_pairs: set[tuple[str, str, str]] = set()
    pair_labels: dict[tuple[str, str], str] = {}
    total_labels = Counter()

    for split in SPLITS:
        data = _load_split(split_dir / f"{split}_clean.parquet")
        reviews = {value for value in data["target_meta_pmid"] if value}
        topics_by_review: dict[str, set[str]] = defaultdict(set)
        labels = Counter(data["label"])
        total_labels.update(labels)
        topics = Counter(data["topic_id"])
        for review, pmid, label, topic in zip(
            data["target_meta_pmid"],
            data["pmid"],
            data["label"],
            data["topic_id"],
        ):
            if not review or not pmid or label not in {"0", "1"}:
                raise ValueError(f"Incomplete pair identity or invalid label in {split_dir}: {review}/{pmid}")
            by_review[review].add((pmid, label))
            all_pairs.add((review, pmid, label))
            if (review, pmid) in pair_labels:
                raise ValueError(f"Duplicate review/candidate identity in {split_dir}: {review}/{pmid}")
            pair_labels[review, pmid] = label
            if topic:
                topics_by_review[topic].add(review)
        all_reviews |= reviews
        rows = len(data["label"])
        positives = int(labels.get("1", 0))
        split_data[split] = {
            "rows": rows,
            "reviews": len(reviews),
            "labels": dict(labels),
            "topics": dict(topics),
            "reviews_by_topic": {
                topic: len(topic_reviews) for topic, topic_reviews in topics_by_review.items()
            },
            "positive_rate": round(positives / rows, 6) if rows else None,
        }

    total_rows = sum(item["rows"] for item in split_data.values())
    total_positive = sum(int(item["labels"].get("1", 0)) for item in split_data.values())
    return {
        "split_dir": str(split_dir),
        "splits": split_data,
        "rows": total_rows,
        "reviews": len(all_reviews),
        "labels": dict(total_labels),
        "positive_rate": round(total_positive / total_rows, 6) if total_rows else None,
        "rows_per_review": round(total_rows / len(all_reviews), 4) if all_reviews else None,
        "review_ids": all_reviews,
        "pairs": all_pairs,
        "pair_labels": pair_labels,
        "by_review": by_review,
    }


def compare_text(baseline_dir: Path, candidate_dir: Path) -> dict:
    """Compare shared identities, citation labels and exact source-text hashes."""
    import hashlib
    fields = ["title", "abstract", "introduction", "methods", "results",
              "discussion", "conclusion", "other", "full_text"]
    def load(directory):
        result = {}
        for split in SPLITS:
            path = directory / f"{split}_clean.parquet"
            for batch in pq.ParquetFile(path).iter_batches(columns=["target_meta_pmid", "pmid", "label", *fields]):
                for row in batch.to_pylist():
                    key = (row["target_meta_pmid"], row["pmid"])
                    if key in result:
                        raise ValueError("Duplicate review/candidate identity in canonical files")
                    result[key] = {"label": row["label"], "split": split,
                                   "text": {field: hashlib.sha256((row[field] or "").encode()).hexdigest()
                                            for field in fields}}
        return result
    old, new = load(baseline_dir), load(candidate_dir)
    common = old.keys() & new.keys()
    differences = Counter()
    equal = labels = splits = 0
    for key in common:
        changed = [field for field in fields if old[key]["text"][field] != new[key]["text"][field]]
        differences.update(changed)
        equal += not changed
        labels += old[key]["label"] == new[key]["label"]
        splits += old[key]["split"] == new[key]["split"]
    return {"shared_identity_pairs": len(common), "same_label_pairs": labels,
            "same_split_pairs": splits, "all_text_equal_pairs": equal,
            "different_text_fields": dict(differences)}


def compare_runs(baseline_dir: Path, candidate_dir: Path, *, audit_inputs: bool = False) -> dict:
    baseline = _load_run(baseline_dir)
    candidate = _load_run(candidate_dir)
    shared_reviews = baseline["review_ids"] & candidate["review_ids"]
    shared_pairs = baseline["pair_labels"].keys() & candidate["pair_labels"].keys()
    same_labels = sum(baseline["pair_labels"][key] == candidate["pair_labels"][key] for key in shared_pairs)

    def pairs_for(run: dict, *, label: str | None = None) -> set[tuple[str, str, str]]:
        return {
            (review, pmid, row_label)
            for review in shared_reviews
            for pmid, row_label in run["by_review"][review]
            if label is None or row_label == label
        }

    per_review_jaccard = []
    for review in shared_reviews:
        old = baseline["by_review"][review]
        new = candidate["by_review"][review]
        per_review_jaccard.append(len(old & new) / len(old | new) if old | new else 1.0)

    split_comparison = {}
    for split in SPLITS:
        old = baseline["splits"][split]
        new = candidate["splits"][split]
        split_comparison[split] = {
            "baseline": old,
            "candidate": new,
            "row_change_pct": (
                round((new["rows"] - old["rows"]) / old["rows"] * 100, 2)
                if old["rows"] else None
            ),
            "positive_rate_change_percentage_points": (
                round((new["positive_rate"] - old["positive_rate"]) * 100, 3)
                if old["positive_rate"] is not None and new["positive_rate"] is not None
                else None
            ),
        }

    report = {
        "baseline_split_dir": str(baseline_dir),
        "candidate_split_dir": str(candidate_dir),
        "baseline": {
            key: baseline[key]
            for key in ["rows", "reviews", "labels", "positive_rate", "rows_per_review"]
        },
        "candidate": {
            key: candidate[key]
            for key in ["rows", "reviews", "labels", "positive_rate", "rows_per_review"]
        },
        "overall_change": {
            "row_change_pct": (
                round((candidate["rows"] - baseline["rows"]) / baseline["rows"] * 100, 2)
                if baseline["rows"] else None
            ),
            "review_change_pct": (
                round(
                    (candidate["reviews"] - baseline["reviews"])
                    / baseline["reviews"]
                    * 100,
                    2,
                )
                if baseline["reviews"] else None
            ),
            "positive_rate_change_percentage_points": (
                round((candidate["positive_rate"] - baseline["positive_rate"]) * 100, 3)
                if baseline["positive_rate"] is not None
                and candidate["positive_rate"] is not None
                else None
            ),
            "rows_per_review_change_pct": (
                round(
                    (candidate["rows_per_review"] - baseline["rows_per_review"])
                    / baseline["rows_per_review"]
                    * 100,
                    2,
                )
                if baseline["rows_per_review"] else None
            ),
        },
        "review_overlap": {
            "shared": len(shared_reviews),
            "baseline_only": len(baseline["review_ids"] - candidate["review_ids"]),
            "candidate_only": len(candidate["review_ids"] - baseline["review_ids"]),
            "jaccard": round(
                len(shared_reviews) / len(baseline["review_ids"] | candidate["review_ids"]),
                4,
            )
            if baseline["review_ids"] | candidate["review_ids"] else 1.0,
        },
        "pair_label_agreement": {
            "shared_identity_pairs": len(shared_pairs),
            "same_label_pairs": same_labels,
            "relabelled_pairs": len(shared_pairs) - same_labels,
        },
        "pair_overlap": {
            "all": _pair_metric(baseline["pairs"], candidate["pairs"]),
            "all_positive": _pair_metric(
                {pair for pair in baseline["pairs"] if pair[2] == "1"},
                {pair for pair in candidate["pairs"] if pair[2] == "1"},
            ),
            "all_negative": _pair_metric(
                {pair for pair in baseline["pairs"] if pair[2] == "0"},
                {pair for pair in candidate["pairs"] if pair[2] == "0"},
            ),
            "shared_reviews_all": _pair_metric(
                pairs_for(baseline), pairs_for(candidate)
            ),
            "shared_reviews_positive": _pair_metric(
                pairs_for(baseline, label="1"), pairs_for(candidate, label="1")
            ),
            "shared_reviews_negative": _pair_metric(
                pairs_for(baseline, label="0"), pairs_for(candidate, label="0")
            ),
            "shared_review_candidate_jaccard": {
                "mean": round(sum(per_review_jaccard) / len(per_review_jaccard), 4)
                if per_review_jaccard else None,
                "median": round(median(per_review_jaccard), 4)
                if per_review_jaccard else None,
                "exactly_identical_reviews": sum(value == 1 for value in per_review_jaccard),
            },
        },
        "llm_response_determinism": _compare_llm_caches(
            baseline_dir, candidate_dir
        ),
        "splits": split_comparison,
        "interpretation": (
            "A live rebuild tests construction reproducibility, not byte-for-byte snapshot "
            "identity. Review and pair overlap are descriptive because PubMed/PMC/OA data, "
            "Ollama builds, and generated queries can change."
        ),
    }
    if audit_inputs:
        report["recorded_input_comparison"] = compare_recorded_inputs(
            baseline_dir, candidate_dir, common_reviews=shared_reviews,
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-split-dir", type=Path, required=True)
    parser.add_argument("--candidate-split-dir", type=Path, required=True)
    parser.add_argument(
        "--audit-inputs", action="store_true",
        help="Compare saved PubMed/PMC requests, citation lists and model outputs.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare_runs(args.baseline_split_dir, args.candidate_split_dir, audit_inputs=args.audit_inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
