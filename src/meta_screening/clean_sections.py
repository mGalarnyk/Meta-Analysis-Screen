#!/usr/bin/env python3
"""Recover source-backed sections and create complete-case Parquet splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from meta_screening.ordered_article import SECTIONS, classify_body_blocks, render_blocks
from meta_screening.prepare_dataset import _add_benchmark_usable_columns
from meta_screening.release_artifacts import (
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    RELEASE_SCHEMA,
)
from meta_screening.replay_dataset import sha
from meta_screening.text_fields import section_is_missing, token_lengths

SPLITS = ("train", "validation", "test")
BODY = ("introduction", "methods", "results", "discussion", "conclusion")
MOVABLE = (*BODY, "other", "discussion_conclusion")
PARSED_ARTICLE = re.compile(rb'\{"event": "parsed_article", "pmid": "(\d+)", "pmcid": "(\d+)"')
DROP_COLUMNS = ("split", "topic_id", "target_meta_pmid", "pmid", "pmcid", "title", "label", "article_type")
MOVE_COLUMNS = ("pmid", "pmcid", "phase", "section", "heading", "source_path", "blocks", "characters")


def reassign_other(blocks):
    """Move whole source blocks by documented headings, preserving order."""
    assignments, moves = classify_body_blocks(blocks, repair_conclusion=True)
    return render_blocks(blocks, assignments), moves


def audited_changes(frame, audit_path):
    """Verify the saved blocks against the exact original fields before using them."""
    columns = ["pmid", "pmcid", *SECTIONS, "discussion_conclusion", "full_text"]
    expected = {}
    for pmid, pmcid, *values in frame[columns].itertuples(index=False, name=None):
        key = (pmid, pmcid)
        fields = dict(zip(columns[2:], ("" if pd.isna(value) else value for value in values)))
        if key in expected and fields != expected[key]:
            raise ValueError(f"Conflicting original text for PMID {pmid}")
        expected[key] = fields
    changes = {}
    move_records = []
    with audit_path.open("rb") as stream:
        for line in stream:
            match = PARSED_ARTICLE.match(line)
            if not match:
                continue
            key = tuple(value.decode() for value in match.groups())
            if key not in expected:
                continue
            receipt = json.loads(line)["parse"]
            blocks = receipt["blocks"]
            if render_blocks(blocks) != expected[key]:
                continue
            if any(hashlib.sha256(b["text"].encode()).hexdigest() != b.get("sha256") for b in blocks):
                raise ValueError(f"Invalid source block checksum for PMID {key[0]}")
            if receipt.get("missing_source_blocks"):
                raise ValueError(f"Incomplete source block extraction for PMID {key[0]}")
            expected.pop(key)
            fields, moves = reassign_other(blocks)
            if moves:
                changes[key] = fields
                move_records.extend({"pmid": key[0], "pmcid": key[1], **move} for move in moves)
            if not expected:
                break
    if expected:
        example = next(iter(expected))
        raise ValueError(f"Missing matching source blocks for {len(expected)} articles, including PMID {example[0]}")
    return changes, move_records


def missing_sections(frame):
    return frame[list(BODY)].apply(section_is_missing)


def complete_pairs(frame):
    missing = missing_sections(frame).any(axis=1)
    complete = frame.loc[~missing]
    labels = complete.groupby(["split", "target_meta_pmid"])["label"].transform("nunique")
    keep = pd.Series(False, index=frame.index)
    keep.loc[complete.index] = labels.eq(2)
    reasons = pd.Series("", index=frame.index)
    reasons.loc[missing] = "missing_sections"
    reasons.loc[~missing & ~keep] = "single_label_review"
    return keep, reasons


def stats(frame):
    empty = missing_sections(frame)
    return {
        "rows": len(frame),
        "unique_papers": frame["pmid"].nunique(),
        "target_reviews": frame["target_meta_pmid"].nunique(),
        "rows_with_missing_sections": int(empty.any(axis=1).sum()),
        "blank_by_section": {field: int(empty[field].sum()) for field in BODY},
        "by_topic": frame["topic_id"].value_counts().to_dict(),
        "by_label": frame["label"].value_counts().to_dict(),
        "by_article_type": frame["article_type"].value_counts().to_dict(),
    }


def write_rows(path, columns, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def load_tokenizer(run):
    from transformers import AutoTokenizer

    provenance = json.loads((run / "splits/run_provenance.json").read_text())
    name = provenance["tokenizer_runtime"]["identifier"]
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, trust_remote_code=False, local_files_only=True)
    return tokenizer, name


def refresh_derived(frame, original, tokenizer):
    touched = pd.Series(False, index=frame.index)
    for field in MOVABLE:
        changed = frame[field].fillna("").ne(original.loc[frame.index, field].fillna(""))
        if changed.any():
            touched |= changed
            frame.loc[changed, f"{field}_llama3_tokens"] = [
                str(count) for count in token_lengths(frame.loc[changed, field], tokenizer)
            ]
    derived = _add_benchmark_usable_columns(frame.loc[touched].copy())
    columns = [
        *(f"{field}_chars" for field in (*SECTIONS, "discussion_conclusion")),
        "has_abstract", "has_intro", "has_methods", "has_results", "has_discussion",
        "has_conclusion", "has_canonical_body", "canonical_body_chars", "other_dominant",
        "other_huge", "benchmark_usable_strict",
    ]
    frame.loc[touched, columns] = derived[columns].astype(str)


def write_splits(frame, directory):
    directory.mkdir(parents=True)
    for name in SPLITS:
        part = frame.loc[frame["split"].eq(name), RELEASE_SCHEMA.names]
        table = pa.Table.from_pandas(part, schema=RELEASE_SCHEMA, preserve_index=False).replace_schema_metadata(None)
        pq.write_table(table, directory / f"{name}_clean.parquet", compression=PARQUET_COMPRESSION,
                       compression_level=PARQUET_COMPRESSION_LEVEL, use_dictionary=False)
    return {name: sha(directory / f"{name}_clean.parquet") for name in SPLITS}


def clean_arm(run, destination):
    paths = {split: run / "splits" / f"{split}_clean.parquet" for split in SPLITS}
    hashes = {name: sha(path) for name, path in paths.items()}
    frames = []
    for name, path in paths.items():
        frame = pq.read_table(path).to_pandas()
        if list(frame.columns) != RELEASE_SCHEMA.names:
            raise ValueError(f"Expected canonical Parquet schema in {path}")
        frames.append(frame.assign(split=name))
    original = pd.concat(frames, ignore_index=True)
    if original.duplicated(["target_meta_pmid", "pmid"]).any():
        raise ValueError(f"Duplicate review-paper pairs in {run}")
    if not original["label"].isin(["0", "1"]).all():
        raise ValueError(f"Invalid citation labels in {run}")
    changes, moves = audited_changes(original, run / "splits/quality/generation_audit.jsonl")
    revised = original.copy()
    for index, key in enumerate(original[["pmid", "pmcid"]].itertuples(index=False, name=None)):
        if key in changes:
            revised.loc[index, list(MOVABLE)] = [changes[key][field] or None for field in MOVABLE]
    keep, reasons = complete_pairs(revised)
    if missing_sections(revised.loc[keep]).any().any():
        raise ValueError("Cleaned output contains missing required sections")

    tokenizer_name = None
    if changes:
        tokenizer, tokenizer_name = load_tokenizer(run)
        titles = original["title"]
        if [str(n) for n in token_lengths(titles, tokenizer)] != original["title_llama3_tokens"].tolist():
            raise ValueError(f"Cached tokenizer does not reproduce the recorded title counts for {run}")
        refresh_derived(revised, original, tokenizer)
    section_identifiers = ["split", "target_meta_pmid", "topic_id", "pmid", "pmcid", "label", "full_text"]
    if not revised[section_identifiers].equals(original[section_identifiers]):
        raise ValueError("Section recovery changed protected text or pair identities")
    final = revised.loc[keep].copy()
    missing = missing_sections(revised)
    dropped = revised.loc[~keep, list(DROP_COLUMNS)].copy()
    dropped["reason"] = reasons.loc[~keep]
    dropped["missing_sections"] = missing.loc[~keep].apply(
        lambda row: ", ".join(field for field in BODY if row[field]), axis=1,
    )

    recovered_hashes = write_splits(revised, destination / "recovered")
    complete_hashes = write_splits(final, destination / "splits")
    write_rows(destination / "reassigned_sections.csv", MOVE_COLUMNS, moves)
    dropped.to_csv(destination / "dropped_pairs.csv", index=False)
    if any(hashes[name] != sha(path) for name, path in paths.items()):
        raise ValueError(f"Original splits changed while reading {run}")

    def distribution(name):
        return {phase: stats(frame.loc[frame["split"].eq(name)])
                for phase, frame in (("input", original), ("reassigned", revised),
                                     ("kept", final), ("dropped", revised.loc[~keep]))}

    originally_missing = missing_sections(original)
    return {
        "tokenizer": tokenizer_name,
        "input_sha256": hashes,
        "output_sha256": complete_hashes,
        "recovered_sha256": recovered_hashes,
        "empty_complete_splits": [name for name in SPLITS if name not in set(final["split"])],
        "input": stats(original), "reassigned": stats(revised),
        "kept": stats(final), "dropped": stats(revised.loc[~keep]),
        "dropped_by_reason": reasons.loc[~keep].value_counts().to_dict(),
        "papers_with_reassignments": len(changes),
        "reassigned_blocks_by_section": {
            field: sum(move["blocks"] for move in moves if move["section"] == field) for field in (*BODY, "other")
        },
        "blank_cells_recovered_by_section": {
            field: int((originally_missing[field] & ~missing[field]).sum()) for field in BODY
        },
        "by_split": {name: distribution(name) for name in SPLITS},
    }


def add_arguments(parser):
    parser.add_argument("--run", type=Path, required=True, help="Completed single or paired run and its saved parser audit")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the cleaned datasets")


def run_command(args):
    run, output = args.run.resolve(), args.output_dir.resolve()
    if output.exists() or output.is_relative_to(run):
        print("[error] Use a new output directory outside the source run.")
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    directories = {"run": run} if (run / "splits").is_dir() else {
        arm: run / arm for arm in ("qwen", "nemotron")
    }
    with tempfile.TemporaryDirectory(prefix=".clean-sections-", dir=output.parent) as scratch:
        stage = Path(scratch) / "result"
        models = {}
        for arm, source in directories.items():
            destination = stage if arm == "run" else stage / arm
            print(f"[section-clean] Checking {arm} source blocks and splits", flush=True)
            try:
                models[arm] = clean_arm(source, destination)
            except (OSError, ValueError, KeyError) as exc:
                print(f"[error] Section cleaning failed: {exc}")
                return 2
            print(f"[section-clean] {arm}: kept {models[arm]['kept']['rows']:,} of "
                  f"{models[arm]['input']['rows']:,} pairs", flush=True)
        report = {"source_run": str(run), "required_sections": BODY, "models": models}
        (stage / "section_cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    print(f"[section-clean] Report: {output / 'section_cleaning_report.json'}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
