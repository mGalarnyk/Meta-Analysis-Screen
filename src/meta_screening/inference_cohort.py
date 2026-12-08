"""Prepare one complete-case cohort shared by the selected screening conditions."""
from __future__ import annotations

import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .replay_dataset import sha
from .screening_evidence import candidate_source_columns
from .text_fields import MISSING_TEXT, SECTION_COLS, section_is_missing

SPLITS = ("train", "validation", "test")
PAIR = ("target_meta_pmid", "pmid")
REQUIRED = (
    *PAIR, "meta_id", "topic_id", "label", "target_meta_pub_date",
    "research_question", "target_meta_title",
)
REVIEW = "target_meta_pmid"


def summarize(frame):
    return {
        "rows": len(frame),
        "reviews": frame[REVIEW].nunique(),
        "by_label": {label: int(frame.label.eq(label).sum()) for label in ("0", "1")},
        "by_topic": {
            topic: {
                "rows": len(group),
                "reviews": group[REVIEW].nunique(),
                "by_label": {label: int(group.label.eq(label).sum()) for label in ("0", "1")},
            }
            for topic, group in frame.groupby("topic_id")
        },
    }


def prepare_cohort(split_dir: Path, output_dir: Path, conditions, required_topics=(), min_reviews=1):
    """Keep immutable split membership and a common denominator across conditions."""
    split_dir, output_dir = split_dir.resolve(), output_dir.resolve()
    if output_dir.exists():
        raise ValueError(f"Inference preparation requires a new output directory: {output_dir}")
    if min_reviews < 1:
        raise ValueError("The minimum review count must be at least one")
    conditions = list(dict.fromkeys(conditions))
    sources = {
        condition: candidate_source_columns(condition)
        for condition in conditions
    }
    text_columns = list(dict.fromkeys(column for fields in sources.values() for column in fields))
    if not text_columns:
        raise ValueError("Select at least one screening condition")
    components = {
        "title_abstract": ("title", "abstract"),
        "discussion_conclusion": ("discussion", "conclusion"),
    }
    columns = list(dict.fromkeys([
        *REQUIRED, *text_columns, *(part for name in text_columns for part in components.get(name, ())),
    ]))
    report = {
        "source_split_dir": str(split_dir),
        "conditions": sources,
        "runtime": {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pa.__version__},
        "required_topics": sorted(set(required_topics)),
        "min_reviews_per_topic_per_split": min_reviews,
        "splits": {},
    }
    seen_reviews, seen_candidates = set(), set()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".inference-") as temporary:
        staging = Path(temporary) / "cohort"
        staging.mkdir()
        drops = []
        for split in SPLITS:
            path = split_dir / f"{split}_clean.parquet"
            original_hash = sha(path)
            parquet = pq.ParquetFile(path)
            absent = set(columns) - set(parquet.schema_arrow.names)
            if absent:
                raise ValueError(f"{split} lacks required columns: {', '.join(sorted(absent))}")
            frame = parquet.read(columns=columns).to_pandas().astype("string")
            missing = frame.apply(lambda col: col.str.fullmatch(MISSING_TEXT, na=True))
            for section in (*SECTION_COLS, "discussion_conclusion"):
                if section in frame:
                    missing[section] = section_is_missing(frame[section])
            if missing[[*PAIR, "label", "meta_id", "topic_id"]].any().any() or not frame.label.isin(["0", "1"]).all():
                raise ValueError(f"{split} has a missing identity, topic, or invalid citation label")
            if frame.duplicated(list(PAIR)).any():
                raise ValueError(f"{split} contains duplicate review–paper identities")
            dates = frame.loc[~missing.target_meta_pub_date, "target_meta_pub_date"]
            if pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce").isna().any():
                raise ValueError(f"{split} contains a malformed target publication date")
            reviews, candidates = set(frame[REVIEW]), set(frame.pmid)
            if reviews & seen_reviews or candidates & seen_candidates:
                raise ValueError(f"{split} has review or candidate PMID overlap with another split")
            seen_reviews.update(reviews)
            seen_candidates.update(candidates)

            no_text = missing.any(axis=1)
            complete = frame.loc[~no_text]
            groups = complete.groupby(REVIEW)["label"].transform("nunique")
            retained = complete.loc[groups.eq(2)]
            dropped = frame.loc[~frame.index.isin(retained.index)]
            drop_reasons = {
                "missing_text": int(no_text.sum()),
                "single_label_review": int(len(complete) - len(retained)),
            }
            dropped_ids = dropped[[*PAIR, "topic_id", "label"]].copy()
            dropped_ids.insert(0, "split", split)
            dropped_ids["reason"] = no_text.loc[dropped.index].map(
                {True: "missing_text", False: "single_label_review"}
            )
            drops.append(dropped_ids)

            summary = summarize(retained)
            insufficient = [
                topic for topic in report["required_topics"]
                if summary["by_topic"].get(topic, {}).get("reviews", 0) < min_reviews
            ]
            destination = staging / f"{split}.parquet"
            pq.write_table(pa.Table.from_pandas(retained, preserve_index=False), destination, compression="zstd")
            if sha(path) != original_hash:
                raise ValueError(f"Source file changed during inference preparation: {path}")
            report["splits"][split] = {
                "original": summarize(frame),
                "retained": summary,
                "dropped": summarize(dropped),
                "drop_reasons": drop_reasons,
                "missing_by_field": {column: int(count) for column, count in missing.sum().items()},
                "insufficient_topics": insufficient,
                "source_sha256": original_hash,
                "output_sha256": sha(destination),
            }
        report["coverage_passed"] = all(
            item["retained"]["rows"] and not item["insufficient_topics"]
            for item in report["splits"].values()
        )
        pd.concat(drops, ignore_index=True).to_csv(staging / "dropped_rows.csv", index=False)
        (staging / "inference_cohort.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        # Exclusive reservation prevents concurrent preparations from replacing an existing cohort.
        output_dir.mkdir()
        for item in sorted(staging.iterdir(), key=lambda path: path.suffix == ".json"):
            item.replace(output_dir / item.name)
    return report
