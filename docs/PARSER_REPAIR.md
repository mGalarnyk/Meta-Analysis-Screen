# Validate and recover parsed sections

Use a completed build and its saved PMC XML, parser audit, and canonical
Parquet splits. The parser retains source reading order in `full_text`.
Canonical section fields assign source text to headings for ablation.
A blank field can reflect an unstructured review, a protocol with no results,
an ambiguous heading, or a missed assignment.

## Check a build against saved XML

From the checkout with the [project environment](../README.md#set-up-your-environment) active,
point to one completed arm of a paired run. The command verifies saved
source checksums and reparses articles using the parser version recorded in
their receipts. It writes source checks and article rights evidence to a
separate directory.

```bash
python scripts/validate_licenses.py --run runs/paired-001/nemotron \
  --output-dir runs/paired-001-nemotron-source-audit --all-papers --reparse
```

Inspect `report.json` for `source_checks_passed`,
`parser_replay_candidates`, and `parser_replay_failures`. A matching
parse verifies deterministic extraction. Audit section interpretation
against the original headings, surrounding text, and article type.

## Recover source-backed sections

```bash
meta-screening clean-sections --run runs/paired-001 \
  --output-dir runs/paired-001-section-cleaned
```

The command checks that saved source blocks reproduce the original text
before moving blocks under explicit headings or supported inline cues.
It preserves every original pair in `recovered/` and writes a
five-section complete subset in `splits/` for each arm.
`reassigned_sections.csv` records source paths and reassignment rules.
`dropped_pairs.csv` identifies incomplete pairs and reviews with only
one remaining label. The original inputs remain available for replay.

For study-specific inference, build a [common cohort](INFERENCE.md) from
`recovered/`. Apply the [release curation checks](HF_DATASET_CARD.md) before
sharing full-text files.

## Review a suspected parser defect

Record the PMID, PMCID, source XML checksum, parser version, expected text,
and source location. Check whether the apparent defect is missing content
or a section assignment. A prospective protocol can describe outcome
measures without reporting results. Preserve combined or unstructured
prose when the source gives no reliable boundary.

When a code fix is warranted, add a minimized XML fixture and assert the
expected output, including the unchanged reading order. Run the parser
regressions before applying the change to a new output directory:

```bash
python -m pytest -q tests/test_generation_quality.py tests/test_clean_sections.py
```

The optional model-based spot check uses prepared text views and may
truncate excerpts. Treat its output as review leads for comparison with
the source. The agent-assisted repair modules are research scaffolds.
