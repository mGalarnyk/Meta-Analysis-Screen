# Source-grounded dataset construction

The paired workflow runs Nemotron 3 Nano 30B and Qwen 2.5 14B through Ollama.
Each arm uses temperature 0 and seed 42 and records the model digest. The
Llama 3 tokenizer provides token counts. Generation and screening are separate
tasks. See the [usage guide](INFERENCE.md) and [release reproduction](SETUP.md).

## Retrieve and verify

The [cardiology configuration](../configs/cardiology_three_topic.yaml)
defines preventive cardiology, cardio-oncology, and pharmacology. Target
reviews use a publication lower bound of January 1, 2024. The paired
experiment searches up to 1,500 targets per topic in PubMed relevance order.

An accepted target has at least 15 linked references, three usable cited
papers, and ten verified uncited papers. Candidate retrieval targets nine
uncited papers per usable cited paper. Strict searches process 200-record
pages with a 9,999-record cap. When that search yields fewer than ten
verified uncited candidates, one bounded fallback relaxes the lexical
search while retaining the topic, date, and candidate verification rules.

The generation model proposes a question and search profile using the
target title and abstract. Scope and candidate checks require source
evidence. Malformed and uncertain responses cannot establish acceptance.
The candidate's latest plausible publication date must be on or before the
target's earliest plausible publication date. The saved intervals retain
the source date precision. This boundary approximates availability by
publication and does not recover the target's search end date.

The fixed development manifest excludes 67 target and 4,408 candidate
PMIDs. Split assignment groups rows by target review with seed 42 and
70/15/15 fractions. Candidate PMID pruning limits split leakage. Retained
review groups have both citation classes.

## Parse and curate

The parser reads saved PMC JATS and extracts title, abstract, body sections,
and source-order full text. It uses section metadata, explicit headings,
and documented source-backed recovery. Journal metadata comes from JATS.
The data retain missing optional values when the sources lack evidence.
Canonical Parquet has 74 nullable-string columns. Spreadsheet previews
shorten long text.

The [release step](HF_DATASET_CARD.md) requires complete section inputs and
eligible article-level license evidence. It reconciles uncited records
against identifiable references in target JATS, excludes retracted and
documented scope errors, and checks PMID, PMCID, and DOI separation between
splits. Every retained ranking group has both labels. Label 1 means cited
in the checked references. Label 0 means a retrieved candidate with no
match in the checked references. The benchmark evaluates citation
prioritization for human screening.

## Reproducibility and limits

A run records effective settings, source XML, PubMed searches, model
responses, split decisions, parse receipts, and stage timing. Checkpoints
retain completed work on interruption. Exact offline replay uses the
recorded inputs and implementation snapshot. A live repeat can differ in
search membership, ranking, and model decisions. See the
[generation-model comparison](GENERATION_ABLATION.md).

Automated checks verify source provenance, dates, identity separation, text
coverage and stable curation. Bibliographic matches can miss references
without usable identifiers or titles. Model-generated questions and topical
fit require expert review for an accuracy estimate. Complete-case and
rights filtering change the cohort, and small topic-specific review counts
limit subgroup inference.
