# Generation-model ablation

The paired build uses Nemotron 3 Nano 30B for the primary cohort and Qwen
2.5 14B for the generation-model ablation. Each model proposes review
profiles and verifies candidate relevance. The arms share the three topic
queries, source and date rules, parser, splitting policy, and Llama 3 token
counter. Decoding uses temperature 0 and seed 42. Nemotron runs with
reasoning disabled.

To build a single new model arm, use the packaged
[`meta-screening generate` command](INFERENCE.md#generate-with-another-ollama-model).
It runs live retrieval, so use the saved inputs and overlap reports when
interpreting differences between cohorts.

## Build and curation time

The paired run used for the public release built the two cohorts sequentially
with four candidate-verification workers per build.

| Stage | Wall-clock time |
|---|---:|
| Nemotron build | 6 h 4 min |
| Qwen build | 13 h 34 min |
| Paired launcher, including both builds and checks | 19 h 43 min |
| Separate release-curation pass using saved build outputs | 110 s |

Build times include literature retrieval, LLM generation and candidate
verification, full-text parsing, split construction, and token counting.
These are measurements from one run. To measure a new run, use the launcher's
`run_timing.json`, each cohort's `splits/pipeline_timing.json`, and the
`seconds` field in `curation_report.json`.

## Coverage

The paired launcher reports whether every split has the required number of
both-label review groups for each topic. The
[release curation](HF_DATASET_CARD.md) applies additional filters and reports
the resulting per-split coverage. The curated test data contain two
cardio-oncology reviews in Nemotron and three in Qwen.

The arms select different target reviews and candidates. Report each arm on
its own cohort. For an input-section ablation, hold the split, review and
candidate identities fixed within an arm. A score difference between the
two generation arms also reflects cohort composition.

## Live repeatability and offline replay

Two independent builds searched up to 1,500 target reviews per topic.
Retention is the fraction of the first run's canonical pairs that reappeared
in the second, matching target PMID, candidate PMID, and label. These
counts precede release curation.

| Arm | First build | Repeat build | Shared pairs | Pair retention | Cited retention | Uncited retention |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron | 2,831 | 2,869 | 2,179 | 77.0% | 83.5% | 73.2% |
| Qwen | 9,449 | 9,567 | 7,585 | 80.3% | 86.6% | 78.5% |

All shared pairs retained the same label and checked source text. Live search
membership, ranking, and model decisions can vary under the same options.
Exact replay uses saved search results, source snapshots, and model
responses. See the [reproduction guide](SETUP.md) for build and replay commands.

To audit another independent repeat from the same project directory:

```bash
python -m meta_screening.compare_runs \
  --baseline-split-dir runs/paired-001/nemotron/splits \
  --candidate-split-dir runs/paired-002/nemotron/splits \
  --audit-inputs --out runs/paired-002/nemotron/live-comparison.json
```

Use the equivalent Qwen directories to compare that arm. The report gives
review and pair overlap, label agreement, and differences in the saved
retrieval and model inputs.

## Diagnose an individual review

Inspect a completed arm's saved evidence without a live request. Pass the
target PMID and optionally a candidate PMID.

```bash
python scripts/run_nemotron.py inspect --from-run runs/paired-001/nemotron \
  --target-pmid "$TARGET_PMID" --candidate-pmid "$CANDIDATE_PMID"
```

For live diagnosis, `run_nemotron.py pilot` accepts the target PMID, topic,
and candidate search cap. Use a fresh output directory and the same
[NCBI and Ollama setup](../README.md#model-and-data-access).

## Configure a new topic

For a fresh build on the three benchmark topics, start from the
[benchmark topic configuration](../configs/cardiology_three_topic.yaml).
To see how to configure a different topic, save the
[sleep apnea example YAML](../configs/sleep_apnea_example.yaml) as `topic.yaml`.
It searches for meta-analyses on positive airway pressure for obstructive
sleep apnea, a topic outside the published benchmark. Edit the topic name,
question, PubMed query, required concept groups, and scope rules for your own
topic. Set the review publication cutoff and retrieval limits in the same file.

Install the tokenizer extra, start Ollama, and run `meta-screening init`
to set your NCBI contact email and optional API key. Prepare the
[PMC lookup](INFERENCE.md#choose-an-oa-index) and the
[Llama 3 tokenizer](../README.md#model-and-data-access) used for export
token counts. The example uses Qwen 2.5 14B.

```bash
ollama pull qwen2.5:14b
meta-screening doctor --config topic.yaml
meta-screening generate qwen2.5:14b --config topic.yaml --output-dir runs/sleep-apnea
```

The YAML caps the search at 25 target reviews. Yields depend on available
reviews, eligible candidates, and split coverage. A successful run saves
`generation.yaml`, `raw.csv`, the three `splits/*_clean.parquet` files,
`splits/run_provenance.json`, and `splits/audit_report.json`. Run
[release curation](HF_DATASET_CARD.md) before redistributing article text.

### Choose a generation model

Use the tag of a compatible Ollama model as the first argument to
`meta-screening generate`. The tag overrides `llm.model` in the YAML, so
you can reuse the same topic, query, and retrieval settings. Use `--pull`
to download an Ollama model, or omit it for a model already listed by
`ollama list`. Start each build in a new output directory.

For example, use Nemotron 3 Nano with the same topic configuration.
`--think off` disables thinking for this model.

```bash
meta-screening generate nemotron-3-nano:30b --pull --think off \
  --config topic.yaml --output-dir runs/sleep-apnea-nemotron
```

The builder checks that the model can return valid structured JSON before
retrieval. During a build, it also needs valid responses to the question,
search-concept, and candidate verification prompts. Choose a model that
fits your Ollama server. Pick the model for [screening](INFERENCE.md#rehearse-on-validation)
separately through an OpenAI-compatible endpoint.
