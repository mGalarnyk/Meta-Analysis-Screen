# Usage

[Set up your environment](../README.md#set-up-your-environment) first. Run the
commands below from your working directory.

- [Download and inspect the benchmark](#download-and-inspect-a-cohort) to see the data.
- [Reviewer quickstart](DEMO.md) for two real candidates, a CPU-only preview, and optional screening.
- [Screen two validation rows](#rehearse-on-validation) to try a model.
- [Build a small dataset](#build-a-small-dataset) to try retrieval and parsing.
- [Generate with another Ollama model](#generate-with-another-ollama-model) to build a separate cohort.

## Download and inspect a cohort

Download the Nemotron train, validation, and test Parquet files. Substitute
`qwen` for `nemotron` to use the separate Qwen cohort.

```text
meta-screening download --cohort nemotron --all-splits
```

The files and `download_report.json` are saved under the cohort directory.

```text
data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/
```

The report records the resolved Hugging Face commit, row counts, and computed
SHA-256 hashes. Pass `--revision` with that commit to download the same files
again. Nemotron contains 485 train, 122 validation, and 106 test pairs. Qwen
contains 1,591 train, 313 validation, and 283 test pairs.

Open Python and read the validation file with pandas.

```python
from pathlib import Path

import pandas as pd

cohort = Path("data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron")
validation = pd.read_parquet(cohort / "validation_clean.parquet")
print(validation[["research_question", "title", "label"]].head(2).to_string(index=False))
```

Each row is one review–paper pair. Label `1` means the paper matched a checked
citation in the review. Label `0` means the paper was retrieved with no match
in the checked references. These labels support citation prioritization for
human screening. See the [dataset reference](DATASET.md) for split rules,
section fields, and the complete bundle with article attribution and licenses.

## Rehearse on validation

This two-row check uses the downloaded validation split. Start Ollama and run
`ollama list`. If `llama3:8b` is missing, run `ollama pull llama3:8b`. Use the
matching Llama 3 tokenizer from the [README setup](../README.md#model-and-data-access).

**macOS or Linux**

```bash
meta-screening screen \
  --split-file data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/validation_clean.parquet \
  --split-name validation --candidate-text-col title_abstract \
  --api-base http://127.0.0.1:11434/v1 --model llama3:8b \
  --tokenizer meta-llama/Meta-Llama-3-8B-Instruct \
  --max-context-tokens 4096 --no-batch-endpoint \
  --limit 2 --out runs/validation-title-abstract.csv
```

<details>
<summary>Windows PowerShell command</summary>

```powershell
meta-screening screen `
  --split-file data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/validation_clean.parquet `
  --split-name validation --candidate-text-col title_abstract `
  --api-base http://127.0.0.1:11434/v1 --model llama3:8b `
  --tokenizer meta-llama/Meta-Llama-3-8B-Instruct `
  --max-context-tokens 4096 --no-batch-endpoint `
  --limit 2 --out runs/validation-title-abstract.csv
```

</details>

Check that both CSV rows have `parsed_ok=1` and an empty `error` field.
The two-row run verifies connectivity and output parsing. To try a different
input, use `--candidate-text-col methods` or `full_text` and change the output
filename. The model receives the review title and question, and the selected
candidate text.

For a remote OpenAI-compatible server, set `--api-base` to its endpoint and
use its served model ID, matching tokenizer, and context size.
An endpoint must support chat completions with structured JSON output. A
binary prediction may be present with an empty `score` if the endpoint does
not return both label log probabilities.

## Build a small dataset

Complete the [NCBI and Ollama setup](../README.md#model-and-data-access).
Use the bundled smoke configuration with Qwen 2.5 14B. If the model is missing
from `ollama list`, run `ollama pull qwen2.5:14b`.

### Choose an OA index

In a fresh build workspace, download and decompress the published PubMed
Central Open Access lookup. It maps PubMed IDs to PMC IDs.

```text
hf download roymgabriel/meta-analysis-screen-dataset oa/oa_file_list.csv.gz oa/oa_index_source.json --repo-type dataset --local-dir data
python -m gzip -d data/oa/oa_file_list.csv.gz
```

The build uses `data/oa/oa_file_list.csv` to locate articles and retrieves
source records separately. To create a fresh index from current NCBI data,
run `meta-screening prepare-oa-index --oa-source pubmed`.

### Check setup and run the build

```text
meta-screening doctor --config bundled:smoke --skip-tokenizer
meta-screening build --config bundled:smoke --output-dir runs/smoke-001 --num-per-topic 25
```

For a smoke run with token counts, obtain access to the
[default Llama 3 tokenizer](../README.md#model-and-data-access), run `doctor`
without `--skip-tokenizer`, and add `--add-token-counts --token-batch-size 8`
to the build command.

Read `runs/smoke-001/splits/smoke_ready_report.json` for the build checks.
A smoke run can produce an empty held-out split. Use a fresh output directory
for a new run.

## Generate with another Ollama model

Use `meta-analysis-screen` 0.2.3 or later with the `tokenizer` extra. Start
Ollama, run `meta-screening init`, and have the [OA index](#choose-an-oa-index)
and [tokenizer](../README.md#model-and-data-access) ready.

```text
meta-screening generate qwen2.5:14b --pull --output-dir runs/qwen-001
```

Replace `qwen2.5:14b` with another Ollama model tag and choose a fresh output
directory. Omit `--pull` if the model is already installed. For a bounded
Nemotron 3 Nano build, disable thinking to match the benchmark setting and
leave the response budget available for the structured output:

```text
meta-screening generate nemotron-3-nano:30b --num-per-topic 100 --output-dir runs/nemotron-demo --think off
meta-screening audit --raw runs/nemotron-demo/raw.csv --split-dir runs/nemotron-demo/splits --out runs/nemotron-demo/audit_report.json
```

For Nemotron 3.5 Super, use `nemotron-3.5-super:120b` with Ollama 0.40.5 or
later and add `--think off`.

The bundled recipe searches up to 1,500 target reviews per topic with one
candidate-verification worker. The command saves the model digest and
configuration and writes audited Parquet splits under `splits/`. Use
`--config path/to/recipe.yaml` for different topics or retrieval settings.
Resume an interrupted run with its original output directory.

```text
meta-screening generate --resume --output-dir runs/qwen-001
```

For a curated bundle, follow the [release curation steps](HF_DATASET_CARD.md)
with the completed run directory.

### Configure a new topic

Copy [the bounded smoke configuration](../configs/cardiology_smoke.yaml) to
`topic.yaml` in your build workspace. Edit the `topics` entry, including
`topic_id`, `topic_name`, `topic_research_question`, `target_meta_query`,
`required_concept_groups` and `scope_policy`. Retain the `smoke` validation
profile for a small retrieval check.

```text
meta-screening doctor --config topic.yaml --skip-tokenizer
meta-screening build --config topic.yaml --output-dir runs/topic-smoke --num-per-topic 25
```

The bound limits target reviews searched for the topic. The number of candidate
papers returned depends on the query and validation filters.

## Prepare the cohort

For a controlled comparison, use the same review–paper pairs for every input
condition within one cohort. This Bash example prepares the Nemotron files
downloaded above. Use a new output directory for each comparison.

```bash
split_dir=data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron
cohort=runs/inference-nemotron
meta-screening prepare-inference --split-dir "$split_dir" --output-dir "$cohort" \
  --condition title --condition abstract --condition title_abstract \
  --condition introduction --condition methods --condition results \
  --condition discussion --condition conclusion --condition discussion_conclusion \
  --condition full_text \
  --require-topic preventive_cardiology_risk \
  --require-topic cardio_oncology --require-topic pharmacology
```

The command drops pairs with missing required text and reviews that lose
either label. Inspect `inference_cohort.json` and `dropped_rows.csv` in the
output directory. A nonzero exit indicates insufficient coverage for the
requested conditions. Both published cohorts retain all pairs for these ten
conditions. Report the actual denominator when using a different cohort or
condition set.

## Score the held-out split

Freeze the model, tokenizer, prompt, context limit, and decoding settings
using validation. In the same Bash terminal, run the following example with
the Ollama settings used in the rehearsal.

```bash
(
  set -e
  predictions=()
  for condition in title_abstract methods full_text; do
    output="$cohort/test-$condition.csv"
    meta-screening screen \
      --split-file "$cohort/test.parquet" --split-name test \
      --candidate-text-col "$condition" \
      --api-base http://127.0.0.1:11434/v1 --model llama3:8b \
      --tokenizer meta-llama/Meta-Llama-3-8B-Instruct \
      --max-context-tokens 4096 --no-batch-endpoint --out "$output"
    predictions+=("$output")
  done
  meta-screening screen-metrics "${predictions[@]}" --out-json "$cohort/test-metrics.json"
)
```

`full_text` follows source reading order. The runner may truncate long inputs
to fit the model. Check `input_tokens`, `candidate_truncated`, and parsed
coverage in the prediction CSV. To screen budgeted excerpts, include
`screening_evidence_2k`, `screening_evidence_4k`, or `screening_evidence_8k`
when preparing and screening the cohort.

`screen-metrics` produces a pooled summary. For review-level ranking metrics,
group by target review and resolve tied scores independently of the release
file order, which places cited papers first within each test review. Check
score coverage before ranking. The local client records a ranking score when
the model server returns both label log-probabilities. Report the cohort
revision, prompt hash, settings, and pair and review counts with the results.

## Reproduction

Record the dataset revision and file hashes from `download_report.json`.
Use [the dataset release procedure](SETUP.md) for the paired generation and
curation workflow. The scoring walkthrough above verifies the packaged
client, its prompt, and candidate-level exports. Exact reproduction of the
manuscript tables also requires the per-condition run configurations and
review-macro PR-AUC implementation used for the reported results. The
[screening prompt reference](PROMPTS.md#screening) describes the available
templates.

## Troubleshooting and reference

- A missing config error means the path cannot be read. Use
  `bundled:smoke` or pass the local file with `--config`.
- If the dataset download fails, check network access and the revision. Retain
  the downloaded split for offline inspection.
- If screening fails, check the served model ID, tokenizer access and API base.
  Read `error` and `parsed_ok` in the prediction CSV before using the scores.
- [Generation methodology](METHODOLOGY.md) explains retrieval, checks, and
  limitations. The [generation ablation](GENERATION_ABLATION.md) records run
  timings and live-repeat results.
- [Prompts](PROMPTS.md), [tokenization](TOKENIZATION.md), and
  [parser repair](PARSER_REPAIR.md) document individual pipeline components.
- [Flyte screening](FLYTE2.md) covers cluster execution.
  [Package release](PACKAGE_RELEASE.md) covers wheel verification and PyPI.
