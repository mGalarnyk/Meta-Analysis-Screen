# Usage

[Set up your environment](../README.md#set-up-your-environment) first. Run the
commands below from your working directory.

- [Build a dataset for a new topic](#configure-a-new-topic) with a compatible Ollama model.
- [Download and inspect the benchmark](#download-and-inspect-a-cohort) on CPU.
- [Screen two validation rows](#rehearse-on-validation) to try a model.
- [Reproduction and available artifacts](#reproduction) for evaluation and release procedures.

## Download and inspect a cohort

Install from PyPI and download just the 122-pair Nemotron validation split.
This step needs internet access and runs on CPU without a Hub account or
model server.

```bash
python -m pip install meta-analysis-screen
meta-screening --version
meta-screening download --cohort nemotron
```

The files and `download_report.json` are saved under the cohort directory.

```text
data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/
```

For every split, add `--all-splits`. Use `--cohort qwen` for the other cohort.
The report records the resolved Hugging Face commit, row counts, and computed
SHA-256 hashes. Pass `--revision` with that commit to download the same files
again. Nemotron contains 485 train, 122 validation, and 106 test pairs. Qwen
contains 1,591 train, 313 validation, and 283 test pairs.

Export the validation rows to a spreadsheet-readable CSV.

```bash
meta-screening excel-preview --input data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/validation_clean.parquet
```

Open `validation_clean_excel_preview.csv` next to the Parquet file. Each row is
one review–paper pair. Label `1` means the paper matched a checked
citation in the review. Label `0` means the paper was retrieved with no match
in the checked references. These labels support citation prioritization for
human screening. See the [dataset reference](DATASET.md) for split rules,
section fields, and the complete bundle with article attribution and licenses.

To inspect just two pairs in Python, read the same Parquet file and compare
the title and abstract with the Methods excerpt:

```python
import pandas as pd

path = "data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/validation_clean.parquet"
columns = ["research_question", "title", "label", "title_abstract", "methods"]
for row in pd.read_parquet(path, columns=columns).head(2).itertuples(index=False):
    print(row.research_question, row.title, f"Citation label {row.label}", sep="\n")
    print("Title and abstract", row.title_abstract[:300], sep="\n")
    print("Methods", row.methods[:300], sep="\n")
```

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
parsed `predicted_label` is binary. The client computes `score` from the
log probabilities of labels `0` and `1` when both are available. The default
prompt requests a label. A separate [justification template](../src/meta_screening/prompts/screening_justification.txt)
documents the label-and-justification format.
If the endpoint requires authentication, use `--api-key` with a value from
your shell environment. A local tokenizer path also works. Gated tokenizer
downloads require access and a read token.

The generation model proposes questions and helps check candidate scope during
construction. The screening endpoint scores candidate papers after generation.
Parser and source validation use extraction and consistency checks. Optional
model-based section spot checks are a separate workflow.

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

To try another Ollama model, choose a fresh output directory and check that it
can return the required structured generation and verification responses.
Omit `--pull` if the model is already installed. For a bounded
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
[PMC lookup](#choose-an-oa-index) and the
[Llama 3 tokenizer](../README.md#model-and-data-access) used for export
token counts. The example uses Qwen, separate from the primary Nemotron build.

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

## Prepare the cohort

For a controlled comparison, use the same review–paper pairs for every input
condition within one cohort. Download all three splits and use a new output
directory for each comparison.

```bash
meta-screening download --cohort nemotron --all-splits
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
The package provides stored and combined views such as `discussion_conclusion`.
The manuscript's cumulative input sequence uses additional prepared
conditions. It has no dedicated preset in the packaged CLI.

`screen-metrics` produces a pooled summary. For review-level ranking metrics,
group by target review and resolve tied scores independently of the release
file order, which places cited papers first within each test review. Check
score coverage before ranking. The local client records a ranking score when
the model server returns both label log-probabilities. Report the cohort
revision, prompt hash, settings, and pair and review counts with the results.

## Reproduction

Record the dataset revision and file hashes from `download_report.json`.
Use [the dataset release procedure](SETUP.md) for the paired generation and
curation workflow. See the [screening prompt reference](PROMPTS.md#screening)
for the packaged prompt.

To check the packaged metrics on CPU, use these saved Nemotron validation
scores for [title and abstract](../examples/nemotron_validation_title_abstract_scores.csv)
and [full text](../examples/nemotron_validation_full_text_scores.csv).
Run from the repository root, or save both CSVs under `examples/`.

```bash
meta-screening screen-metrics \
  examples/nemotron_validation_title_abstract_scores.csv \
  examples/nemotron_validation_full_text_scores.csv \
  --out-json validation-metrics.json
```

The scores are from a demonstration run of Llama 3.1 8B Instruct served
in Ollama as `llama31-8k`, with a context limit of 8,192 tokens and
prompt hash `249e572a27a20b51`. The 122 pair identities and labels match the
published Nemotron validation file at revision
`fa6d97477b610248d94664c923c7348e8a88b7ed`. The CSVs retain the two label
log probabilities, derived scores, and truncation flags. They omit article
text and free-form model responses. The archived run truncated 94 full-text
inputs.

This example recomputes metrics across pooled validation rows, including
pooled WSS@95% when ranking scores are complete. The manuscript aggregates
PR-AUC and workload metrics by review. Exact reproduction of its test tables
would also require the complete test predictions, per-condition settings,
and review-macro metric and table-generation code. Those artifacts are
unavailable in this release.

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
- [Package release](PACKAGE_RELEASE.md) covers wheel verification and PyPI.
