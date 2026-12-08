# Reviewer quickstart

Inspect why a candidate appears in a benchmark, compare its title and abstract
with its Methods section, and export the two candidate rows. The walkthrough
uses the released validation data and runs on a laptop without a GPU.

## Install and download

In a [new Python environment](../README.md#set-up-your-environment), run:

```bash
python -m pip install meta-analysis-screen
meta-screening --version
meta-screening download --cohort nemotron --local-dir benchmark
```

The last command retrieves only the validation split and records its dataset
revision and SHA-256 in `benchmark/nemotron/download_report.json`. Switch to
`--cohort qwen` to inspect the independent Qwen cohort.

## Inspect and export two candidates

Save [the reviewer script](../examples/reviewer_demo.py) as `reviewer_demo.py`
in the working directory, or run it from the offline bundle described below.

```bash
python reviewer_demo.py benchmark/nemotron/validation_clean.parquet --target-pmid 41472878 --condition title_abstract
python reviewer_demo.py benchmark/nemotron/validation_clean.parquet --target-pmid 41472878 --condition methods --export-dir review-sample
```

The output shows a review about semaglutide and cardiovascular outcomes,
candidate PMIDs `38953365` and `36294325`, citation labels `1` and `0`,
and Methods with 1,267 and 1,627 recorded Llama 3 tokens, respectively.
The terminal preview is shortened for display. The export contains
`candidates.csv` with candidate metadata and `review.parquet` with the same
two rows and all fields. Omit `--target-pmid` to use the first review that has
both labels, or change `--condition` to inspect another section.

Citation label `1` means the candidate matched a checked reference. Label
`0` means it did not match the checked references. A reviewer still decides
study eligibility.

## Run two live predictions

Install `meta-analysis-screen[tokenizer]` and follow the
[model and tokenizer setup](../README.md#model-and-data-access). For the example
below, start Ollama and make `llama3:8b` and its tokenizer available locally.
The command uses the same two rows exported above.

```bash
meta-screening screen --split-file review-sample/review.parquet --split-name validation --candidate-text-col methods --api-base http://127.0.0.1:11434/v1 --model llama3:8b --tokenizer meta-llama/Meta-Llama-3-8B-Instruct --max-context-tokens 4096 --no-batch-endpoint --limit 2 --out live-methods.csv
```

Substitute your own OpenAI-compatible endpoint, served model ID, matching
tokenizer and context size as needed. Inspect `predicted_label`, `score`,
`parsed_ok`, `error` and `candidate_truncated` in the exported CSV. Use
a new output filename for each condition. See the
[screening guide](INFERENCE.md#rehearse-on-validation) for endpoint requirements.

## Explore offline

Once installed, the package can inspect cached Parquet files and export rows
without a server or network connection. For conference use, the author can
supply the two-row offline bundle with the reviewer script, source attribution,
checksums and four saved screening outputs. From the unpacked bundle:

```bash
python reviewer_demo.py validation_sample.parquet --condition methods --export-dir review-sample
python reviewer_demo.py validation_sample.parquet --condition title_abstract --predictions saved_predictions.csv
python reviewer_demo.py validation_sample.parquet --condition full_text --predictions saved_predictions.csv --export-dir saved-full
```

The second and third commands display **precomputed** `llama3:8b` validation
predictions. The archived full-text run truncated candidate text. The display
includes the truncation flag and the stored candidate-text token count.
The example was chosen to show two conditions yielding different predictions
for one candidate. Use the paper's held-out results to assess performance.

## Configure a new topic

Open the [bounded example config](../configs/cardiology_smoke.yaml). The topic
entry gives the PubMed query and scope rules, and the `llm` entry selects the
generation model. Follow [Configure a new topic](INFERENCE.md#configure-a-new-topic)
for the bounded build and its NCBI, Ollama and PMC Open Access prerequisites.
