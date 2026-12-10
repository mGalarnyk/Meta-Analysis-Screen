# meta-analysis-screen

**Build full-text literature-screening datasets for user-defined biomedical topics.**

`meta-analysis-screen` is a configurable Python toolkit for systematic reviews
and meta-analyses. Define a biomedical topic, PubMed query, and retrieval
limits in YAML. Choose a compatible Ollama generation model to propose
review questions and find related papers. The toolkit extracts sections
from PubMed Central Open Access articles and exports citation-labeled splits
with audit reports.

Choose a screening model separately to see how it prioritizes the same
papers using titles and abstracts, individual sections, or full text.

[Build guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#configure-a-new-topic) ·
[Reviewer quickstart](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#download-and-inspect-a-cohort) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Source](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Quickstart

### Install

Use Python 3.10 or later. The package installs the `meta-screening` command.

```bash
python -m pip install meta-analysis-screen
```

### Build a dataset for your own topic

The [custom-topic guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#configure-a-new-topic)
includes a sleep apnea configuration and setup for Ollama, NCBI, the PMC
lookup, and the tokenizer extra. Save the example as `topic.yaml` and run:

```bash
meta-screening generate qwen2.5:14b --config topic.yaml \
  --output-dir runs/sleep-apnea
```

The example bounds the search to 25 target reviews. A successful run writes
Parquet splits and audit reports. Use
[release curation](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/HF_DATASET_CARD.md)
to check reference matches, section completeness, and article rights before
redistributing full text.

### Download the benchmark

Start with the 122 Nemotron validation pairs. Each pair connects a review
question to one candidate paper.

```bash
meta-screening download --cohort nemotron --local-dir benchmark
```

Add `--all-splits` for train, validation, and test, or use `--cohort qwen` for
the second cohort.

### See what the model can read

```bash
meta-screening excel-preview --input benchmark/nemotron/validation_clean.parquet
```

Open `validation_clean_excel_preview.csv` beside the Parquet file to see the
questions, paper sections, and citation labels. Each label records whether the
paper matched a checked reference in its review.

### Screen two candidates

The first two candidates come from a review on whether cardiac MRI
measurements can predict heart outcomes. Start Ollama with `llama3:8b`
and set up its matching tokenizer. [Screening setup](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#rehearse-on-validation).

```bash
python -m pip install "meta-analysis-screen[tokenizer]"
```

```bash
meta-screening screen \
  --split-file benchmark/nemotron/validation_clean.parquet \
  --split-name validation --candidate-text-col title_abstract \
  --api-base http://127.0.0.1:11434/v1 --model llama3:8b \
  --tokenizer meta-llama/Meta-Llama-3-8B-Instruct \
  --max-context-tokens 4096 --no-batch-endpoint \
  --limit 2 --out predictions.csv
```

Open `predictions.csv` to see the model's judgments. To compare the same two
papers using their methods, rerun with `--candidate-text-col methods` and
`--out predictions-methods.csv`.

## License

The code is available under [AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).
Released articles retain their documented CC BY or CC0 terms.
[Dataset attribution and citation](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset#licensing-and-citation).
[Cite the software](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/CITATION.cff).
