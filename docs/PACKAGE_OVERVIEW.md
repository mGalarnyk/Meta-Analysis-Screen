# meta-analysis-screen

**Full-text, section-aware literature screening for systematic reviews and meta-analyses.**

Compare how well language models prioritize papers using titles and abstracts,
individual sections, or full text. Build new screening datasets from PubMed
and PubMed Central (PMC) Open Access with the same toolkit.

[User guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Source](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Install

Use Python 3.10 or later. The package installs the `meta-screening` command.

```bash
python -m pip install meta-analysis-screen
```

## Download the benchmark

```bash
meta-screening download --cohort nemotron --local-dir benchmark
```

Downloads the 122 Nemotron validation pairs. Add `--all-splits` for train,
validation, and test, or use `--cohort qwen` for the second cohort.

## Inspect the data

```bash
meta-screening excel-preview --input benchmark/nemotron/validation_clean.parquet
```

Open the generated `validation_clean_excel_preview.csv` to see review
questions, candidate sections, and citation labels.

## Screen two candidates

For this example, start Ollama with `llama3:8b` and set up its matching
tokenizer. [Screening setup](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#rehearse-on-validation).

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

Use `methods` or `full_text` as the candidate text column to try another view.

## Build a small dataset

Set up NCBI access, the PubMed Central Open Access lookup, and Ollama with
`qwen2.5:14b`. [Build setup](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#build-a-small-dataset).

```bash
meta-screening build --config bundled:smoke \
  --output-dir runs/smoke-001 --num-per-topic 25
```

## License

The code is available under [AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).
Released articles retain their documented CC BY or CC0 terms.
[Dataset attribution and citation](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset#licensing-and-citation).
