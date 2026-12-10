# meta-analysis-screen

**Full-text, section-aware literature screening for systematic reviews and meta-analyses.**

Compare how well language models prioritize papers using titles and abstracts,
individual sections, or full text. Build new screening datasets from PubMed
and PubMed Central (PMC) Open Access with the same toolkit.

[Usage](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Source](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Quickstart

Use Python 3.10 or later. The package installs the `meta-screening` command.

```bash
python -m pip install meta-analysis-screen
meta-screening download --cohort nemotron --local-dir benchmark
```

The 122 validation pairs are saved to `benchmark/nemotron/validation_clean.parquet`.
Add `--all-splits` for the full cohort or use `--cohort qwen` for the second
cohort. Follow the [reviewer quickstart](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/DEMO.md#inspect-and-export-two-candidates)
to inspect document sections and export two candidate rows.

## Screen papers or build a dataset

Install the tokenizer extra for screening or a build that records token counts.

```bash
python -m pip install "meta-analysis-screen[tokenizer]"
```

- **Screen papers.** Use `meta-screening screen` with an OpenAI-compatible
  model server. Choose `title_abstract`, `methods`, or `full_text` with
  `--candidate-text-col`. [Screen two candidates](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/DEMO.md#run-two-live-predictions).
- **Build a dataset.** Use `meta-screening generate` with an Ollama model tag
  to create review questions, retrieve papers, and export sectioned Parquet
  splits with audit reports.
  [Build a dataset for a new topic](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#configure-a-new-topic).

## License

The code is available under [AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).
Released articles retain their documented CC BY or CC0 terms.
[Dataset attribution and citation](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset#licensing-and-citation).
