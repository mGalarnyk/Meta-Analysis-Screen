# meta-analysis-screen

**Full-text, section-aware literature screening for systematic reviews and meta-analyses.**

Compare how well language models prioritize papers using titles and abstracts,
individual sections, or full text. Build new screening datasets from PubMed
and PubMed Central (PMC) Open Access with the same toolkit.

[Reviewer quickstart](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/DEMO.md) ·
[Usage](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Source](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Quickstart

Use Python 3.10 or later. The package installs the `meta-screening` command.

```bash
python -m pip install meta-analysis-screen
meta-screening download --cohort nemotron
```

This saves the validation Parquet file to
`data/hf/roymgabriel/meta-analysis-screen-dataset/nemotron/`. Each row includes
a review question, candidate sections, and a citation label. Use
`--all-splits` for all 713 Nemotron pairs or `--cohort qwen` for the
second cohort. Browsing and exporting downloaded rows uses the base
package and works offline.

## Screen papers or build a dataset

Install the tokenizer extra for screening or a build that records token counts.

```bash
python -m pip install "meta-analysis-screen[tokenizer]"
```

- **Screen a cohort.** Use `meta-screening screen` with an OpenAI-compatible
  model server to score candidate papers for human review.
  [Try two validation pairs](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#rehearse-on-validation).
- **Build a dataset.** Use `meta-screening generate` with an Ollama model tag
  to create review questions, retrieve papers, and export sectioned Parquet
  splits with audit reports.
  [Build with a model of your choice](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#generate-with-another-ollama-model).

## License

The code is available under [AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).
Released articles retain their documented CC BY or CC0 terms.
[Dataset attribution and citation](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset#licensing-and-citation).
