# meta-analysis-screen

**Build full-text literature-screening datasets for user-defined biomedical topics.**

`meta-analysis-screen` helps researchers build datasets for testing how
language models prioritize papers for systematic reviews and meta-analyses.
Start with a biomedical topic and a PubMed search. The toolkit generates
review questions, finds cited and related papers, and extracts sections from
available PubMed Central Open Access articles. You can then compare how a
screening model ranks the same papers using titles and abstracts, individual
sections, or full text.

We used the toolkit to build a benchmark covering preventive cardiology,
cardio-oncology, and pharmacology. Download it to explore the data, screen
its papers with a model of your choice, or use the same workflow to build a
dataset for a different topic.

[Build guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/GENERATION_ABLATION.md#configure-a-new-topic) ·
[Reviewer quickstart](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#download-and-inspect-a-cohort) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Source](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Quickstart

### Install

Use Python 3.10 or later. The package installs the `meta-screening` command.

```bash
python -m pip install meta-analysis-screen
```

### Download and inspect the published data

To see what a screening dataset looks like, download a small split from the
Nemotron cohort. Each row pairs a review question with a candidate paper and
records whether the paper matched a citation in that review. You only need
Python and internet access.

```bash
meta-screening download --cohort nemotron --local-dir benchmark
```

Export a CSV to browse the questions, titles, section excerpts, and citation
labels in a spreadsheet. The Parquet file contains the complete text.

```bash
meta-screening excel-preview --input benchmark/nemotron/validation_clean.parquet
```

Open `validation_clean_excel_preview.csv` next to the Parquet file. Add
`--all-splits` to the download command for train, validation, and test, or use
`--cohort qwen` to download the separately built Qwen cohort.

### Screen papers from the download

Try screening two papers using their titles and abstracts. This step needs
a model endpoint and a matching tokenizer. For the example below, serve
`llama3:8b` with Ollama and set up access to its tokenizer. [Screening setup](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#rehearse-on-validation).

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

Open `predictions.csv` to see the binary predictions. Ranking scores are
available when the endpoint returns probabilities for both labels. To screen
the same two papers using their Methods sections, rerun with
`--candidate-text-col methods` and `--out predictions-methods.csv`.

### Build a dataset for your own topic

Reuse the [benchmark's topic settings](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/configs/cardiology_three_topic.yaml)
for a fresh build, or define a different biomedical topic by setting a PubMed
query, scope rules, and retrieval limits in YAML. The topic needs enough
eligible reviews and candidate papers with usable PMC Open Access full text.

The [custom-topic guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/GENERATION_ABLATION.md#configure-a-new-topic)
uses sleep apnea to illustrate a new topic outside the benchmark. Install
the tokenizer extra above, set your NCBI contact email, and prepare the PMC
Open Access lookup. Then save the guide's example as `topic.yaml` and load
the example generation model in Ollama.

```bash
ollama pull qwen2.5:14b
```

Run the builder with your topic file and an output directory for the Parquet
splits and audit reports.

```bash
meta-screening generate qwen2.5:14b --config topic.yaml \
  --output-dir runs/sleep-apnea
```

### Choose a generation model

Pass the tag of a compatible Ollama model to `meta-screening generate`.
The model must return structured JSON for generating review questions and
checking candidates. For example, reuse `topic.yaml` with Nemotron 3 Nano
and save the new build to a separate directory.

```bash
meta-screening generate nemotron-3-nano:30b --pull --think off \
  --config topic.yaml --output-dir runs/sleep-apnea-nemotron
```

`--pull` downloads the model through Ollama. Set the screening model
separately through an OpenAI-compatible endpoint.
[Model selection guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/GENERATION_ABLATION.md#choose-a-generation-model).

## License

The code is available under [AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).
The released articles are available under their own CC BY or CC0 terms.
[Dataset attribution and citation](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset#licensing-and-citation).
[Cite the software](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/CITATION.cff).
