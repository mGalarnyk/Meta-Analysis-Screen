# meta-analysis-screen

**Build full-text literature-screening datasets for user-defined biomedical topics.**

[Build a dataset](docs/GENERATION_ABLATION.md#configure-a-new-topic) · [Install](#set-up-your-environment) ·
[Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset) ·
[Cite](#citation)

<a name="overview"></a>

`meta-analysis-screen` is a configurable Python toolkit for systematic reviews
and meta-analyses. Define a topic's PubMed query, retrieval limits, and scope
rules in YAML. [Choose a compatible Ollama model](docs/GENERATION_ABLATION.md#choose-a-generation-model)
to generate review questions and search concepts. The builder retrieves
PubMed records and PubMed Central (PMC) Open Access full text, extracts
sections, and creates citation-labeled candidate
pools with publication-date and split checks. Release curation also checks
identifiable references, section completeness, and article-level rights.

Choose the screening model independently. Compare titles and abstracts,
individual or combined sections, and full papers on the same candidates.

<a name="build-clean-and-reproduce"></a>

## Usage

| I want to… | Start here | What you need |
|---|---|---|
| Download and inspect the benchmark | [CPU-only quickstart](docs/INFERENCE.md#download-and-inspect-a-cohort) | Python and internet access |
| Screen papers | [Try screening two papers](docs/INFERENCE.md#rehearse-on-validation) | Matching tokenizer and OpenAI-compatible model endpoint |
| Evaluate screening predictions | [Compute metrics from saved predictions](docs/INFERENCE.md#reproduction) | Prediction CSVs, including examples you can use on CPU |
| Build your own dataset | [Configure a new topic](docs/GENERATION_ABLATION.md#configure-a-new-topic) | Compatible Ollama model, NCBI contact email, PMC lookup, and tokenizer |

The benchmark uses citation matches as relevance labels. Reviewers determine
which studies meet their eligibility criteria.

## Reproduce the paper's results

Use the [saved predictions and CPU evaluation script](reproducibility/paper/README.md)
to regenerate Tables 3, 4, and 6 and the reported bootstrap intervals.

<a name="dataset-link"></a>

## Benchmark

The [Meta-Analysis Screening Dataset](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset)
contains 2,900 candidate–review pairs across preventive cardiology,
cardio-oncology, and pharmacology. The primary Nemotron cohort has 713 pairs,
and the Qwen cohort has 2,187 pairs. These separately constructed cohorts
illustrate the toolkit on three topics. Their review and candidate pools differ.

<a name="quickstart"></a>

## Set up your environment

Use Python 3.10 or later. Python 3.12 is recommended. Open a terminal in the
directory where you want to keep downloads and run outputs.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` for
`python`, `.\.venv\Scripts\meta-screening.exe` for `meta-screening`, and
`.\.venv\Scripts\hf.exe` for `hf`.

**Install from [PyPI](https://pypi.org/project/meta-analysis-screen/)**

```bash
python -m pip install meta-analysis-screen
meta-screening --version
meta-screening download --cohort nemotron
```

The download command saves the 122-row Nemotron validation split.
See [how to inspect the downloaded rows](docs/INFERENCE.md#download-and-inspect-a-cohort).
For screening or dataset builds with token counts, install the tokenizer extra.

```bash
python -m pip install "meta-analysis-screen[tokenizer]"
```

### Model and data access

The public benchmark can be downloaded without signing in. Follow the setup
below for screening or building a dataset.

<details>
<summary>Set up a model and tokenizer</summary>

[Install and start Ollama](https://ollama.com/download) for the local examples.
Screening also works with an OpenAI-compatible model server. The screening
example and token counts for dataset builds use the
[Llama 3 tokenizer](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct).
If the tokenizer is missing from your cache, request access from Meta, create
a [Hugging Face read token](https://huggingface.co/settings/tokens), and run
`hf auth login`.

</details>

<details>
<summary>Set up NCBI access for dataset builds</summary>

Use an email address where NCBI can reach you. To create an optional API key,
[sign up for My NCBI](https://account.ncbi.nlm.nih.gov/signup/). We recommend
using ORCID if you have an ORCID iD. In
[Account Settings](https://account.ncbi.nlm.nih.gov/settings/), scroll to
**API Key Management** and choose **Create API Key**. Run `meta-screening init`
in your build directory to save the email and any credentials in a local
`.env` file. Keep that file private.

</details>

<details>
<summary>Install from source for development or paired builds</summary>

Clone the repository and create and activate the virtual environment from
the checkout directory using the commands above.

```bash
git clone https://github.com/mGalarnyk/Meta-Analysis-Screen.git
cd Meta-Analysis-Screen
```

```text
python -m pip install -e ".[tokenizer,dev]"
python -m pip check
meta-screening --version
```

</details>

## Queries and prompts

[PubMed topic queries](src/meta_screening/queries/) · [Prompt reference](docs/PROMPTS.md)

The [three-topic configuration](configs/cardiology_three_topic.yaml) defines
the PubMed searches and scope rules for preventive cardiology,
cardio-oncology, and pharmacology. The builder adds the configured
publication-date cutoff to each target-review query. For each retained
target, the generation model uses the title and abstract to propose a
review question and search concepts for finding uncited candidates.

The prompt reference links to the templates for generation, source verification,
and screening. The package scorer supplies the review question, review title,
and selected candidate text, such as the abstract, an individual section, or
the full paper.

## License

The code is available under the [GNU Affero General Public License v3.0](LICENSE).
Article text retains the terms listed in the benchmark's attribution files.

## Citation

Cite the software via [CITATION.cff](CITATION.cff). If you use the dataset,
cite it below and record the exact dataset revision used.

```bibtex
@dataset{meta_screening_benchmark,
  title  = {{meta-analysis-screen}: A Full-Text, Section-Aware Toolkit and Dataset for Medical Literature Screening},
  author = {Gabriel, Roy M. and Galarnyk, Michael and Sathish Kumar, Pranesh and
            Kittisut, Nattakorn and Abdelmalak, Abanoub E. and van Assen, Marly and
            De Cecco, Carlo N. and Chava, Sudheer and Adibi, Ali},
  year   = {2026},
  url    = {https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset}
}
```
