---
pretty_name: Meta-Analysis Screening Dataset
language:
  - en
license: other
license_name: article-level-licenses
task_categories:
  - text-classification
  - text-retrieval
size_categories:
  - 1K<n<10K
tags:
  - systematic-review
  - meta-analysis
  - literature-screening
  - biomedical
  - full-text
  - pubmed
  - pmc
  - cardiology
  - pharmacovigilance
configs:
  - config_name: nemotron
    default: true
    data_files:
      - split: train
        path: nemotron/train_clean.parquet
      - split: validation
        path: nemotron/validation_clean.parquet
      - split: test
        path: nemotron/test_clean.parquet
  - config_name: qwen
    data_files:
      - split: train
        path: qwen/train_clean.parquet
      - split: validation
        path: qwen/validation_clean.parquet
      - split: test
        path: qwen/test_clean.parquet
---

# Meta-Analysis Screening Dataset

**2,900 candidate–review pairs** for evaluating literature screening with
titles and abstracts, individual sections, or full papers. The dataset covers
preventive cardiology, cardio-oncology, and pharmacology. Each row pairs a
review-specific research question with a candidate paper from PubMed Central
(PMC) Open Access and a citation label.

[Python package](https://pypi.org/project/meta-analysis-screen/) ·
[Source code](https://github.com/mGalarnyk/Meta-Analysis-Screen) ·
[Screening guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md) ·
[Citation](#licensing-and-citation)

## Choose a cohort

| Configuration | Train | Validation | Test | Total pairs | Target reviews |
|---|---:|---:|---:|---:|---:|
| [`nemotron`](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/nemotron) | 485 | 122 | 106 | 713 | 91 |
| [`qwen`](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/qwen) | 1,591 | 313 | 283 | 2,187 | 206 |

Use `nemotron` for the primary benchmark and `qwen` for the generation-model
ablation. Each has its own review and candidate pool. Compare text inputs on
the same pairs within a cohort. Counts by label and file checksums are in the
[Nemotron manifest](nemotron/release_manifest.json) and
[Qwen manifest](qwen/release_manifest.json).

## Load the data

```bash
python -m pip install meta-analysis-screen
meta-screening download --cohort nemotron
```

The command downloads the validation split and records its revision and file
hash. Add `--all-splits` for the full cohort or change `nemotron` to `qwen`.
The same Parquet files can also be loaded with Hugging Face Datasets.

```bash
python -m pip install datasets
```

```python
from datasets import load_dataset

validation = load_dataset(
    "roymgabriel/meta-analysis-screen-dataset",
    "nemotron",
    split="validation",
    revision="aa9a4e1d727201a60325986ae75c1f0dbe03186f",
)
sample = validation.select_columns(["research_question", "title", "label"])[0]
print(sample["research_question"])
print(sample["title"])
print(sample["label"])
```

The example pins the initial data revision. Use `qwen` for the second cohort.
For local Parquet files and their checksums, see the
[download instructions](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/DATASET.md#download-the-complete-bundle).

## Fields and labels

`label` is a string. `"1"` indicates a match in the target review's checked
references. `"0"` indicates a topically related, temporally eligible candidate
without such a match. Use citation labels to assess how well a model
prioritizes candidates. Human reviewers determine study eligibility.

| Fields | Contents |
|---|---|
| `target_meta_pmid`, `target_meta_title`, `topic_id`, `research_question` | Target review and screening context |
| `title`, `abstract`, `introduction`, `methods`, `results`, `discussion`, `conclusion`, `other` | Candidate title and extracted sections |
| `title_abstract`, `discussion_conclusion`, `full_text` | Combined inputs, including full text in source order |
| `pmid`, `pmcid`, `doi`, `pub_date` | Candidate identifiers and publication date |

The Parquet files contain 74 nullable string columns. Cast counts and flags
as needed. The package's screening client supplies the review title, question,
and selected text field. For example, `methods` supplies the stored methods
text, while `title_abstract` supplies the combined title and abstract.
Use `target_meta_pmid` to group rows for ranking.

## Construction and limitations

The builder retrieves target reviews published on or after January 1, 2024,
and candidate metadata from PubMed. It extracts sections from PMC JATS XML.
Nemotron 3 Nano 30B and Qwen 2.5 14B generated the review questions and search
profiles for their respective cohorts.
Curation checks publication dates, citation matches, document overlap across
splits, section completeness, and license terms. The [construction methodology](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/METHODOLOGY.md)
describes the workflow and the role of the [Open Access lookup](oa/README.md).

PMC coverage, section availability, and article licenses affect which papers
appear in the release. References without usable identifiers or titles can
escape matching. Some reviews or candidates may have appeared in the training
data of the generation or screening models.

## Licensing and citation

Each article retains its documented CC BY or CC0 terms and any separately
credited third-party terms. See the [license](LICENSE) and the article
attribution tables for [Nemotron](nemotron/article_attribution.csv) and
[Qwen](qwen/article_attribution.csv). The Python package is available under
[AGPL-3.0](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/LICENSE).

Cite the dataset and record the revision used.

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
