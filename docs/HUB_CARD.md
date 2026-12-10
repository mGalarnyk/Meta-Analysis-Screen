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

The Meta-Analysis Screening Dataset contains **2,900 review–paper pairs**
across preventive cardiology, cardio-oncology, and pharmacology. Each row
includes a review question, a candidate paper from PubMed Central (PMC) Open
Access, and a label recording whether the candidate matched a reference in
the review. The paper is available as structured sections and as full text,
so you can compare screening inputs on the same pairs.

The Nemotron and Qwen cohorts were built independently with different
models for generating review questions and search concepts. Their sets of
reviews and candidate papers differ.

[Browse Nemotron](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/nemotron/validation) ·
[Browse Qwen](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/qwen/validation) ·
[PyPI package](https://pypi.org/project/meta-analysis-screen/) ·
[Source code](https://github.com/mGalarnyk/Meta-Analysis-Screen)

## Quickstart

With Python 3.10 or later, install the package from PyPI and download the
122-pair Nemotron validation split at a pinned Hub revision.

```bash
python -m pip install meta-analysis-screen
meta-screening download --cohort nemotron --local-dir benchmark \
  --revision fa6d97477b610248d94664c923c7348e8a88b7ed
```

The validation file is saved to `benchmark/nemotron/validation_clean.parquet`.
Add `--all-splits` for train, validation, and test. Use `--cohort qwen` and
the revision you want to evaluate to download the Qwen files. The
`download_report.json` records the resolved commit and SHA-256 for each
file. Downloads run without a Hugging Face account or model server.

[Inspect the downloaded rows](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#download-and-inspect-a-cohort) or
[screen two candidates](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md#rehearse-on-validation).

## Cohorts and splits

| Configuration | Split | Pairs | Target reviews | Unique candidate PMIDs | Uncited (0) | Cited (1) |
|---|---|---:|---:|---:|---:|---:|
| [`nemotron`](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/nemotron) | Train | 485 | 61 | 424 | 222 | 263 |
| `nemotron` | Validation | 122 | 16 | 122 | 86 | 36 |
| `nemotron` | Test | 106 | 14 | 105 | 63 | 43 |
| `nemotron` | **Total** | **713** | **91** | **651** | **371** | **342** |
| [`qwen`](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/viewer/qwen) | Train | 1,591 | 142 | 1,416 | 1,140 | 451 |
| `qwen` | Validation | 313 | 33 | 305 | 219 | 94 |
| `qwen` | Test | 283 | 31 | 278 | 178 | 105 |
| `qwen` | **Total** | **2,187** | **206** | **1,999** | **1,537** | **650** |

Use `nemotron` for the primary benchmark and `qwen` for the generation-model
ablation. The cohorts share 29 target review PMIDs, 179 candidate PMIDs, and
151 review–paper pairs. Deduplicating across cohorts gives 268 target reviews
and 2,471 candidate papers by PMID. Within each cohort, document identities stay in a
single split, and every target review has both labels. Both cohorts' held-out
documents are separate from all training documents. Compare text inputs on
the same pairs within a cohort. Find per-topic counts and file hashes in the
[Nemotron manifest](nemotron/release_manifest.json) and the
[Qwen manifest](qwen/release_manifest.json).

## Fields and labels

`label` is a string. `"1"` marks a candidate PMID listed in the target
review's saved PubMed reference links. `"0"` marks a topically related,
temporally eligible candidate with no match in those links or in the
identifiable references from the review's PMC bibliography. Use citation
labels to assess candidate prioritization. Human reviewers determine study
eligibility.

| Fields | Contents |
|---|---|
| `target_meta_pmid`, `target_meta_title`, `target_meta_pub_date`, `topic_id`, `research_question` | Target review and screening context |
| `title`, `abstract`, `introduction`, `methods`, `results`, `discussion`, `conclusion`, `other` | Candidate title and extracted sections |
| `title_abstract`, `discussion_conclusion`, `full_text` | Combined inputs, including full text in source order |
| `pmid`, `pmcid`, `doi`, `pub_date`, `pub_date_precision` | Candidate identifiers and publication date metadata |

The Parquet files contain 74 nullable string columns. Cast counts and flags
as needed, even when the viewer displays a count as a date. The date fields
use `YYYY-MM-DD` strings. Candidate dates
recorded at month or year precision use the first day of that period. Read
`pub_date_precision` alongside `pub_date`. The target date records the
earliest plausible publication date.

Every row has text for the title, abstract, introduction, methods, results,
discussion, conclusion, and full paper. The median lengths of
`title_abstract` and `full_text` are 504 and 9,279 Llama 3 tokens in
Nemotron, and 499 and 9,092 in Qwen. The screening client supplies the
review title, question, and selected candidate text. Use `target_meta_pmid`
to group rows for ranking.

## Construction and limitations

The `meta-analysis-screen` toolkit retrieves target reviews published on or
after January 1, 2024, and candidate metadata from PubMed. It extracts
sections from PMC JATS XML.
Nemotron 3 Nano 30B and Qwen 2.5 14B generated the review questions and search
profiles for their respective cohorts.
Curation checks citation matches, document overlap across splits, section
completeness, and license terms. For both labels, the candidate's latest
plausible publication date must fall on or before the review's earliest
plausible publication date. This approximates availability by publication.
The review's search end date can be earlier. The
[construction methodology](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/METHODOLOGY.md)
describes the workflow and the role of the [Open Access lookup](oa/README.md).

PMC coverage, section availability, and article licenses affect which papers
appear in the release. References without usable identifiers or titles can
escape matching. Some reviews or candidates may have appeared in the training
data of the generation or screening models.

To build a dataset on another biomedical topic, see the
[custom-topic guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/GENERATION_ABLATION.md#configure-a-new-topic).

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
