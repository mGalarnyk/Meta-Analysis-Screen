# Dataset

Each row pairs a candidate paper with a systematic review or meta-analysis.
Label 1 identifies a match in the target review's checked references.
Label 0 identifies a retrieved candidate with no match in the checked reference
sources. These labels measure citation prioritization. Scientific inclusion
requires human judgment.

## Files and schema

The ordered Parquet schema has 74 nullable-string fields. Each published
cohort includes the files below. Use the dataset revision and file hashes to
identify the cohort you evaluate.

The Hub viewer may display date-like strings in fields such as `abstract_chars`
or `title_abstract_chars`. These fields store character counts. Cast count and
token fields to integers in your analysis and keep PMIDs as strings.

| File | Purpose |
|---|---|
| `{train,validation,test}_clean.parquet` | Canonical text and metadata |
| `README.md` | Cohort summary and schema |
| `article_attribution.csv` and `LICENSE` | Article credits, license URLs, and notices |
| `release_manifest.json` and `SHA256SUMS` | Release counts and verification hashes |

Source XML and audit receipts are saved in the build workspace. Spreadsheet
previews, section-cleaning reports, and prepared inference cohorts are also
workspace outputs. For the separate PMID-to-PMCID lookup archive, see
[Choose an OA index](INFERENCE.md#choose-an-oa-index).

`full_text` follows source reading order. The parser also extracts title,
abstract, Introduction, Methods, Results, Discussion, Conclusion, and other
body sections. Derived text includes `title_abstract` and `discussion_conclusion`.
The source-backed resolver maps recognized headings such as **Data extraction
and synthesis** to Methods. It can extract a standalone terminal sentence
block beginning **In conclusion,** from Discussion. Ambiguous or fused prose,
narrative reviews, and image-only source material can leave section fields empty.
The resolver preserves the original source blocks and full-text order.

## Download a cohort

The [usage guide](INFERENCE.md#download-and-inspect-a-cohort) shows how to
download and inspect the three Parquet files for Nemotron or Qwen.

### Download the complete bundle

Use these commands to include article attribution, license files, and the
release manifest. They check the published `SHA256SUMS`.

**Linux or macOS**

```bash
(
  set -e
  HF_DATASET_ID=roymgabriel/meta-analysis-screen-dataset
  HF_DATASET_REVISION=$(python -c 'from huggingface_hub import HfApi; import sys; print(HfApi().dataset_info(sys.argv[1], revision="main").sha)' "$HF_DATASET_ID")
  printf 'Dataset revision: %s\n' "$HF_DATASET_REVISION"
  COHORT=nemotron
  DEST=data/hf/roymgabriel/meta-analysis-screen-dataset
  hf download "$HF_DATASET_ID" \
    "$COHORT"/{train_clean.parquet,validation_clean.parquet,test_clean.parquet} \
    "$COHORT"/{README.md,LICENSE,article_attribution.csv,release_manifest.json,SHA256SUMS} \
    --repo-type dataset --revision "$HF_DATASET_REVISION" --local-dir "$DEST"
  cd "$DEST/$COHORT"
  if command -v sha256sum >/dev/null; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
)
```

**Windows PowerShell**

```powershell
$Dataset = "roymgabriel/meta-analysis-screen-dataset"
$Revision = python -c 'from huggingface_hub import HfApi; import sys; print(HfApi().dataset_info(sys.argv[1], revision=sys.argv[2]).sha)' $Dataset main
if ($LASTEXITCODE -ne 0 -or -not $Revision) { throw "Could not resolve the dataset revision" }
Write-Output "Dataset revision: $Revision"
$Cohort = "nemotron"
$Dest = "data/hf/roymgabriel/meta-analysis-screen-dataset"
$Files = @("train_clean.parquet", "validation_clean.parquet", "test_clean.parquet",
           "README.md", "LICENSE", "article_attribution.csv", "release_manifest.json",
           "SHA256SUMS") | ForEach-Object { "$Cohort/$_" }
hf download $Dataset @Files --repo-type dataset --revision $Revision --local-dir $Dest
if ($LASTEXITCODE -ne 0) { throw "Dataset download failed" }
$Bundle = Join-Path $Dest $Cohort
Get-Content -LiteralPath (Join-Path $Bundle "SHA256SUMS") | ForEach-Object {
    $Expected, $File = $_ -split '  ', 2
    $Actual = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Bundle $File)
    if ($Actual.Hash -ne $Expected) { throw "Checksum mismatch: $File" }
    Write-Output "$File verified"
}
```

Use the three Parquet files in the downloaded cohort directory as inputs to
the [inference guide](INFERENCE.md).

## Splits and integrity

The same source, scope, citation exclusion, human-population, and date rules
apply to both generation arms. Target reviews stay grouped with a 70/15/15 split
and seed 42. Candidate PMID overlap is pruned across splits. Retained ranking
groups contain both labels.

Article-level rights remain in companion metadata. The strict release policy
requires explicit applicable license evidence. Demo-integrity approval does
not confer redistribution permission. Source fidelity checks and automated
section reassignment do not establish a human section-classification accuracy
rate.

## Release cohorts

The [release workflow](HF_DATASET_CARD.md) curates the two arms from the saved
sources. It retains complete section evidence, supported citation identities,
and explicit redistribution terms. All ten inference conditions use the same
rows within each arm.

| Cohort | Pairs | Reviews | Uncited (0) | Cited (1) | Train / validation / test |
|---|---:|---:|---:|---:|---:|
| Nemotron curated release | 713 | 91 | 371 (52.0%) | 342 (48.0%) | 485 / 122 / 106 |
| Qwen curated release | 2,187 | 206 | 1,537 (70.3%) | 650 (29.7%) | 1,591 / 313 / 283 |

The section screen retained 1,880 of 2,831 Nemotron pairs and 6,697 of 9,449
Qwen pairs before the remaining release checks. Test sets include two
cardio-oncology reviews for Nemotron and three for Qwen. Report each arm's
metrics on its own denominator and interpret topic estimates with its review
counts in view. The two live generation runs can differ in selected articles.
The saved sources and filtering rules reproducibly produce the curated splits.

Optional metadata retains source missingness. Every released row has journal
and author metadata and the required text fields. See each bundle's manifest
for per-split topic counts, missing fields, and exclusions.
