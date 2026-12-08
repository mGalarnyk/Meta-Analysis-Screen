# Prepare a Hugging Face release

The Nemotron and Qwen builds produce separate screening cohorts. Give each
arm its own configuration and Parquet paths. Compare input sections on
identical held-out rows within each cohort and report each arm separately.

## Curate the completed run

With the package installed, run:

```bash
meta-screening curate-release \
  --run runs/paired-001 \
  --output-dir runs/paired-001-public
```

Use a fresh output directory. The command uses the completed paired run, frozen
source and parser receipts, and the cached Llama 3 tokenizer. It does section
recovery and renders supported formulas as text. It reconciles labels against
saved PubMed links and identifiable references in the target JATS bibliography.
It excludes unavailable bibliographies, contradictory labels, retracted
publications, and documented scope errors. It also checks source date bounds,
article-specific license declarations, and PMID, PMCID, and DOI separation
across splits and between both arms' holdouts and training data. A review
must retain both labels, and every split must cover every configured topic.

The curation report records the rules, input fingerprints and removed pair
identities. Keep it and the source run in your reproducibility archive.
`configs/release_exclusions.json` records source-reviewed exclusions. Use
`--adjudications` to point to an adjudication file for another release.
Use `--section-cleaned` to reuse the checksum-matched outputs of
`meta-screening clean-sections`.

`meta-screening curate-release` also accepts a standalone build created
with `meta-screening generate`. It applies the checks within that cohort
and writes its curated splits and manifests directly to the output directory.

## Verify and upload

Use the [dataset card](HUB_CARD.md) as `README.md` at the root of the
[dataset repository](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset).
For a card-only update, change the `README.md` entry in the
root `SHA256SUMS` and upload both files in the same commit. Keep the
checksums for the cohort files and the Open Access lookup.

```bash
release=runs/paired-001-public
for arm in nemotron qwen; do
  (cd "$release/$arm" && sha256sum -c SHA256SUMS) || break
done
```

Upload each bundle to its matching `nemotron/` or `qwen/` directory. Set the
root dataset card's `configs` to point each named train, validation, and test
split to the corresponding `*_clean.parquet` file in that directory. Keep the
generated cohort README, attribution, license terms, manifest, and checksums
with the split files. Verify the pinned revision using the
[bundle download instructions](DATASET.md#download-the-complete-bundle).

Individual articles retain their license terms, including any notices about
third-party material. See [PMC Open Access terms](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/)
and [Creative Commons attribution guidance](https://creativecommons.org/licenses/by/4.0/deed.en).

Use the emitted counts and hashes when reporting results. The cohort requires
complete sections and verifiable evidence, so the released papers represent
a subset of the original searches. Citation labels support ranking and have
residual uncertainty from references without usable identifiers or titles.
Automated source checks and targeted exclusions do not estimate expert
agreement, and small topic groups limit subgroup conclusions. A new live
retrieval or model run can produce different results. See the
[inference guide](INFERENCE.md) for a validation rehearsal.
