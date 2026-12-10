# Reproduce the paper's results

From the repository root, run the following command with Python 3.10 or later.
It uses only the standard library and the saved predictions.

```bash
python3 reproducibility/paper/reproduce.py
```

This prints Tables 3, 4, and 6, the WSS@95% values derived from Table 6, and
the paired bootstrap summaries from Sections 4.3 and 4.4. All displayed cells
in the three tables and both reported intervals match the submitted PDF at
its printed precision. Use `--split validation` to inspect the validation runs.

## Predictions

[Nemotron](predictions/nemotron/) and [Qwen](predictions/qwen/) each have one
CSV per split. Filter by `model_name` and `prompt_condition` to select a run.
The original scores, label log probabilities, row indices, and token counts
are preserved. Candidate IDs, review IDs, labels, and row indices match the
[pinned benchmark revision](https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset/tree/fa6d97477b610248d94664c923c7348e8a88b7ed).
Every run has complete scores and records zero candidate truncations.

The saved hash `5b651809d0b47619` matches the paper's
[screening prompt with justifications](../../src/meta_screening/prompts/screening_justification.txt).
The CSVs omit free-text responses and justifications, which can quote articles,
as well as timing and error fields. Full inference launch settings and model
and tokenizer revisions are unavailable in the supplied archive.

## Evaluation

Following the authors' evaluation script, PR-AUC is average precision from
the ranked candidates in each review. The script averages reviews equally.
If a score is missing, the script derives it from both label log
probabilities when available and otherwise skips that row.
Tied scores use the saved `row_index`. The released split orders cited
candidates before uncited candidates within each review, so ties can favor
cited candidates. S@95% is the fraction screened to reach 95% citation
recall within a review, averaged across reviews. WSS@95% is `0.95 - S@95%`.

The paired bootstrap resamples model–cohort–review differences 10,000 times.
The best selective input is chosen by mean PR-AUC for each model and cohort,
then compared with title and abstract within each review. For counts of
improvements in the text, compare table values at their displayed precision.
For example, adding one section reduces S@95% in 12 of 22 rows at two decimal
places and 15 of 22 using unrounded values.
