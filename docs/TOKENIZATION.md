# Token counts and context limits

The dataset records Llama 3 token counts for each text field. Those counts
describe the dataset. Screening uses the served model's own tokenizer and
[context limit](INFERENCE.md#score-the-held-out-split). Install the
`tokenizer` extra as shown in [setup](../README.md#set-up-your-environment). Tokenization needs
tokenizer files and runs on CPU.

## Access the tokenizer

Request access to [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct),
accept the terms, and create a [Hugging Face read token](https://huggingface.co/settings/tokens)
for the approved account. Dataset access and tokenizer access are separate.

```bash
hf auth login
hf auth whoami
python - <<'PY'
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct",
    use_fast=True,
    trust_remote_code=False,
)
print(tokenizer.name_or_path)
print(len(tokenizer.encode("hello world", add_special_tokens=False)))
PY
```

If access fails, check approval, the token's read permissions, and the
`HF_TOKEN` setting in the shell and working-directory `.env`. An explicit
token overrides the saved login. [Credential setup](../README.md#model-and-data-access).

## Add counts to a build

`meta-screening build --add-token-counts` checks access before retrieval.
The completed build has `*_llama3_tokens` columns for title, abstract,
Introduction, Methods, Results, Discussion, Conclusion, other, combined
Discussion and Conclusion, title + abstract, and source-ordered full text.
Counts skip special tokens and do not truncate the text.

To add counts to existing split CSV files, write new files alongside them.

```bash
meta-screening finalize-existing --split-dir runs/qwen-001/splits \
  --tokenizer meta-llama/Meta-Llama-3-8B-Instruct --include-clean
```

The command writes `*_finalized.csv` and `finalize_dataset_report.json`.
It requires the source-ordered `full_text` already in the input. Pass
`--tokenizer /path/to/local/tokenizer` to use saved tokenizer files. Keep
that snapshot and the Python environment with the run to reproduce counts.

## Reuse counts for screening

Use canonical Parquet files for [cohort preparation and inference](INFERENCE.md).
The release includes token counts, so downloading and filtering the Parquet
does not require downloading the Llama 3 tokenizer. A screening model and its
matching tokenizer are needed for the inference rehearsal.
