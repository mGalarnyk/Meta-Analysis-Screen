# Flyte 2 screening

The optional workflows run the same screening prompt and context preparation
as the [local inference CLI](INFERENCE.md). Prepare one common validation
cohort before starting. For the local example below, the cohort is at
`runs/naacl-demo/paired-001-inference-nemotron`.

## Flyte-managed vLLM service

Use a Flyte 2 or Union backend that can schedule H100 GPU apps. From a checkout
with Python 3.12, install the repository's Flyte extra and configure the CLI
for your project and domain. For gated model weights, create a secret named
`hf-token` and enter a Hugging Face read token from an approved account when
prompted. See [Flyte CLI setup and commands](https://www.union.ai/docs/v2/flyte/api-reference/flyte-cli/).

```bash
python -m pip install -e '.[flyte]'
flyte --version
flyte create secret hf-token
```

Run one profile against the prepared validation cohort:

```bash
cohort=runs/naacl-demo/paired-001-inference-nemotron
flyte run workflows/screening_flyte2_native.py screen_llama31_8b \
  --dataset "$cohort/validation.parquet" --split_name validation \
  --candidate_text_cols title_abstract,methods
```

The backend uploads the local Parquet input. A GPU `VLLMAppEnvironment` serves
the model. The dependent CPU task batches prompts by estimated token count,
then writes a prediction CSV and a metrics JSON as Flyte artifacts.
The configured vLLM apps use the plugin's default images and are intended
for a private app network.
See [Flyte vLLM apps](https://www.union.ai/docs/v2/flyte/user-guide/apps/native-app-integrations/vllm-app/)
and [run command options](https://www.union.ai/docs/v2/flyte/user-guide/tasks/task-deployment/run-command-options/).

Use task `screen_llama31_70b` for the 70B profile or `screen_all_models`
for seven profiles in sequence. The profiles request one H100 for Llama 3.1
8B, Mistral 7B, BioMistral 7B, and Meditron3 8B. They request two for Llama
3.1 70B, Mixtral 8x7B, and Meditron3 70B. Each app can scale from zero
to one replica and is configured to scale down after 600 idle seconds.

Native prediction artifacts contain binary labels, parsing status, and
context-truncation metadata. The native request omits continuous label
scores. Use the local OpenAI-compatible client for experiments that
require label log-probabilities and check returned score coverage.

## Local Flyte inside a PACE allocation

Use a Slurm GPU allocation and a Python environment that can serve the selected
vLLM models. Install the repository's Flyte dependencies in that environment.
Set the `HF_TOKEN` environment variable to an authorized read token. Slurm
owns the GPU allocation, and the local Flyte task starts vLLM through the
checkout's launcher.

```bash
cohort=runs/naacl-demo/paired-001-inference-nemotron
flyte run --local workflows/screening_flyte2_pace.py screen_all_models_pace \
  --dataset "$cohort/validation.parquet" --split_name validation \
  --models llama3.1:8b --candidate_text_cols title_abstract,methods \
  --classify_limit 2 --out_dir runs/pace-screen-rehearsal
```

Use a new output directory and inspect the prediction CSVs and `summary.json`.
For a full run, omit `--classify_limit` and plan GPU resources for the selected
model profiles. Local artifacts remain on the Slurm filesystem.
