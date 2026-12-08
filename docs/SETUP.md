# Reproduce a dataset release

<a name="1-install"></a>
<a name="create-an-environment"></a>
<a name="install-from-the-checkout"></a>
<a name="2-set-up-access"></a>

[Environment and credentials](../README.md#set-up-your-environment) are on the
README. Use a source checkout for the paired launcher and offline replay.

<a name="3-run-a-small-build"></a>
<a name="choose-an-oa-index"></a>

The [usage guide](INFERENCE.md#build-a-small-dataset) covers the first PubMed
build and how to get the Open Access lookup index. Run the commands below from
the repository root.

## Full regeneration in tmux

The paired launcher runs Nemotron as the primary candidate and Qwen as the
generation-model ablation. Each uses the same three topics, search budgets,
parser, acceptance rules, and verification worker count. Both build from live
PubMed and PMC with separate source and model caches. The final coverage report
determines whether the primary candidate covers all three topics.

The commands below use Linux with systemd. On macOS, start Ollama and use
the paired launcher from your terminal. Skip the systemd helper. On Windows,
run the paired launcher in a Linux or WSL 2 environment with access to
Ollama. The Bash examples also work in WSL 2. [Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

From the checkout on Linux, pull Nemotron alongside the Qwen model from the
smoke test. The helper restarts Ollama, so run it when the service is idle.

```bash
ollama pull nemotron-3-nano:30b
bash scripts/configure_ollama_parallel.sh
tmux new-session -s meta-build
```

Inside tmux, activate the environment from the repository root and run one
paired build:

```bash
source .venv/bin/activate
python -u scripts/run_generation.py build --output-dir runs/paired-001 \
  --num-per-topic 1500 --workers 4
```

The full scan checks service and model readiness before generation.
To run only the bounded scientific pilot, use a separate output directory.

```bash
python -u scripts/run_generation.py pilot --output-dir runs/paired-pilot-001 \
  --pilot-targets 100 --workers 4
```

To require passing pilots before a full search, add `--pilot-targets 100`
to the full build. Use the full-scan coverage report to measure topic
availability. For a single-model diagnostic, see the
[Nemotron pilot guide](GENERATION_ABLATION.md#diagnose-an-individual-review).

Detach with `Ctrl-b d` and reattach with `tmux attach -t meta-build`. When a
build is interrupted, use `resume` with the same output directory, cap and
worker settings. Keep the same code and model digests. Inspect `build.log`,
`run_timing.json`, and `coverage_report.json`; a completed dataset can lack
a topic and fail the publication coverage check.

### Independent repeat

For a second independent run, use a fresh directory. The comparison reads
the first run after both arms of the second run finish:

```bash
python -u scripts/run_generation.py build --output-dir runs/paired-002 \
  --num-per-topic 1500 --workers 4 --compare-run runs/paired-001
```

Check `runs/paired-002/run_comparison.json` for retained pairs and per-label
agreement, and compare the two coverage reports. Exact reproduction of one
saved run uses offline replay.

### Qwen-only build

To build a standalone Qwen cohort with the installed package, complete the
[generation setup](INFERENCE.md#generate-with-another-ollama-model) and run:

```bash
meta-screening generate qwen2.5:14b --output-dir runs/qwen-001
```

Use the paired launcher to compare models with the same recorded worker
settings and run format.

## Exact offline replay

For a completed paired build, replay recorded PubMed responses, PMC XML and
model responses with the recorded package code and dependency versions:

```bash
python -u scripts/run_generation.py replay \
  --from-run runs/paired-001 --output-dir runs/paired-001-replay
```

Check `generation_replay_report.json` for raw CSV hashes and per-split checks
of identity, label, text, row order and Parquet checksums. The replay opens no
live retrieval or generation connection. Retain the recorded run, including
`plan.json`, source and model responses, and its `implementation/` code.
Preserve the matching OA index and Python dependency versions. For a run
with the saved implementation, use the recorded Python environment.

```bash
run="$PWD/runs/paired-001"
PYTHONPATH="$run/implementation/src" python -B -u "$run/implementation/scripts/run_generation.py" \
  replay --from-run "$run" --output-dir "$PWD/runs/paired-001-replay"
```

Use an implementation snapshot from a trusted run. A fresh live run is a new
observation even with temperature 0, seed 42 and pinned model weights.

## Post-hoc section cleaning

A completed paired run can be cleaned offline using its Parquet splits,
matching JATS parse receipts and cached tokenizer. Use a new output directory:

```bash
meta-screening clean-sections --run runs/paired-001 \
  --output-dir runs/paired-001-section-cleaned
```

The command accepts either a single build directory or a paired run. For a
single build it writes `recovered/` and `splits/` directly under the output
directory. For a paired run these directories are under each arm.

The `recovered/` directory preserves every pair and split with source-backed
section assignments. The `splits/` directory contains the five-section
complete subset. The report records source checksums, reassignment evidence,
missingness and attrition. For a benchmark intended for dissemination, run
the release curation below and use the verified release files for inference.

## Build the Hub bundles

After a paired run completes, curate both arms from the saved sources and
prepare upload directories:

```bash
meta-screening curate-release --run runs/paired-001 \
  --output-dir runs/paired-001-public
```

The command includes section recovery, bibliography reconciliation,
article-rights checks, and split isolation. It needs the cached tokenizer
and saved source receipts. See the [release guide](HF_DATASET_CARD.md)
for output verification and upload.
