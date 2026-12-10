# Package installation and release

The `meta-analysis-screen` distribution includes the `meta-screening`
CLI, prompts, and bundled configs. First [create a virtual environment](../README.md#set-up-your-environment)
on Linux, macOS, or Windows.

Choose the `tokenizer` extra for token counting or screening. The base
package is enough for downloading and preparing existing Parquet files.

## Install from PyPI

Follow the [PyPI installation steps](../README.md#set-up-your-environment).
If reusing an environment that contains `meta-screening-benchmark`, uninstall
that distribution before installing `meta-analysis-screen`. Both distributions
install the `meta-screening` command and `meta_screening` import.

The PyPI page uses [the package overview](PACKAGE_OVERVIEW.md) as its project
description. Changes to that description appear with a new release.

`0.2.6.post3` prepares the custom-topic guide, reviewer walkthrough, and
canonical project links for PyPI. It preserves the dataset and screening
implementation from `0.2.6`.

<details>
<summary>Archived review distributions</summary>

## Archived review wheel

Save the supplied `0.2.0rc15` wheel in the current directory and compare
its SHA-256 digest with `SHA256SUMS`.

```text
python -m pip install "./meta_screening_benchmark-0.2.0rc15-py3-none-any.whl[tokenizer]"
python -m pip check
meta-screening --version
meta-screening prepare-inference --help
meta-screening screen --help
```

Follow the [usage guide](INFERENCE.md) to download a cohort, rehearse
inference, or try a small PubMed build.
Record the dataset commit, file hashes, and wheel hash when sharing results.

## Archived TestPyPI release

The review release is [0.2.0rc15 on TestPyPI](https://test.pypi.org/project/meta-screening-benchmark/0.2.0rc15/).
Download the pinned wheel and install it as a local file so PyPI supplies its
dependencies. [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/using-testpypi/).

```text
python -m pip download --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ "meta-screening-benchmark==0.2.0rc15"
python -m pip install "./meta_screening_benchmark-0.2.0rc15-py3-none-any.whl[tokenizer]"
python -m pip check
meta-screening --version
meta-screening prepare-inference --help
meta-screening screen --help
```

</details>

## Build and verify distributions

From the repository root with a separate build environment active, run the
maintainer commands in Bash, Zsh, or WSL 2:

```bash
python -m pip install -e ".[dev,release]"
python -m pytest -q
python -m build --outdir dist
version=$(python -c 'from importlib.metadata import version; print(version("meta-analysis-screen"))')
python -m twine check --strict \
  "dist/meta_analysis_screen-$version-py3-none-any.whl" \
  "dist/meta_analysis_screen-$version.tar.gz"
```

Test the wheel in a clean environment outside the checkout. Check dependency
resolution and bundled configs, then run the cohort command and inference
rehearsal on pinned data. Build a wheel from the sdist and compare the installed
module and resource contents. Place both archive hashes in `SHA256SUMS` for
reviewers. The wheel includes the portable CLI and offline release curation. Use the
repository checkout or source distribution for paired generation and Flyte workflows.

## Upload to PyPI

Confirm the version is available on the target registry before upload.
Use a [production PyPI upload token](https://pypi.org/manage/account/token/).
Enter the token when Twine prompts for a password.

```bash
version=$(python -c 'from importlib.metadata import version; print(version("meta-analysis-screen"))')
python -m twine upload --repository-url https://upload.pypi.org/legacy/ --username __token__ \
  "dist/meta_analysis_screen-$version-py3-none-any.whl" \
  "dist/meta_analysis_screen-$version.tar.gz"
```

Download the published wheel and compare its hash against the verified build.
