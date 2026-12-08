"""Interactive first-run credential setup, persisted to a local .env file.

`pip install` cannot itself prompt interactively (wheel installs run no code,
and sdist builds happen in an isolated, non-interactive environment), so
credentials are collected the first time a command actually needs them.
Complements .env.example, which stays as a manual/CI-friendly template.
"""
from __future__ import annotations

import os
import re
import sys
from getpass import getpass

from .env_file import ENV_FILENAME, load_local_env, write_env_values

# Practical syntax check, not full RFC 5322: local part, @, domain with a dot,
# no whitespace. Good enough to catch typos before they end up in .env. NCBI
# does not verify this email is tied to an actual NCBI account -- it's just
# contact info for their usage policy, so that isn't something to check for.
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _is_valid_email(value: str) -> bool:
    return bool(_EMAIL_RE.match(value))


def run_interactive_setup() -> dict[str, str]:
    """Prompt for NCBI/HF credentials and write them to ./.env in the cwd."""
    print("Meta-Screening  |  Credential setup")
    print("\nNCBI")
    print("  Contact email  Required for PubMed/PMC requests.")
    print("  API key        Optional; increases the request limit from 3/s to 10/s.")
    print("  Get a key      https://www.ncbi.nlm.nih.gov/account/settings/")
    print("\nHugging Face")
    print("  Read token     Used for gated dataset/tokenizer access.")
    print("  Create token   https://huggingface.co/settings/tokens")
    print("  Model access   https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct")
    print(f"\nSave to {os.path.abspath(ENV_FILENAME)}")
    print("Press Enter to keep existing values. Secret input is hidden.\n")

    existing_email = os.environ.get("NCBI_EMAIL", "")
    existing_key = os.environ.get("NCBI_API_KEY", "")
    existing_hf_token = os.environ.get("HF_TOKEN", "")

    def _ask(prompt: str) -> str:
        try:
            return input(prompt).strip()
        except EOFError:
            raise SystemExit(
                "\n[error] No input available to answer the prompt above "
                "(stdin is closed/non-interactive).\n"
                "Set NCBI_EMAIL (and optionally NCBI_API_KEY/HF_TOKEN) as "
                "environment variables, or in a local .env file, instead."
            ) from None

    def _ask_secret(prompt: str) -> str:
        try:
            return getpass(prompt).strip()
        except EOFError:
            raise SystemExit(
                "\n[error] No input available for the secret prompt above. "
                "Set the value as an environment variable or in a local .env file."
            ) from None

    email = _ask(f"NCBI_EMAIL (required){f' [{existing_email}]' if existing_email else ''}: ")
    email = email or existing_email
    while not email or not _is_valid_email(email):
        if email:
            print(f"  '{email}' doesn't look like a valid email address (expected something like name@domain.com).")
        email = _ask("NCBI_EMAIL: ")

    api_key = _ask_secret(
        "NCBI_API_KEY (optional; Enter keeps the configured value)"
        f"{' [configured]' if existing_key else ''}: "
    )
    api_key = api_key or existing_key

    hf_token = _ask_secret(
        "HF_TOKEN (needed for the default gated tokenizer; Enter keeps the configured value)"
        f"{' [configured]' if existing_hf_token else ''}: "
    )
    hf_token = hf_token or existing_hf_token

    values = {"NCBI_EMAIL": email}
    if api_key:
        values["NCBI_API_KEY"] = api_key
    if hf_token:
        values["HF_TOKEN"] = hf_token
    write_env_values(values)

    os.environ["NCBI_EMAIL"] = email
    if api_key:
        os.environ["NCBI_API_KEY"] = api_key
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    print(f"\nSaved to {os.path.abspath(ENV_FILENAME)}. Edit that file anytime to change these values.")
    return values


def ensure_ncbi_credentials(email_env: str = "NCBI_EMAIL") -> None:
    """Ensure an NCBI email is available, prompting interactively if needed.

    In a non-interactive session (CI, piped stdin) this raises a clear error
    instead of hanging on input().
    """
    load_local_env()
    if os.environ.get(email_env):
        return

    if not sys.stdin.isatty():
        raise SystemExit(
            f"[error] {email_env} is not set and this session is non-interactive.\n"
            "Run `meta-screening init` first, or set NCBI_EMAIL (and optionally "
            "NCBI_API_KEY) as environment variables or in a local .env file."
        )

    run_interactive_setup()
