"""Credential and external-service preflight checks.

The checks in this module are deliberately read-only. They validate that a
new environment can reach the services needed for a rebuild before the user
starts a long PubMed/PMC crawl. No credential value is ever included in a
report or exception message.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

from meta_screening import DISTRIBUTION_NAME


HF_DATASET_REPO = "roymgabriel/meta-analysis-screen-dataset"
HF_DATASET_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO}"
HF_DATASET_API = f"https://huggingface.co/api/datasets/{HF_DATASET_REPO}"
HF_DATASET_README = f"{HF_DATASET_URL}/resolve/main/README.md"
NCBI_EINFO_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OA_PICKLE = "oa_pmid_to_pmcid.pkl"
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str
    required: bool = True
    metadata: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return self.status != "fail"


def _result(
    name: str,
    status: str,
    detail: str,
    *,
    required: bool = True,
    metadata: dict[str, Any] | None = None,
) -> CheckResult:
    if status not in {"pass", "warn", "fail"}:
        raise ValueError(f"Unsupported preflight status: {status}")
    return CheckResult(
        name=name,
        status=status,
        detail=detail,
        required=required,
        metadata=metadata,
    )


def _resolve_hf_token() -> str:
    """Return an environment or `hf auth login` token without exposing it."""
    token = (
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
    )
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return ""
    return str(get_token() or "").strip()


def check_ncbi_credentials(*, online: bool = True, timeout: float = 15.0) -> list[CheckResult]:
    email = os.environ.get("NCBI_EMAIL", "").strip()
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    out: list[CheckResult] = []

    if not email:
        out.append(
            _result(
                "NCBI contact email",
                "fail",
                "NCBI_EMAIL is missing. Run `meta-screening init`.",
            )
        )
        return out
    if not _EMAIL_RE.match(email):
        out.append(
            _result(
                "NCBI contact email",
                "fail",
                "NCBI_EMAIL does not have a valid email shape.",
            )
        )
        return out
    out.append(_result("NCBI contact email", "pass", "NCBI_EMAIL is configured."))

    if api_key:
        out.append(
            _result("NCBI API key", "pass", "NCBI_API_KEY is configured.", required=False)
        )
    else:
        out.append(
            _result(
                "NCBI API key",
                "warn",
                "Not configured; the rebuild will use NCBI's lower unauthenticated rate limit.",
                required=False,
            )
        )

    if not online:
        return out

    params = {"db": "pubmed", "retmode": "json", "email": email}
    if api_key:
        params["api_key"] = api_key
    try:
        response = requests.get(NCBI_EINFO_URL, params=params, timeout=timeout)
    except requests.RequestException:
        out.append(
            _result(
                "NCBI Entrez connectivity",
                "fail",
                "Could not reach NCBI E-utilities. Check the network and retry.",
                metadata={"retryable": True},
            )
        )
        return out

    if response.status_code != 200:
        detail = f"NCBI returned HTTP {response.status_code}."
        if api_key:
            detail += " Check NCBI_API_KEY without pasting it into logs."
        out.append(_result("NCBI Entrez connectivity", "fail", detail, metadata={"retryable": response.status_code == 429 or response.status_code >= 500}))
    else:
        out.append(
            _result(
                "NCBI Entrez connectivity",
                "pass",
                "PubMed E-utilities responded successfully.",
            )
        )
    return out


def check_oa_index(cfg: dict[str, Any]) -> CheckResult:
    from .oa_paths import oa_paths
    csv_path, pickle_path = oa_paths(cfg)
    # Do not accept an HTTP error document merely because it is nonempty.
    import csv
    import gzip
    import pickle

    errors = []
    for path in (pickle_path, csv_path):
        if not path.is_file():
            continue
        try:
            if path == pickle_path:
                with path.open("rb") as handle:
                    index = pickle.load(handle)
                if not isinstance(index, dict) or not index or not all(
                    str(k).isdigit() and str(v).isdigit() for k, v in index.items()
                ):
                    raise ValueError("expected a nonempty PMID-to-numeric-PMCID dictionary")
            else:
                opener = gzip.open if str(path).endswith(".gz") else open
                with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    header = [h.strip().lower() for h in next(reader, [])]
                    pmid = next((i for i, h in enumerate(header) if "pmid" in h), None)
                    pmcid = next((i for i, h in enumerate(header) if "pmcid" in h or "accession" in h), None)
                    if pmid is None or pmcid is None:
                        raise ValueError("missing PMID/PMCID CSV columns (possibly an HTML error page)")
                    valid = False
                    for _, row in zip(range(1000), reader):
                        if len(row) > max(pmid, pmcid) and row[pmid].strip().isdigit() and row[pmcid].strip().removeprefix("PMC").isdigit():
                            valid = True
                            break
                    if not valid:
                        raise ValueError("no usable PMID/PMCID mapping in first 1000 rows")
            return _result("PMC Open Access index", "pass", f"Validated {path.resolve()}.")
        except (OSError, ValueError, EOFError, pickle.UnpicklingError, UnicodeError, csv.Error) as exc:
            errors.append(f"{path.name}: {exc}")
    return _result(
        "PMC Open Access index", "fail",
        ("; ".join(errors) + ". " if errors else f"Missing OA index: neither {csv_path.resolve()} nor {pickle_path.resolve()} is a usable file. ")
        + "The legacy NCBI oa_file_list.csv download was retired in August 2026. "
        "Run `meta-screening prepare-oa-index --oa-source pubmed`, or supply a trusted archived OA CSV/cache. See docs/SETUP.md. "
        "PMC-ids.csv is not an OA eligibility list.",
    )


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


def _model_is_present(requested: str, installed: Iterable[str]) -> bool:
    requested = requested.strip()
    for value in installed:
        value = value.strip()
        if value == requested:
            return True
        if ":" not in requested and value.startswith(requested + ":"):
            return True
    return False


def check_ollama(model: str, *, timeout: float = 10.0) -> list[CheckResult]:
    host = _ollama_host()
    try:
        response = requests.get(f"{host}/api/tags", timeout=timeout)
    except requests.RequestException:
        return [
            _result(
                "Ollama server",
                "fail",
                f"No Ollama server responded at {host}. Start Ollama and retry.",
                metadata={"retryable": True},
            )
        ]
    if response.status_code != 200:
        return [
            _result(
                "Ollama server",
                "fail",
                f"Ollama returned HTTP {response.status_code} at {host}.",
                metadata={"retryable": response.status_code == 429 or response.status_code >= 500},
            )
        ]
    try:
        payload = response.json()
    except ValueError:
        return [_result("Ollama server", "fail", "Ollama returned invalid JSON.")]

    installed = []
    selected: dict[str, Any] | None = None
    for item in payload.get("models", []):
        if isinstance(item, dict):
            names = [str(item.get(key, "")) for key in ("name", "model")]
            installed.extend(names)
            if selected is None and _model_is_present(requested=model, installed=names):
                selected = item
    out = [_result("Ollama server", "pass", f"Ollama responded at {host}.")]
    if _model_is_present(model, installed):
        metadata = {
            key: selected.get(key)
            for key in ("name", "model", "digest", "size", "modified_at", "details")
            if selected is not None and selected.get(key) is not None
        }
        digest = str(metadata.get("digest", ""))
        digest_note = f" (digest {digest})" if digest else ""
        out.append(
            _result(
                "Ollama model",
                "pass",
                f"Model `{model}` is installed{digest_note}.",
                metadata=metadata,
            )
        )
    else:
        out.append(
            _result(
                "Ollama model",
                "fail",
                f"Model `{model}` is missing. Run `ollama pull {model}`.",
            )
        )
    return out


def check_llm_generation_settings(cfg: dict[str, Any]) -> CheckResult:
    """Validate and display the decoding controls used by construction agents."""
    llm = cfg.get("llm", {})
    provider = str(llm.get("provider", "ollama"))
    if provider.lower() != "ollama":
        return _result(
            "LLM decoding controls",
            "fail",
            f"Unsupported llm.provider `{provider}`; this builder requires `ollama`.",
        )
    try:
        temperature = float(llm.get("temperature", 0.0))
        seed = int(llm.get("seed", 42))
    except (TypeError, ValueError):
        return _result(
            "LLM decoding controls",
            "fail",
            "llm.temperature must be numeric and llm.seed must be an integer.",
        )
    if temperature < 0:
        return _result(
            "LLM decoding controls",
            "fail",
            "llm.temperature must be non-negative.",
        )
    explicit = "temperature" in llm and "seed" in llm
    status = "pass" if explicit else "warn"
    suffix = "" if explicit else " (one or both values were omitted; defaults applied)"
    thinking = f", think={llm['think']!r}" if llm.get("think") is not None else ""
    return _result(
        "LLM decoding controls",
        status,
        f"Ollama temperature={temperature:g}, seed={seed}{thinking}{suffix}.",
        required=explicit,
    )


def probe_generation_model(cfg: dict[str, Any]) -> None:
    """Verify the selected model can return schema-constrained JSON before retrieval."""
    llm = cfg["llm"]
    think = llm.get("think")
    model = llm["model"]
    response = requests.post(
        f"{_ollama_host()}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": 'Return exactly {"ok": true}.'}],
            "stream": False,
            "format": {
                "type": "object", "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"], "additionalProperties": False,
            },
            "options": {
                "temperature": float(llm.get("temperature", 0)),
                "seed": int(llm.get("seed", 42)), "num_ctx": 8192, "num_predict": 1200,
            },
            **({"think": think} if think is not None else {}),
        },
        timeout=300,
    )
    response.raise_for_status()
    try:
        result = response.json()
        message = result["message"]
        content = json.loads(message["content"])
        prompt_tokens = result.get("prompt_eval_count")
        valid = (isinstance(content, dict) and list(content) == ["ok"] and content["ok"] is True
                 and type(prompt_tokens) is int
                 and 0 < prompt_tokens <= 8192 - 1200 - 128 and result.get("done_reason") != "length")
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Ollama model {model} did not return valid structured JSON.") from exc
    if not valid:
        raise ValueError(f"Ollama model {model} failed the structured JSON probe at an 8,192-token context.")
    if think is False and message.get("thinking"):
        raise ValueError(f"Ollama model {model} returned reasoning with --think off. Select a supported level or use --think auto.")


def check_tokenizer(tokenizer_name_or_path: str) -> CheckResult:
    try:
        from transformers import AutoTokenizer
    except Exception:
        return _result(
            "Hugging Face tokenizer",
            "fail",
            "The tokenizer extra is not installed. Install "
            f"`{DISTRIBUTION_NAME}[tokenizer]`.",
        )

    common = {
        "use_fast": True,
        "trust_remote_code": False,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            local_files_only=True,
            **common,
        )
    except Exception:
        tokenizer = None

    if tokenizer is None and not Path(tokenizer_name_or_path).expanduser().exists():
        headers = {}
        token = _resolve_hf_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        probe_url = (
            f"https://huggingface.co/{tokenizer_name_or_path}/resolve/main/"
            "tokenizer_config.json"
        )
        try:
            probe = requests.head(
                probe_url,
                headers=headers,
                allow_redirects=True,
                timeout=15,
            )
        except requests.RequestException:
            return _result(
                "Hugging Face tokenizer",
                "fail",
                f"Could not reach Hugging Face for `{tokenizer_name_or_path}`. "
                "Check the network and authentication before starting the build.",
            )
        if probe.status_code != 200:
            return _result(
                "Hugging Face tokenizer",
                "fail",
                f"Hugging Face denied or could not resolve `{tokenizer_name_or_path}` "
                f"(HTTP {probe.status_code}). Accept the model license and run "
                "`hf auth login` or set HF_TOKEN with `meta-screening init`.",
            )

    try:
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, **common)
    except Exception as exc:
        return _result(
            "Hugging Face tokenizer",
            "fail",
            f"Could not load `{tokenizer_name_or_path}` ({type(exc).__name__}). "
            "For the default gated tokenizer, accept its Hugging Face license and "
            "run `hf auth login` or set HF_TOKEN with `meta-screening init`.",
        )
    commit_hash = getattr(tokenizer, "_commit_hash", None)
    if not commit_hash and isinstance(getattr(tokenizer, "init_kwargs", None), dict):
        commit_hash = tokenizer.init_kwargs.get("_commit_hash")
    metadata = {"identifier": tokenizer_name_or_path}
    if commit_hash:
        metadata["revision"] = str(commit_hash)
    revision_note = f" at revision {commit_hash}" if commit_hash else ""
    del tokenizer
    return _result(
        "Hugging Face tokenizer",
        "pass",
        f"Tokenizer `{tokenizer_name_or_path}` loaded successfully{revision_note}.",
        metadata=metadata,
    )


def check_public_dataset(*, timeout: float = 15.0) -> CheckResult:
    try:
        metadata_response = requests.get(
            HF_DATASET_API,
            headers={},
            timeout=timeout,
        )
    except requests.RequestException:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            "Could not reach Hugging Face. Check the internet connection.",
        )
    if metadata_response.status_code in {401, 403}:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            "Hugging Face denied access. Accept the dataset terms, then run "
            "`hf auth login` or set HF_TOKEN.",
        )
    if metadata_response.status_code != 200:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            f"Hugging Face returned HTTP {metadata_response.status_code}.",
        )

    try:
        metadata = metadata_response.json()
    except ValueError:
        metadata = {}
    gated = bool(metadata.get("gated"))
    token = _resolve_hf_token() if gated else ""
    if gated and not token:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            "The released dataset is gated. Accept its access terms, then run "
            "`hf auth login` or set HF_TOKEN.",
            metadata={"gated": metadata.get("gated")},
        )

    try:
        file_response = requests.get(
            HF_DATASET_README,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=timeout,
        )
    except requests.RequestException:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            "The dataset metadata is reachable, but a released file could not "
            "be downloaded.",
            metadata={"gated": metadata.get("gated")},
        )
    if file_response.status_code == 200:
        return _result(
            "Published Hugging Face dataset",
            "pass",
            "The released dataset is reachable with the configured Hugging Face access.",
            metadata={"gated": metadata.get("gated")},
        )
    if file_response.status_code in {401, 403}:
        return _result(
            "Published Hugging Face dataset",
            "fail",
            "Hugging Face denied the file download. Accept the dataset terms, "
            "then run `hf auth login` or set HF_TOKEN.",
            metadata={"gated": metadata.get("gated")},
        )
    return _result(
        "Published Hugging Face dataset",
        "fail",
        f"Hugging Face returned HTTP {file_response.status_code} for a released file.",
        metadata={"gated": metadata.get("gated")},
    )


def summarize_checks(mode: str, checks: list[CheckResult]) -> dict[str, Any]:
    failures = [check.name for check in checks if check.status == "fail"]
    warnings = [check.name for check in checks if check.status == "warn"]
    return {
        "mode": mode,
        "passed": not failures,
        "retryable": bool(failures) and all((check.metadata or {}).get("retryable") is True
                                            for check in checks if check.status == "fail"),
        "failures": failures,
        "warnings": warnings,
        "checks": [asdict(check) for check in checks],
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"meta-screening doctor ({report['mode']})")
    print("=" * 48)
    labels = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    for check in report["checks"]:
        print(f"[{labels[check['status']]}] {check['name']}: {check['detail']}")
    print("=" * 48)
    print("PASS" if report["passed"] else "FAIL")


def write_report(report: dict[str, Any], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_rebuild_checks(
    cfg: dict[str, Any],
    *,
    tokenizer: str,
    require_tokenizer: bool,
    online: bool = True,
) -> dict[str, Any]:
    model = str(cfg.get("llm", {}).get("model", "llama3"))
    checks: list[CheckResult] = []
    try:
        from .execution import verification_workers
        workers = verification_workers(cfg)
        checks.append(_result("Verification execution", "pass", f"{workers} ordered workers; configure the Ollama server for matching parallelism."))
    except (ValueError, TypeError, AttributeError) as exc:
        checks.append(_result("Verification execution", "fail", str(exc)))
    checks.extend(check_ncbi_credentials(online=online))
    checks.append(check_oa_index(cfg))
    checks.append(check_llm_generation_settings(cfg))
    ollama_checks = check_ollama(model)
    checks.extend(ollama_checks)
    expected_digest = cfg.get("llm", {}).get("expected_digest")
    model_check = next((c for c in ollama_checks if c.name == "Ollama model" and c.status == "pass"), None)
    if expected_digest and model_check is not None:
        installed_digest = (model_check.metadata or {}).get("digest")
        if installed_digest == expected_digest:
            checks.append(_result("Generation model digest", "pass", "Installed model matches the historical digest."))
        elif installed_digest:
            checks.append(_result("Generation model digest", "fail", "Model digest differs from the frozen v2 model; preserve this as a separate experiment, not a historical reproduction."))
        else:
            checks.append(_result("Generation model digest", "fail", "Ollama did not report a digest for the installed model. Verify the model before attempting historical reproduction."))
    if cfg.get("generation_quality", {}).get("enabled"):
        try:
            from .dataset_builder import _require_config
            _require_config(cfg)
            checks.append(_result("Generation quality inputs", "pass", "scope-v2 policies and the exact exclusion manifest are available."))
        except (ValueError, OSError, KeyError) as exc:
            checks.append(_result("Generation quality inputs", "fail", str(exc)))
    if require_tokenizer:
        checks.append(check_tokenizer(tokenizer))
    else:
        checks.append(
            _result(
                "Hugging Face tokenizer",
                "warn",
                "Not checked because token-count finalization was not requested.",
                required=False,
            )
        )
    return summarize_checks("rebuild", checks)


def run_download_checks() -> dict[str, Any]:
    return summarize_checks("dataset-download", [check_public_dataset()])
