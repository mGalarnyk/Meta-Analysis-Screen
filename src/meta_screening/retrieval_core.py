#!/usr/bin/env python3
"""
Cardiology (MACE) meta-analysis dataset builder  --  batched + OA-prefiltered.

Pipeline, gates, dedup, parsing, and no-fallback rules for the current
citation-conditioned relevance builder.

  (1) BATCHED efetch. Instead of one HTTP request per paper, we fetch up to
      ~150 papers in a single efetch call (POST, comma-separated PMC IDs) and
      split the multi-article XML response. This cuts request COUNT by ~150x,
      which is the only thing that matters once you're rate-limited.

  (2) LOCAL OA pre-filter. We load NCBI's PMC Open Access file list once
      (PMID -> PMCID for every OA-subset article) into memory. Then:
        - resolving a PMID to a PMCID is an instant local dict lookup (no elink),
        - non-OA papers are dropped BEFORE any fetch (kills the ~85% wasted
          fetches), and
        - a meta-analysis whose references contain fewer than MIN_USABLE_REFS
          OA papers is skipped before we fetch anything or even call Ollama.

If the OA file list isn't present, the script still runs but falls back to the
old (slow) per-paper elink resolution, with a loud warning.

Hard rules:
  - NO fallbacks. A paper is only included if it's in PMC OA with parseable
    full-text sections. If Ollama can't produce a research question or search
    query, the whole meta-analysis is dropped.
  - References: keep the meta only if >= MIN_USABLE_REFS usable full-text refs.
  - Every fetched reference is label 1; every known bibliography PMID is barred
    from the label-0 pool even if its full text could not be fetched.
  - Candidate dates are bounded per target review. Unresolved temporal
    contradictions fail closed instead of being silently relabeled.
  - Non-references: target 10x refs; accept at >= NONREF_ACCEPT_FRACTION of that target, else drop.
  - Dedup is per meta-analysis (a paper may recur across different metas).
"""

import csv
import json
from pathlib import Path
import calendar
import gzip
import os
import pickle
import threading
import time
import re
from datetime import date
from functools import partial
from importlib.resources import files
from typing import Dict, List, Optional, Set
from xml.etree import ElementTree as ET

import requests
import ollama
from Bio import Entrez, Medline

from .execution import ordered_checks
from .transient import ModelServiceError, is_transient_error
from .env_file import load_local_env
from .ordered_article import (
    LEGACY_PARSER_VERSION,
    PARSER_VERSION,
    PREVIOUS_PARSER_VERSION,
    SECTION_RECOVERY_PARSER_VERSION,
)


_PROMPTS = files("meta_screening.prompts")
RESEARCH_QUESTION_PROMPT = _PROMPTS.joinpath("research_question.txt").read_text(encoding="utf-8")
SEARCH_QUERY_INITIAL_PROMPT = _PROMPTS.joinpath("search_query_initial.txt").read_text(encoding="utf-8")
SEARCH_QUERY_BROADENING_PROMPT = _PROMPTS.joinpath("search_query_broadening.txt").read_text(encoding="utf-8")

load_local_env()


# ------------------------------------------------------------------ config

Entrez.email = os.environ.get("NCBI_EMAIL", "")
# NCBI's E-utilities reject requests with an empty (but present) api_key param
# with a 400, so an unset key must be None, not "".
Entrez.api_key = os.environ.get("NCBI_API_KEY") or None
OLLAMA_MODEL   = "llama3"
OLLAMA_TEMPERATURE = 0.0
OLLAMA_SEED = 42
OLLAMA_THINK: bool | str | None = None

DEFAULT_TIMEOUT        = 120   # seconds per HTTP request (batches are bigger)
BATCH_SIZE             = 150   # PMC IDs per efetch call (NCBI tolerates a few hundred)
MIN_REFS_TOTAL         = 15    # ignore meta-analyses citing fewer than this
MIN_USABLE_REFS        = 10    # must retrieve at least this many usable refs
NONREF_MULTIPLIER      = 10
NONREF_ACCEPT_FRACTION = 0.7
MIN_BODY_CHARS         = 500
MIN_NONREFS = 10
NONREF_SEARCH_PAGE_SIZE = 200
NONREF_SEARCH_MAX_RECORDS = 9999
TARGET_SEARCH_REPORTS = []
NETWORK_RETRY_ATTEMPTS = 5
NETWORK_RETRY_BASE_DELAY = 5.0
VERIFICATION_WORKERS = 1
BUILD_AUDIT = None

# OA index files
OA_FILE_LIST_CSV = "data/oa/oa_file_list.csv"          # downloaded once (or supply your own)
OA_INDEX_PICKLE  = "data/oa/oa_pmid_to_pmcid.pkl"      # fast-reload cache built from the CSV
PMC_CACHE_FILE   = "pmc_id_cache.json"         # only used in the slow elink fallback

SECTION_KEYS = ["abstract", "introduction", "methods",
                "results",  "discussion",  "conclusion", "other"]

# A parsed section shorter than this many characters is treated as noise
# (a leaked heading, an "N/A", a stray label) and blanked out.
MIN_SECTION_CHARS = 10

class SourceRetrievalError(RuntimeError):
    """A source request failed, so the target must remain unresolved for resume."""

def _retry_network(operation, *, description: str, attempts: int = NETWORK_RETRY_ATTEMPTS):
    """Retry bounded external requests and fail closed after the last attempt."""
    if getattr(BUILD_AUDIT, "replay", False) is True:
        raise SourceRetrievalError(f"Offline replay would require an unrecorded request: {description}")
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt == attempts:
                raise SourceRetrievalError(
                    f"{description} failed after {attempts} attempts"
                ) from exc
            delay = NETWORK_RETRY_BASE_DELAY * attempt
            print(
                f"  [network retry] {description}: {type(exc).__name__}; "
                f"retrying in {delay:.0f}s ({attempt}/{attempts})",
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")

# Per-paper metadata columns (pulled from the article's own JATS front matter,
# no extra API calls). Order here is the order they appear in the CSV.
META_KEYS = ["pmid", "pmcid", "url", "doi", "journal",
             "authors", "year", "month", "day", "pub_date",
             "pub_date_precision", "article_type"]

TARGET_META_KEYS = [
    "target_meta_pmid",
    "target_meta_title",
    "target_meta_year",
    "target_meta_month",
    "target_meta_pub_date",
    "target_meta_article_types",
]

CSV_HEADER = (
    ["meta_id"]
    + TARGET_META_KEYS
    + ["research_question", "title"]
    + SECTION_KEYS
    + ["discussion_conclusion", "full_text"]
    + META_KEYS
    + ["label"]
)


# ------------------------------------------------------------------ rate limiter

class _RateLimiter:
    def __init__(self, rate: float):
        self._min_interval = 1.0 / rate
        self._next_allowed = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
            self._next_allowed = time.monotonic() + self._min_interval


def _make_rate_limiter() -> _RateLimiter:
    return _RateLimiter(8.0 if Entrez.api_key else 2.5)


_rl: _RateLimiter = _make_rate_limiter()


# ------------------------------------------------------------------ OA index (PMID -> PMCID)

_oa_index: Dict[str, str] = {}
_oa_index_loaded = False


def _build_oa_index_from_csv(csv_path: str) -> Dict[str, str]:
    """Parse the PMC OA file list CSV into {PMID: numeric_PMCID}. Header auto-detected."""
    opener = gzip.open if csv_path.endswith(".gz") else open
    idx: Dict[str, str] = {}
    with opener(csv_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError("OA file list appears empty.")
        cols = [h.strip().lower() for h in header]

        def find_col(*needles):
            for i, h in enumerate(cols):
                if any(n in h for n in needles):
                    return i
            return None

        pmid_i  = find_col("pmid")
        pmcid_i = find_col("accession", "pmcid")
        if pmid_i is None or pmcid_i is None:
            raise ValueError(f"Could not find PMID/PMCID columns in header: {header}")

        n = 0
        for row in reader:
            if len(row) <= max(pmid_i, pmcid_i):
                continue
            pmid  = row[pmid_i].strip()
            pmcid = row[pmcid_i].strip().replace("PMC", "")
            if pmid and pmcid:
                idx[pmid] = pmcid
            n += 1
            if n % 1_000_000 == 0:
                print(f"  [oa-index] parsed {n:,} rows...")
    return idx


def load_oa_index(csv_path: str = OA_FILE_LIST_CSV,
                  pickle_path: str | None = None,
                  auto_download: bool = False) -> bool:
    """
    Load the OA PMID->PMCID index. Tries pickle, then CSV (building+caching a
    pickle), otherwise directs users to prepare-oa-index. Returns True if loaded.
    """
    global _oa_index, _oa_index_loaded
    from .oa_paths import oa_paths
    resolved_csv, resolved_pickle = oa_paths({"paths": {"oa_file_list": csv_path}})
    csv_path = str(resolved_csv)
    pickle_path = str(resolved_pickle) if pickle_path is None else pickle_path

    if os.path.exists(pickle_path):
        try:
            with open(pickle_path, "rb") as f:
                _oa_index = pickle.load(f)
            _oa_index_loaded = True
            print(f"[oa-index] Loaded {len(_oa_index):,} OA PMID->PMCID mappings "
                  f"from {pickle_path}")
            return True
        except Exception as e:
            print(f"[oa-index] Could not load pickle ({e}); will rebuild.")

    if not os.path.exists(csv_path) and auto_download:
        print("[oa-index] The legacy automatic download is retired. "
              "Run `meta-screening prepare-oa-index --oa-source pubmed` first.")

    if os.path.exists(csv_path):
        print(f"[oa-index] Building index from {csv_path} (one-time)...")
        try:
            _oa_index = _build_oa_index_from_csv(csv_path)
            _oa_index_loaded = True
            try:
                with open(pickle_path, "wb") as f:
                    pickle.dump(_oa_index, f, protocol=pickle.HIGHEST_PROTOCOL)
                print(f"[oa-index] Cached {len(_oa_index):,} mappings to {pickle_path}")
            except Exception as e:
                print(f"[oa-index] (could not cache pickle: {e})")
            print(f"[oa-index] Loaded {len(_oa_index):,} OA PMID->PMCID mappings")
            return True
        except Exception as e:
            print(f"[oa-index] Failed to build index ({e}).")

    print("[oa-index] No valid OA index loaded. Run `meta-screening prepare-oa-index --oa-source pubmed` "
          "then rerun.")
    _oa_index_loaded = False
    return False


# ------------------------------------------------------------------ PMC ID cache (slow fallback only)

_pmc_cache: Dict[str, Optional[str]] = {}
_pmc_cache_lock = threading.Lock()


def _load_pmc_cache():
    global _pmc_cache
    if os.path.exists(PMC_CACHE_FILE):
        try:
            with open(PMC_CACHE_FILE, encoding="utf-8") as f:
                _pmc_cache = json.load(f)
        except Exception:
            _pmc_cache = {}


def _save_pmc_cache():
    if not _pmc_cache:
        return
    try:
        with open(PMC_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_pmc_cache, f)
    except Exception:
        pass


def _resolve_pmc_id(pmid: str) -> Optional[str]:
    """PMID -> numeric PMCID. Index lookup if loaded (OA-only), else slow elink."""
    if _oa_index_loaded:
        return _oa_index.get(pmid)   # None == not in OA subset == skip, no fetch

    # ---- slow fallback: elink + cache ----
    with _pmc_cache_lock:
        if pmid in _pmc_cache:
            return _pmc_cache[pmid]
    _rl.acquire()
    try:
        handle = Entrez.elink(dbfrom="pubmed", id=pmid, linkname="pubmed_pmc")
        link_records = Entrez.read(handle)
        handle.close()
        pmc_id = None
        if link_records[0]["LinkSetDb"]:
            pmc_id = link_records[0]["LinkSetDb"][0]["Link"][0]["Id"]
    except Exception:
        pmc_id = None
    with _pmc_cache_lock:
        _pmc_cache[pmid] = pmc_id
    return pmc_id


# ------------------------------------------------------------------ HTTP fetch (batched + single)

def _efetch_pmc_batch(pmcids: List[str], timeout: int = DEFAULT_TIMEOUT,
                      max_retries: int = 5) -> Optional[bytes]:
    """Fetch many PMC articles in one POST, stopping on exhausted retries."""
    if not pmcids:
        return None
    if BUILD_AUDIT:
        cached = BUILD_AUDIT.load_source("pmc", pmcids)
        if cached is not None:
            return cached
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    data = {"db": "pmc", "id": ",".join(pmcids), "retmode": "xml", "rettype": "full"}
    if Entrez.api_key:
        data["api_key"] = Entrez.api_key

    def fetch():
        _rl.acquire()
        response = requests.post(url, data=data, timeout=timeout)
        response.raise_for_status()
        if not response.content:
            raise TimeoutError("PMC returned an empty response")
        ET.fromstring(response.content)  # Never cache a truncated/invalid response.
        return response.content

    content = _retry_network(
        fetch,
        description=f"PMC batch fetch ({len(pmcids)} article IDs)",
        attempts=max_retries,
    )
    if BUILD_AUDIT:
        BUILD_AUDIT.save_source("pmc", pmcids, content)
    return content


def _efetch_pmc_single(pmc_id: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[bytes]:
    """Single-article fetch (used by the single-paper helper / test_parse)."""
    return _efetch_pmc_batch([pmc_id], timeout=timeout)


# ------------------------------------------------------------------ Ollama

def call_llama3(
    prompt: str,
    model: Optional[str] = None,
    max_retries: int = 5,
    retry_delay: float = 3.0,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    json_output: bool = False,
    json_schema: Optional[dict] = None,
) -> str:
    resolved_model = OLLAMA_MODEL if model is None else str(model)
    resolved_temperature = OLLAMA_TEMPERATURE if temperature is None else float(temperature)
    resolved_seed = OLLAMA_SEED if seed is None else int(seed)
    extra = {"format": json_schema or "json"} if json_output else {}
    if OLLAMA_THINK is not None:
        extra["think"] = OLLAMA_THINK
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  Calling {resolved_model} (attempt {attempt}/{max_retries})...")
            call_started = time.monotonic()
            response = ollama.chat(
                model=resolved_model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": resolved_temperature,
                    "seed": resolved_seed,
                    **({"num_ctx": 8192, "num_predict": 1200} if json_output else {}),
                },
                **extra,
            )
            if BUILD_AUDIT:
                BUILD_AUDIT.record("llm_timing", model=resolved_model,
                                   wall_seconds=round(time.monotonic() - call_started, 6),
                                   **{key: response.get(key) for key in
                                      ("total_duration", "load_duration", "prompt_eval_count",
                                       "prompt_eval_duration", "eval_count", "eval_duration")})
            if json_output:
                # The server reports tokens after applying its actual model
                # template. Treat exhausted/missing usage as an unverified
                # response, even if a partial response happens to be JSON.
                used = response.get("prompt_eval_count")
                if type(used) is not int or used > 8192 - 1200 - 128 or response.get("done_reason") == "length":
                    if BUILD_AUDIT:
                        BUILD_AUDIT.record("generation_context_rejected", prompt_tokens=used,
                                           done_reason=response.get("done_reason"))
                    return ""
            message = response["message"]
            content = message["content"].strip()
        except Exception as e:
            if getattr(e, "status_code", None) in {400, 401, 403, 404}:
                raise
            print(f"  Ollama error: {type(e).__name__}")
            if attempt < max_retries:
                print(f"  Retrying in {retry_delay}s... (is Ollama running?)")
                time.sleep(retry_delay)
            else:
                if is_transient_error(e):
                    raise ModelServiceError("Ollama unavailable; current target remains unresolved for resume") from e
                print(f"  Giving up after {max_retries} attempts.")
        else:
            if OLLAMA_THINK is False and message.get("thinking"):
                raise ValueError(f"Ollama model {resolved_model} returned reasoning with llm.think disabled.")
            return content
    return ""


# ------------------------------------------------------------------ PubMed search / details


DEFAULT_MACE_TOPIC_QUERY = (
    '('
    'MACE[Title/Abstract] '
    'OR "major adverse cardiac events"[Title/Abstract] '
    'OR "major adverse cardiovascular events"[Title/Abstract] '
    'OR "cardiovascular outcomes"[Title/Abstract] '
    'OR "cardiovascular events"[Title/Abstract] '
    'OR "cardiac events"[Title/Abstract] '
    'OR "cardiovascular risk"[Title/Abstract] '
    'OR "myocardial infarction"[Title/Abstract] '
    'OR "heart failure"[Title/Abstract] '
    'OR "stroke"[Title/Abstract] '
    ') '
    'AND ("meta-analysis"[Publication Type] OR "meta-analysis"[Title/Abstract] '
    'OR "systematic review"[Publication Type] OR "systematic review"[Title/Abstract])'
)


def _read_topic_query_file(path: str) -> List[str]:
    queries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            q = line.strip()
            if not q or q.startswith("#"):
                continue
            queries.append(q)
    return queries


def search_meta_analyses(max_results: int = 1000,
                         topic_queries: Optional[List[str]] = None) -> List[str]:
    """Search PubMed for target meta-analysis/systematic-review papers.

    If topic_queries is None, use the default MACE query. If multiple queries
    are supplied, results are deduplicated in retrieval order.
    """
    queries = topic_queries or [DEFAULT_MACE_TOPIC_QUERY]
    all_pmids: List[str] = []
    seen: Set[str] = set()

    per_query_retmax = max_results if len(queries) == 1 else max_results

    for qi, query in enumerate(queries, 1):
        print(f"Searching target meta-analysis/systematic-review papers "
              f"(query {qi}/{len(queries)}, retmax={per_query_retmax})...")
        try:
            def fetch_search():
                _rl.acquire()
                handle = Entrez.esearch(
                    db="pubmed",
                    term=query,
                    retmax=per_query_retmax,
                    sort="relevance",
                )
                try:
                    return Entrez.read(handle)
                finally:
                    handle.close()

            record = _retry_network(
                fetch_search,
                description=f"target-review PubMed search {qi}/{len(queries)}",
            )
            if record.get("ERROR") or record.get("ErrorList"):
                raise ValueError("PubMed returned a target search error")
            pmids = record["IdList"]
            if BUILD_AUDIT:
                search_report = {"query": query, "total_results": int(record.get("Count", len(pmids))),
                                 "retrieval_cap": max_results, "returned": len(pmids)}
                search_report["stop_reason"] = (
                    "retrieval_cap" if search_report["total_results"] > len(pmids) else "search_exhausted")
                TARGET_SEARCH_REPORTS.append(search_report)
                BUILD_AUDIT.record("target_search", **search_report)
            print(f"  Found {len(pmids)} papers for query {qi}")
            for p in pmids:
                if p not in seen:
                    seen.add(p)
                    all_pmids.append(p)
                    if len(all_pmids) >= max_results:
                        break
        except Exception as e:
            print(f"Error searching for target meta-analyses: {e}")
            if BUILD_AUDIT:
                BUILD_AUDIT.record("target_search", query=query, stop_reason="retrieval_error")
                raise CandidateSearchError("Target-review search failed") from e

        if len(all_pmids) >= max_results:
            break

    print(f"Found {len(all_pmids)} unique target meta-analysis/systematic-review papers")
    return all_pmids


def _parse_medline_date(value: str, *, source: str) -> Dict[str, str]:
    """Parse a MEDLINE publication date without inventing precision.

    ``DEP`` commonly uses ``YYYYMMDD`` while ``DP`` commonly uses values such
    as ``2025 Jan``, ``2025 Jan 15``, or ``2025``.  The normalized date uses
    first-day placeholders for storage, and ``ceiling`` preserves the latest
    date consistent with the source precision for temporal filtering.
    """
    raw = str(value or "").strip()
    empty = {
        "year": "", "month": "", "day": "", "date": "",
        "precision": "", "ceiling": "", "source": source, "raw": raw,
    }
    if not raw:
        return empty

    compact = re.fullmatch(r"((?:19|20)\d{2})(\d{2})?(\d{2})?", raw)
    if compact:
        year = compact.group(1)
        month = _month_to_num(compact.group(2) or "")
        day = _day_to_num(compact.group(3) or "")
    else:
        year, month, day = _parse_date_text(raw)

        # MEDLINE permits ``YYYY Mon DD``; _parse_date_text intentionally
        # handles general prose dates but not this year-first textual form.
        tokens = re.sub(r"[-/]", " ", raw).replace(",", " ").split()
        month_index = None
        if year and not month:
            for index, token in enumerate(tokens):
                candidate_month = _month_to_num(token)
                if candidate_month:
                    month = candidate_month
                    month_index = index
                    break
        elif month:
            for index, token in enumerate(tokens):
                if _month_to_num(token) == month:
                    month_index = index
                    break
        if year and month and not day:
            remaining = tokens[(month_index + 1) if month_index is not None else 0 :]
            for token in remaining:
                candidate_day = _day_to_num(token)
                if candidate_day:
                    day = candidate_day
                    break

    precision = _date_precision(year, month, day)
    if not year:
        return empty

    # Reject impossible calendar values rather than emitting a plausible-looking
    # normalized string that could silently weaken the temporal gate.
    try:
        if precision == "day":
            date(int(year), int(month), int(day))
        elif precision == "month":
            calendar.monthrange(int(year), int(month))
        else:
            date(int(year), 1, 1)
    except (TypeError, ValueError, calendar.IllegalMonthError):
        return empty

    normalized = _date_to_pub_date(year, month, day)
    if precision == "day":
        ceiling = normalized
    elif precision == "month":
        ceiling = f"{year}-{month}-{calendar.monthrange(int(year), int(month))[1]:02d}"
    else:
        ceiling = f"{year}-12-31"

    return {
        "year": year,
        "month": month,
        "day": day,
        "date": normalized,
        "precision": precision,
        "ceiling": ceiling,
        "source": source,
        "raw": raw,
    }


def _resolve_target_publication_date(record: Dict) -> Dict[str, str]:
    """Use the earliest valid electronic/print publication date in MEDLINE."""
    dep = record.get("DEP", "")
    if isinstance(dep, list):
        dep = dep[0] if dep else ""
    parsed_dep = _parse_medline_date(dep, source="MEDLINE_DEP")

    dp = record.get("DP", "")
    if isinstance(dp, list):
        dp = dp[0] if dp else ""
    parsed_dp = _parse_medline_date(dp, source="MEDLINE_DP")

    valid = [item for item in [parsed_dep, parsed_dp] if item["date"]]
    if not valid:
        return parsed_dep
    # Compare earliest possible dates. For equal normalized dates, prefer DEP
    # because it directly identifies electronic publication.
    return min(
        valid,
        key=lambda item: (item["date"], 0 if item["source"] == "MEDLINE_DEP" else 1),
    )


def _parse_medline_year_month(dp: str) -> tuple[str, str, str]:
    """Parse MEDLINE DP into year, month, and YYYY-MM-01.

    Examples: '2025 Jan', '2025 Jan-Feb', '2025', '2025 01'.
    Missing month defaults to January.
    """
    parsed = _parse_medline_date(dp, source="MEDLINE_DP")
    if not parsed["date"]:
        return "", "", ""
    return parsed["year"], parsed["month"] or "01", parsed["date"]

def get_paper_details(pmid: str, include_references: bool = True) -> Optional[Dict]:
    cache_identity = [pmid, include_references]
    if BUILD_AUDIT:
        cached = BUILD_AUDIT.load_source("details", cache_identity)
        if cached is not None:
            details = json.loads(cached)
            if details is None:
                return None
            if "mesh_terms" not in details:
                saved_record = BUILD_AUDIT.load_source("pubmed", pmid)
                details["mesh_terms"] = json.loads(saved_record).get("MH", []) if saved_record else []
            return details
    def fetch_medline():
        _rl.acquire()
        handle = Entrez.efetch(db="pubmed", id=pmid, rettype="medline", retmode="text")
        try:
            return list(Medline.parse(handle))
        finally:
            handle.close()

    records = _retry_network(fetch_medline, description=f"PubMed details for PMID {pmid}")
    if not records:
        if BUILD_AUDIT:
            BUILD_AUDIT.save_source("details", cache_identity, "null")
        return None
    rec = records[0]
    if BUILD_AUDIT:
        BUILD_AUDIT.save_source("pubmed", pmid, json.dumps(dict(rec), default=str))
    title = rec.get("TI", "")
    pub_types = rec.get("PT", [])
    target_date = _resolve_target_publication_date(rec)

    ref_pmids = []
    if include_references:
        def fetch_references():
            _rl.acquire()
            handle = Entrez.elink(dbfrom="pubmed", id=pmid, linkname="pubmed_pubmed_refs")
            try:
                return Entrez.read(handle)
            finally:
                handle.close()

        try:
            link_records = _retry_network(
                fetch_references,
                description=f"PubMed references for PMID {pmid}",
            )
            ref_pmids: List[str] = []
            if link_records[0]["LinkSetDb"]:
                ref_pmids = [lnk["Id"] for lnk in link_records[0]["LinkSetDb"][0]["Link"]]
        except Exception as exc:
            if BUILD_AUDIT:
                BUILD_AUDIT.record("reference_fetch_failure", pmid=pmid, error_type=type(exc).__name__)
            raise

    ref_pmids = list(dict.fromkeys(ref_pmids))
    result = {
        "pmid": pmid,
        "title": title,
        "abstract": rec.get("AB", ""),
        "doi": next((str(x).replace(" [doi]", "") for x in rec.get("AID", []) if str(x).endswith(" [doi]")), ""),
        "reference_pmids": ref_pmids,
        "target_meta_year": target_date["year"],
        "target_meta_month": target_date["month"],
        "target_meta_pub_date": target_date["date"],
        # Internal temporal-provenance keys. They deliberately do not alter the
        # stable public 96-column schema in TARGET_META_KEYS.
        "target_meta_pub_date_precision": target_date["precision"],
        "target_meta_pub_date_ceiling": target_date["ceiling"],
        "target_meta_pub_date_source": target_date["source"],
        "target_meta_pub_date_raw": target_date["raw"],
        "target_meta_article_types": "; ".join(pub_types),
        "mesh_terms": list(rec.get("MH", [])),
    }
    if BUILD_AUDIT:
        BUILD_AUDIT.save_source("details", cache_identity, json.dumps(result))
    return result


def _with_publication_ceiling(query: str, ceiling: str) -> str:
    """Constrain a candidate query to papers available by a target-review date."""
    if not ceiling:
        raise ValueError("A publication ceiling is required for candidate retrieval.")
    y, m, d = ceiling.split("-")
    return (
        f"({query}) AND "
        f'(\"1800/01/01\"[Date - Publication] : \"{y}/{m}/{d}\"[Date - Publication])'
    )


class CandidateSearchError(RuntimeError):
    """A failed search is not evidence that the candidate pool is exhausted."""

def iter_similar_paper_pages(query, exclude_pmids, publication_ceiling,
                             page_size=200, max_records=9999):
    """Visit successive PubMed result pages, including fully excluded pages.

    PubMed ESearch exposes at most the first 10,000 records. The configured
    ceiling is reported as a search limit, never as genuine exhaustion.
    """
    if page_size < 1 or not 1 <= max_records <= 9999:
        raise ValueError("Search page size must be positive and record limit must be 1-9999")
    bounded_query = _with_publication_ceiling(query, publication_ceiling)
    offset = 0
    while offset < max_records:
        requested = min(page_size, max_records - offset)
        identity = [bounded_query, offset, requested]
        try:
            def fetch_page():
                _rl.acquire()
                handle = Entrez.esearch(
                    db="pubmed", term=bounded_query, retstart=offset,
                    retmax=requested, sort="relevance"
                )
                try:
                    return Entrez.read(handle)
                finally:
                    handle.close()

            cached = BUILD_AUDIT.load_source("candidate_search", identity) if BUILD_AUDIT else None
            if cached is not None:
                record = json.loads(cached)
            else:
                record = _retry_network(
                    fetch_page,
                    description=f"candidate PubMed search at offset {offset}",
                )
            if record.get("ERROR") or record.get("ErrorList"):
                raise ValueError("PubMed returned a search error")
            total = int(record["Count"])
            ids = [str(pmid) for pmid in record["IdList"]]
            if not ids and offset < total:
                raise ValueError("Empty result page before the reported result count")
            if BUILD_AUDIT and cached is None:
                BUILD_AUDIT.save_source("candidate_search", identity, json.dumps({"Count": total, "IdList": ids}))
        except Exception as exc:
            raise CandidateSearchError(f"Candidate search failed at offset {offset}") from exc
        next_offset = offset + len(ids)
        exhausted = next_offset >= total
        limited = next_offset >= max_records and not exhausted
        yield {"query": bounded_query, "offset": offset, "total_results": total,
               "returned": len(ids), "pmids": [p for p in ids if p not in exclude_pmids],
               "exhausted": exhausted, "limited": limited}
        if exhausted or limited:
            break
        offset = next_offset

def search_similar_papers(
    query: str,
    exclude_pmids: Set[str],
    max_results: int,
    publication_ceiling: str,
) -> List[str]:
    _rl.acquire()
    try:
        bounded_query = _with_publication_ceiling(query, publication_ceiling)
        handle = Entrez.esearch(
            db="pubmed", term=bounded_query, retmax=max_results * 2, sort="relevance"
        )
        record = Entrez.read(handle)
        handle.close()
        pmids = [p for p in record["IdList"] if p not in exclude_pmids]
        return pmids[:max_results]
    except Exception as e:
        print(f"Error searching similar papers: {e}")
        return []


# ------------------------------------------------------------------ JATS XML parsing

def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag

def _normalize_ws(text: str) -> str:
    return " ".join(text.split())

def _iter_by_tag(elem, name: str):
    return [e for e in elem.iter() if _strip_ns(e.tag) == name]

def _find_first(elem, name: str):
    for e in elem.iter():
        if _strip_ns(e.tag) == name:
            return e
    return None

def _child_title(elem) -> str:
    for child in elem:
        if _strip_ns(child.tag) == "title":
            return _normalize_ws("".join(child.itertext()))
    return ""

def _para_text(p) -> str:
    return _normalize_ws("".join(p.itertext()))

def _rows_to_markdown(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    out = ["| " + " | ".join(c.replace("|", "\\|") for c in rows[0]) + " |",
           "| " + " | ".join(["---"] * ncol) + " |"]
    for r in rows[1:]:
        out.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)

def _render_table(table_wrap, *, legacy=False) -> str:
    """Render JATS table-wrap as a clearly delimited compact Markdown block.

    We keep tables because they can contain eligibility-relevant data, but
    delimit them so downstream users can remove or keep them deterministically.
    """
    from .ordered_article import text
    render_text = partial(text, legacy=legacy)
    label = caption = ""
    for child in table_wrap:
        t = _strip_ns(child.tag)
        if t == "label":
            label = render_text(child)
        elif t == "caption":
            caption = render_text(child)

    head = label or "Table"
    title = f"{head}: {caption}" if caption else head

    rendered_tables = []
    parents = {child: parent for parent in table_wrap.iter() for child in parent}
    def containing_table(node):
        while node in parents:
            node = parents[node]
            if _strip_ns(node.tag) == "table":
                return node
        return None
    for table_el in _iter_by_tag(table_wrap, "table"):
        # Nested table text belongs to its parent cell, once. Separate sibling
        # panels remain separate Markdown tables in source order.
        if containing_table(table_el) is not None:
            continue
        rows = []
        occupied = {}
        for row_index, tr in enumerate(_iter_by_tag(table_el, "tr")):
            if containing_table(tr) is not table_el:
                continue
            cells = []
            column = 0
            for cell in tr:
                if _strip_ns(cell.tag) not in ("td", "th"):
                    continue
                while occupied.get((row_index, column), False):
                    cells.append("")
                    column += 1
                value = render_text(cell)
                try:
                    colspan = max(1, min(100, int(cell.get("colspan", "1"))))
                    rowspan = max(1, min(1000, int(cell.get("rowspan", "1"))))
                except ValueError:
                    colspan = rowspan = 1
                cells.extend([value] + [""] * (colspan - 1))
                for r in range(row_index + 1, row_index + rowspan):
                    for c in range(column, column + colspan):
                        occupied[(r, c)] = True
                column += colspan
            if cells:
                rows.append(cells)
        rendered_tables.append(_rows_to_markdown(rows))

    md = "\n\n".join(value for value in rendered_tables if value)
    if md:
        return f"[TABLE_START: {title}]\n{md}\n[TABLE_END]"
    return f"[TABLE: {title}]"

def _render_fig(fig, *, legacy=False) -> str:
    from .ordered_article import text
    label = ""
    captions = []
    for child in fig:
        t = _strip_ns(child.tag)
        if t == "label":
            label = text(child, legacy=legacy)
        elif t in {"caption", "statement", "p", "legend", "title", "notes"}:
            value = text(child, legacy=legacy)
            if value and value not in captions:
                captions.append(value)
    head = label or "Figure"
    caption = " ".join(captions)
    return f"[{head}: {caption}]" if caption else f"[{head}]"

def _render_list(lst) -> str:
    items = []
    for li in _iter_by_tag(lst, "list-item"):
        txt = _normalize_ws("".join(li.itertext()))
        if txt:
            items.append(f"- {txt}")
    return "\n".join(items)

def _node_text(elem) -> str:
    parts: List[str] = []
    for child in elem:
        tag = _strip_ns(child.tag)
        if tag == "title":
            continue
        elif tag == "sec":
            sub = _child_title(child)
            if sub:
                parts.append(f"#### {sub}")
            parts.append(_node_text(child))
        elif tag == "p":
            parts.append(_para_text(child))
        elif tag == "table-wrap":
            parts.append(_render_table(child))
        elif tag == "fig":
            parts.append(_render_fig(child))
        elif tag == "list":
            parts.append(_render_list(child))
        else:
            txt = _normalize_ws("".join(child.itertext()))
            if txt:
                parts.append(txt)
    return "\n\n".join(p for p in parts if p and p.strip())

# Keyword vocabularies for each canonical bucket. Substring match on a
# lowercased, punctuation-normalized heading. Order of the buckets tuple below
# is the DEFAULT precedence when a heading matches more than one bucket and no
# explicit merged-heading rule applies.
_SECTION_KEYWORDS = {
    "introduction": (
        "introduction", "background", "rationale", "objective",
        "aim", "aims", "purpose", "context", "overview", "preface",
        "significance", "motivation", "problem statement", "hypothes",
    ),
    "methods": (
        "method", "methodology", "material", "materials and method",
        "patient", "participant", "subject", "study population",
        "population", "cohort", "sample", "recruitment", "enrol",
        "procedure", "protocol", "intervention", "treatment",
        "data collection", "data extraction", "data source",
        "data acquisition", "measurement", "assessment", "apparatus",
        "experimental", "experiment setup", "setup", "study design",
        "design", "study selection", "selection criteria",
        "statistical analys", "statistical method", "analysis plan",
        "analytic", "search strategy", "literature search",
        "eligibility", "inclusion criteria", "exclusion criteria",
        "outcome measure", "endpoint", "definition", "follow-up",
        "follow up", "quality assessment", "risk of bias",
        "data synthesis", "randomiz", "randomis", "sampling",
    ),
    "results": (
        "result", "finding", "outcome of", "observation",
        "primary outcome", "secondary outcome", "efficacy",
        "effectiveness", "subgroup analys", "sensitivity analys",
        "meta-analysis result", "pooled", "baseline characteristic",
        "study characteristic", "descriptive statistic",
        "performance", "evaluation result", "experimental result",
    ),
    "discussion": (
        "discussion", "interpretation", "implication",
        "clinical implication", "limitation", "strength",
        "comparison with", "principal finding", "in context",
        "generalizab", "generalisab", "clinical relevance",
    ),
    "conclusion": (
        "conclusion", "concluding", "final remark", "summary",
        "in summary", "take-home", "take home", "key message",
        "future direction", "future work", "future research",
        "recommendation", "perspectives", "closing",
    ),
}

# Default precedence when only single-bucket keywords hit.
_BUCKET_ORDER = ("introduction", "methods", "results", "discussion", "conclusion")


def _normalize_heading(title: str) -> str:
    """Lowercase, replace punctuation with spaces, collapse whitespace."""
    t = title.lower().strip()
    for ch in "/-_:;.,()[]{}&":
        t = t.replace(ch, " ")
    return " ".join(t.split())


def _buckets_matched(t: str) -> set:
    """Which canonical buckets does this normalized heading hit?"""
    hits = set()
    for bucket, kws in _SECTION_KEYWORDS.items():
        if any(k in t for k in kws):
            hits.add(bucket)
    return hits


def _map_section_heading(title: str) -> str:
    """
    Map a section heading to a canonical bucket.

    Improvements over the naive version:
      - punctuation-normalized matching (so "Results/Discussion",
        "Results & Discussion", "Results-Discussion" all work),
      - explicit handling of MERGED headings (e.g. "Results and
        Discussion", "Discussion and Conclusion") so the second half is
        not silently swallowed,
      - much larger keyword vocabulary,
      - deterministic precedence when several single buckets match.
    """
    t = _normalize_heading(title)
    if not t:
        return "other"

    hits = _buckets_matched(t)
    if not hits:
        return "other"

    # ---- explicit merged-heading rules (only when BOTH halves are present) ----
    # These are the two common combined headings in biomedical papers. We route
    # each to the section that carries the most decision-relevant content, and
    # the "other" merge is documented so downstream analysis is aware of it.
    if "results" in hits and "discussion" in hits:
        # "Results and Discussion": results content dominates and is the
        # more label-relevant half for screening.
        return "results"
    if "discussion" in hits and "conclusion" in hits:
        # "Discussion and Conclusion": keep with discussion (the longer,
        # substantive half); conclusion content rides along.
        return "discussion"
    if "methods" in hits and "results" in hits:
        return "methods"

    # ---- single-bucket precedence ----
    for bucket in _BUCKET_ORDER:
        if bucket in hits:
            return bucket

    return "other"

def _map_sec_type(sec_type: str) -> Optional[str]:
    """Map a JATS sec-type attribute to a bucket, or None if unrecognized."""
    s = sec_type.lower()
    if not s:
        return None
    # merged sec-types (e.g. "results|discussion") first
    if "results" in s and "discussion" in s:
        return "results"
    if "discussion" in s and "conclusion" in s:
        return "discussion"
    if "intro" in s:
        return "introduction"
    if any(x in s for x in ("methods", "materials", "subjects")):
        return "methods"
    if "results" in s:
        return "results"
    if "discussion" in s:
        return "discussion"
    if "conclusion" in s:
        return "conclusion"
    return None


def _month_to_num(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    try:
        n = int(float(value))
        if 1 <= n <= 12:
            return f"{n:02d}"
    except Exception:
        pass

    m = value.lower()[:3]
    month_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }
    return month_map.get(m, "")


def _day_to_num(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    try:
        n = int(float(value))
        if 1 <= n <= 31:
            return f"{n:02d}"
    except Exception:
        pass
    return ""


def _year_to_num(value: str) -> str:
    value = str(value or "").strip()
    m = re.search(r"(19|20)\d{2}", value)
    return m.group(0) if m else ""


def _parse_date_text(value: str) -> tuple[str, str, str]:
    """Parse conservative date strings such as 2025-06-25, 25 June 2025, June 2025."""
    s = str(value or "").strip()
    if not s:
        return "", "", ""

    # ISO-like: 2025-06-25 or 2025/06/25.
    m = re.search(r"((?:19|20)\d{2})[-/](\d{1,2})(?:[-/](\d{1,2}))?", s)
    if m:
        y = _year_to_num(m.group(1))
        mo = _month_to_num(m.group(2))
        d = _day_to_num(m.group(3) or "")
        return y, mo, d

    # Day Month Year: 25 June 2025.
    m = re.search(
        r"\b(\d{1,2})\s+"
        r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+"
        r"((?:19|20)\d{2})\b",
        s,
        flags=re.I,
    )
    if m:
        return _year_to_num(m.group(3)), _month_to_num(m.group(2)), _day_to_num(m.group(1))

    # Month Day Year: June 25 2025.
    m = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+"
        r"(\d{1,2}),?\s+((?:19|20)\d{2})\b",
        s,
        flags=re.I,
    )
    if m:
        return _year_to_num(m.group(3)), _month_to_num(m.group(1)), _day_to_num(m.group(2))

    # Month Year.
    m = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+((?:19|20)\d{2})\b",
        s,
        flags=re.I,
    )
    if m:
        return _year_to_num(m.group(2)), _month_to_num(m.group(1)), ""

    return _year_to_num(s), "", ""


def _date_precision(year: str, month: str, day: str) -> str:
    if year and month and day:
        return "day"
    if year and month:
        return "month"
    if year:
        return "year"
    return ""


def _date_to_pub_date(year: str, month: str, day: str) -> str:
    if not year:
        return ""
    return f"{year}-{month or '01'}-{day or '01'}"


def _date_rank(dtype: str, precision: str, order: int) -> tuple[int, int, int]:
    """Higher rank is better."""
    dtype = str(dtype or "").lower()
    type_rank = {
        "epub": 90,
        "ppub": 85,
        "pub": 80,
        "publication": 80,
        "published": 80,
        "electronic": 75,
        "online": 75,
        "collection": 20,
    }
    # Frontiers and other publishers can put useful dates under date-type.
    base = 10
    for key, val in type_rank.items():
        if key in re.split(r"[\s_-]+", dtype):
            base = max(base, val)
    precision_rank = {"day": 3, "month": 2, "year": 1, "": 0}.get(precision, 0)
    return base, precision_rank, -order


def _article_author_names(article, article_meta):
    from .ordered_article import child, tag, text

    xml_lang = "{http://www.w3.org/XML/1998/namespace}lang"
    language = (article_meta.get(xml_lang) or article.get(xml_lang) or "en").lower().split("-")[0]

    def language_rank(node):
        value = node.get(xml_lang, "").lower()
        return (value.split("-")[0] != language, bool(value))

    contributors = []
    for node in article_meta:
        if tag(node) == "contrib":
            contributors.append(node)
        elif tag(node) == "contrib-group":
            contributors.extend(el for el in node if tag(el) == "contrib")

    names = []
    for node in contributors:
        if (node.get("contrib-type") or "author").lower() != "author":
            continue
        options = list(node)
        alternatives = child(node, "name-alternatives")
        if alternatives is not None:
            options.extend(sorted(alternatives, key=language_rank))
        for name in options:
            name_type = tag(name)
            if name_type in {"name", "string-name"}:
                parts = (text(child(name, "surname")), text(child(name, "given-names")))
                value = " ".join(part for part in parts if part)
                if not value and name_type == "string-name":
                    value = text(name)
            elif name_type in {"collab", "collab-wrap"}:
                explicit = child(name, "collab-name")
                if explicit is not None:
                    value = text(explicit)
                else:
                    # The collaboration can also contain a separate member roster.
                    fragments = [name.text or ""]
                    for el in name:
                        if tag(el) not in {"contrib-group", "aff", "xref", "role", "address"}:
                            fragments.append(text(el))
                        fragments.append(el.tail or "")
                    value = _normalize_ws("".join(fragments))
            else:
                continue
            if value:
                names.append(value)
                break
    return names


def _extract_metadata(article, *, legacy=False, legacy_dates=False) -> Dict[str, str]:
    """
    Pull per-paper metadata out of the article's JATS <front> matter.
    No extra API calls -- this is all in the XML we already fetched.
    Returns a dict keyed by META_KEYS.
    """
    meta = {k: "" for k in META_KEYS}
    from .ordered_article import child
    front = child(child(article, "front"), "article-meta")

    # IDs.
    for aid in _iter_by_tag(front, "article-id") if front is not None else []:
        idtype = (aid.get("pub-id-type") or "").lower()
        val = _normalize_ws("".join(aid.itertext()))
        if idtype == "pmid" and not meta.get("pmid"):
            meta["pmid"] = val
        elif idtype in ("pmc", "pmcid") and not meta.get("pmcid"):
            meta["pmcid"] = val.replace("PMC", "")
        elif idtype == "doi" and not meta.get("doi"):
            meta["doi"] = val

    if meta.get("pmcid"):
        meta["url"] = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{meta['pmcid']}/"
    elif meta.get("doi"):
        meta["url"] = f"https://doi.org/{meta['doi']}"
    elif meta.get("pmid"):
        meta["url"] = f"https://pubmed.ncbi.nlm.nih.gov/{meta['pmid']}/"

    if front is None:
        return meta

    journal_meta = child(child(article, "front"), "journal-meta")
    jtitle = _find_first(journal_meta, "journal-title") if journal_meta is not None else None
    if jtitle is not None:
        meta["journal"] = _normalize_ws("".join(jtitle.itertext()))
    if not meta["journal"] and journal_meta is not None:
        for jid in _iter_by_tag(journal_meta, "journal-id"):
            if jid.get("journal-id-type") == "nlm-ta":
                meta["journal"] = _normalize_ws("".join(jid.itertext()))
                break

    atype = article.get("article-type") if hasattr(article, "get") else ""
    if atype and "article_type" in meta:
        meta["article_type"] = atype

    # Publication dates from article-meta/front.
    candidates = []
    pub_dates = _iter_by_tag(front, "pub-date")
    for i, pd in enumerate(pub_dates):
        dtype = " ".join(
            str(pd.get(k) or "")
            for k in ["pub-type", "date-type", "publication-format", "specific-use"]
        ).strip().lower() or "publication"
        if legacy_dates:
            rank_type = dtype
        else:
            # JATS date-type describes the event and publication-format names
            # its medium. An electronic collection is still a collection.
            rank_type = (pd.get("date-type") or pd.get("pub-type") or "publication").strip().lower()

        y = m = d = ""

        # Attribute dates.
        for attr in ["iso-8601-date", "date"]:
            ay, am, ad = _parse_date_text(pd.get(attr) or "")
            y, m, d = y or ay, m or am, d or ad

        # Element dates.
        y_el = m_el = d_el = string_date_el = None
        for c in pd:
            tag = _strip_ns(c.tag)
            if tag == "year":
                y_el = c
            elif tag == "month":
                m_el = c
            elif tag == "day":
                d_el = c
            elif tag == "string-date":
                string_date_el = c

        y = y or (_year_to_num(_normalize_ws("".join(y_el.itertext()))) if y_el is not None else "")
        m = m or (_month_to_num(_normalize_ws("".join(m_el.itertext()))) if m_el is not None else "")
        d = d or (_day_to_num(_normalize_ws("".join(d_el.itertext()))) if d_el is not None else "")

        if string_date_el is not None:
            sy, sm, sd = _parse_date_text(_normalize_ws("".join(string_date_el.itertext())))
            y, m, d = y or sy, m or sm, d or sd

        precision = _date_precision(y, m, d)
        rank = _date_rank(rank_type, precision, i)
        if y and rank[0] >= 75:
            candidates.append({
                "year": y,
                "month": m,
                "day": d,
                "precision": precision,
                "dtype": dtype,
                "rank": rank,
            })

    # Fallback: sometimes date is under article-meta/history. Use only if no pub-date candidate.
    if not candidates:
        for i, dt in enumerate(_iter_by_tag(front, "date")):
            dtype = str(dt.get("date-type") or "").lower()
            if dtype not in {"published", "pub", "epub", "ppub"}:
                continue
            y = m = d = ""
            for attr in ["iso-8601-date", "date"]:
                ay, am, ad = _parse_date_text(dt.get(attr) or "")
                y, m, d = y or ay, m or am, d or ad
            for c in dt:
                tag = _strip_ns(c.tag)
                val = _normalize_ws("".join(c.itertext()))
                if tag == "year":
                    y = y or _year_to_num(val)
                elif tag == "month":
                    m = m or _month_to_num(val)
                elif tag == "day":
                    d = d or _day_to_num(val)
            precision = _date_precision(y, m, d)
            if y:
                candidates.append({
                    "year": y,
                    "month": m,
                    "day": d,
                    "precision": precision,
                    "dtype": dtype,
                    "rank": _date_rank(dtype, precision, i),
                })

    if candidates:
        # Only publication dates establish availability. Collection, indexing,
        # acceptance, and receipt events do not.
        candidates = [c for c in candidates if c["rank"][0] >= 75]
    if candidates:
        candidates = [c for c in candidates if _candidate_publication_bounds(c)["earliest"]]
    if candidates:
        best = min(candidates, key=lambda x: (_date_to_pub_date(x["year"], x["month"], x["day"]), -x["rank"][1]))
        meta["_date_evidence"] = {"candidates": candidates, "selected": best}
        if "year" in meta:
            meta["year"] = best["year"]
        if "month" in meta:
            meta["month"] = best["month"]
        if "day" in meta:
            meta["day"] = best["day"]
        if "pub_date" in meta:
            meta["pub_date"] = _date_to_pub_date(best["year"], best["month"], best["day"])
        if "pub_date_precision" in meta:
            meta["pub_date_precision"] = best["precision"]

    if not legacy:
        meta["authors"] = "; ".join(_article_author_names(article, front))
        return meta

    # The frozen release used the original name-only extraction.
    names = []
    for contrib in _iter_by_tag(front, "contrib"):
        ctype = (contrib.get("contrib-type") or "author").lower()
        if ctype and ctype != "author":
            continue
        surname = given = ""
        for nm in contrib:
            if _strip_ns(nm.tag) == "name":
                for part in nm:
                    ptag = _strip_ns(part.tag)
                    if ptag == "surname":
                        surname = _normalize_ws("".join(part.itertext()))
                    elif ptag == "given-names":
                        given = _normalize_ws("".join(part.itertext()))
        full = " ".join(x for x in (surname, given) if x)
        if full:
            names.append(full)
    meta["authors"] = "; ".join(names)

    return meta

def _parse_article_element(article, *, parser_version=PARSER_VERSION) -> Optional[Dict]:
    """Parse a single <article> element into the sections + metadata dict."""
    from .ordered_article import extract_article, child
    section_recovery = {SECTION_RECOVERY_PARSER_VERSION, PARSER_VERSION}
    if parser_version not in {LEGACY_PARSER_VERSION, PREVIOUS_PARSER_VERSION, *section_recovery}:
        raise ValueError(f"Unsupported article parser version: {parser_version}")
    legacy = parser_version == LEGACY_PARSER_VERSION
    sections = extract_article(
        article, partial(_render_table, legacy=legacy),
        partial(_render_fig, legacy=legacy), legacy=legacy,
        recover_sections=parser_version in section_recovery,
    )
    front = child(article, "front")
    article_meta = child(front, "article-meta")
    title_el = _find_first(article_meta, "article-title") if article_meta is not None else None
    sections["title"] = _normalize_ws("".join(title_el.itertext())) if title_el is not None else ""
    sections["_parse_audit"]["parser_version"] = parser_version
    sections.update(_extract_metadata(
        article, legacy=legacy, legacy_dates=parser_version != PARSER_VERSION,
    ))
    return sections

def _cached_parse_article(article):
    """Reuse parsing only for identical XML, preserving the provider's article order."""
    if BUILD_AUDIT is None:
        return _parse_article_element(article)
    import hashlib
    digest = hashlib.sha256(ET.tostring(article)).hexdigest()
    return BUILD_AUDIT.cached_article(digest, lambda: _parse_article_element(article))


def _parse_pmc_article(xml_bytes: bytes, *, parser_version=PARSER_VERSION) -> Optional[Dict]:
    """Single-article convenience wrapper (also used by test_parse.py)."""
    root = ET.fromstring(xml_bytes)
    for el in root.iter():
        if _strip_ns(el.tag) == "article":
            return _parse_article_element(el, parser_version=parser_version)
    return None

def _split_articles(xml_bytes: bytes):
    """Return all top-level <article> elements from a (possibly multi-article) response."""
    root = ET.fromstring(xml_bytes)
    if _strip_ns(root.tag) == "article":
        return [root]
    return [c for c in list(root) if _strip_ns(c.tag) == "article"]

def _extract_article_pmcid(article) -> Optional[str]:
    """Pull the numeric PMC id from an <article> so we can map it back to its PMID."""
    from .ordered_article import child
    meta = child(child(article, "front"), "article-meta")
    for aid in list(meta) if meta is not None else []:
        if _strip_ns(aid.tag) == "article-id" and (aid.get("pub-id-type") or "").lower() in ("pmc", "pmcid"):
            return _normalize_ws("".join(aid.itertext())).replace("PMC", "")
    return None

def _is_usable(sections: Dict[str, str]) -> bool:
    """Require abstract plus at least one substantive canonical body section.

    This prevents abstract-only records and records whose only body content
    lands in `other` from entering the benchmark automatically.
    """
    abstract_len = len(sections.get("abstract", "") or "")
    has_abstract = abstract_len >= 100

    canonical_body_keys = ("introduction", "methods", "results", "discussion", "conclusion")
    canonical_lengths = [len(sections.get(k, "") or "") for k in canonical_body_keys]
    has_canonical_body = any(x >= 300 for x in canonical_lengths)

    canonical_body_len = sum(canonical_lengths)
    audit = sections.get("_parse_audit")
    if audit is not None:
        body_chars = sum(len(b["text"]) for b in audit["blocks"] if b["source_path"].startswith("/body") and b["kind"] == "text")
        missing_tables = any(w.get("reason") == "table_cells_unavailable" for w in audit.get("warnings", []))
        return has_abstract and body_chars >= MIN_BODY_CHARS and not audit.get("missing_source_blocks") and not missing_tables
    return has_abstract and has_canonical_body and canonical_body_len >= MIN_BODY_CHARS


# ------------------------------------------------------------------ fetch helpers

def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _fetch_sections_for_pmids(pmids: List[str], seen: Set[str],
                              timeout_seconds: int = DEFAULT_TIMEOUT,
                              batch_size: int = BATCH_SIZE) -> Dict[str, Dict]:
    """
    Resolve PMIDs -> PMCIDs (OA pre-filter), fetch in batched efetch calls,
    parse, and return {pmid: sections} for usable papers only.
    """
    pmid_pmcid: List = []
    for p in pmids:
        if p in seen:
            continue
        pmcid = _resolve_pmc_id(p)   # local OA lookup (or slow elink fallback)
        if pmcid:
            pmid_pmcid.append((p, pmcid))

    results: Dict[str, Dict] = {}
    if not pmid_pmcid:
        return results

    for chunk in _chunks(pmid_pmcid, batch_size):
        pmcid_to_pmid = {pmcid: p for p, pmcid in chunk}
        xml = _efetch_pmc_batch([pmcid for _, pmcid in chunk], timeout=timeout_seconds)
        if not xml:
            continue
        try:
            articles = _split_articles(xml)
        except ET.ParseError:
            continue
        for art in articles:
            apmcid = _extract_article_pmcid(art)
            pmid = pmcid_to_pmid.get(apmcid)
            if pmid is None:
                continue
            secs = _cached_parse_article(art)
            if secs and (secs.get("pmid") != pmid or secs.get("pmcid") != apmcid):
                if BUILD_AUDIT:
                    BUILD_AUDIT.record("candidate_rejected", pmid=pmid, reason="identity_mismatch")
                continue
            missing = [key for key in ("title", "abstract", "full_text", "url")
                       if secs and not str(secs.get(key) or "").strip()]
            if missing:
                if BUILD_AUDIT:
                    BUILD_AUDIT.record("candidate_rejected", pmid=pmid,
                                       reason="missing_required_source_fields", fields=missing)
                continue
            if secs and _is_usable(secs):
                results[pmid] = secs
                if BUILD_AUDIT:
                    BUILD_AUDIT.record("parsed_article", pmid=pmid, pmcid=apmcid,
                                       parse=secs.get("_parse_audit", {}), dates=secs.get("_date_evidence", {}))
            elif BUILD_AUDIT:
                BUILD_AUDIT.record("candidate_rejected", pmid=pmid, reason="unusable_full_text")
    return results


def get_full_text_sections(pmid: str,
                           timeout_seconds: int = DEFAULT_TIMEOUT) -> Optional[Dict]:
    """Single-paper fetch+parse (kept for test_parse.py and ad-hoc use)."""
    pmc_id = _resolve_pmc_id(pmid)
    if pmc_id is None:
        return None
    xml = _efetch_pmc_single(pmc_id, timeout=timeout_seconds)
    if xml is None:
        return None
    try:
        secs = _parse_pmc_article(xml)
    except ET.ParseError:
        return None
    if secs is None or not _is_usable(secs):
        return None
    return secs


# ------------------------------------------------------------------ LLM helpers

def generate_research_question(title: str, cache=None, cache_key: Optional[str] = None) -> Optional[str]:
    prompt = RESEARCH_QUESTION_PROMPT.format(title=title)

    def _call() -> str:
        return _clean_llm_query(call_llama3(prompt))

    q = cache.get_or_call(cache_key, prompt, OLLAMA_MODEL, _call) if cache is not None and cache_key else _call()
    return q if q else None



def _clean_llm_query(q: str) -> str:
    if not q:
        return ""
    lines = [ln.strip() for ln in q.splitlines() if ln.strip()]
    if not lines:
        return ""
    first = lines[0]
    for prefix in ("Search Query:", "Query:", "PubMed query:", "New broader query:"):
        if first.lower().startswith(prefix.lower()):
            first = first[len(prefix):].strip()
    return first.strip().strip('"').strip("'")

def generate_search_query(research_question: str, broaden: bool = False,
                          previous_query: str = "", cache=None,
                          cache_key: Optional[str] = None) -> Optional[str]:
    if broaden:
        prompt = SEARCH_QUERY_BROADENING_PROMPT.format(
            previous_query=previous_query,
            research_question=research_question,
        )
    else:
        prompt = SEARCH_QUERY_INITIAL_PROMPT.format(research_question=research_question)

    def _call() -> str:
        return _clean_llm_query(call_llama3(prompt))

    q = cache.get_or_call(cache_key, prompt, OLLAMA_MODEL, _call) if cache is not None and cache_key else _call()
    return q if q else None


# ------------------------------------------------------------------ row helper

def sections_to_row(meta_id: int,
                    target_meta: Dict[str, str],
                    research_question: str,
                    sections: Dict[str, str],
                    label: int) -> List:
    discussion_conclusion = sections.get("discussion_conclusion") or "\n\n".join(
        x for x in [sections.get("discussion", ""), sections.get("conclusion", "")]
        if x
    )

    return (
        [meta_id]
        + [target_meta.get(k, "") for k in TARGET_META_KEYS]
        + [research_question, sections.get("title", "")]
        + [sections.get(k, "") for k in SECTION_KEYS]
        + [discussion_conclusion, sections.get("full_text", "")]
        + [sections.get(k, "") for k in META_KEYS]
        + [label]
    )


def _candidate_publication_bounds(sections: Dict[str, str]) -> Dict[str, str]:
    """Return earliest/latest dates consistent with candidate date precision."""
    raw_date = str(sections.get("pub_date", "") or "").strip()
    precision = str(sections.get("pub_date_precision", "") or "").strip().lower()
    year = _year_to_num(sections.get("year", ""))
    month = _month_to_num(sections.get("month", ""))
    day = _day_to_num(sections.get("day", ""))

    if raw_date:
        parsed_year, parsed_month, parsed_day = _parse_date_text(raw_date)
        year = year or parsed_year
        month = month or parsed_month
        day = day or parsed_day
    if not precision:
        precision = _date_precision(year, month, day)
    if not year or precision not in {"day", "month", "year"}:
        return {"earliest": "", "latest": "", "precision": precision}

    if precision == "day":
        if not month or not day:
            return {"earliest": "", "latest": "", "precision": precision}
        try:
            exact = date(int(year), int(month), int(day)).isoformat()
        except ValueError:
            return {"earliest": "", "latest": "", "precision": precision}
        return {"earliest": exact, "latest": exact, "precision": precision}

    if precision == "month":
        if not month:
            return {"earliest": "", "latest": "", "precision": precision}
        try:
            last_day = calendar.monthrange(int(year), int(month))[1]
        except (ValueError, calendar.IllegalMonthError):
            return {"earliest": "", "latest": "", "precision": precision}
        return {
            "earliest": f"{year}-{month}-01",
            "latest": f"{year}-{month}-{last_day:02d}",
            "precision": precision,
        }

    return {
        "earliest": f"{year}-01-01",
        "latest": f"{year}-12-31",
        "precision": precision,
    }


def _candidate_is_temporally_valid(
    sections: Dict[str, str],
    *,
    target_boundary: str,
    cited: bool,
) -> tuple[bool, str]:
    """Validate candidate availability using precision-aware date intervals.

    For both cited and uncited candidates, the entire publication interval
    must be on or before the target's earliest possible publication date.
    Citation membership never overrides unresolved temporal evidence.
    """
    bounds = _candidate_publication_bounds(sections)
    if not bounds["earliest"] or not bounds["latest"]:
        return False, "missing_or_invalid_candidate_publication_date"
    if bounds["latest"] > target_boundary:
        return False, "candidate_not_certainly_available_by_target_publication"
    return True, "accepted"


# ------------------------------------------------------------------ per-meta processing

def _quality_target_dates(details, verifier, timeout_seconds=DEFAULT_TIMEOUT):
    """Use the earliest target boundary supported by PubMed or available JATS."""
    pmid = details["pmid"]
    pmcid = _oa_index.get(pmid) if _oa_index_loaded else None
    pubmed = {k: details.get(k, "") for k in (
        "target_meta_pub_date", "target_meta_pub_date_ceiling", "target_meta_pub_date_precision")}
    xml_dates = None
    reason = "pubmed_only_no_oa_target"
    if pmcid:
        xml = _efetch_pmc_batch([pmcid], timeout=timeout_seconds)
        try:
            articles = _split_articles(xml) if xml else []
            article = next((a for a in articles if _extract_article_pmcid(a) == str(pmcid)), None)
            metadata = _extract_metadata(article) if article is not None else {}
        except ET.ParseError:
            metadata = {}
        bounds = _candidate_publication_bounds(metadata)
        if metadata.get("pmid") != pmid or not bounds["earliest"]:
            verifier.audit.record("target_date_check", pmid=pmid, decision="uncertain",
                                  reason="target_pmc_identity_or_publication_date_unavailable")
            return False
        xml_dates = metadata.get("_date_evidence", {})
        if not details.get("target_meta_pub_date") or bounds["earliest"] < details["target_meta_pub_date"]:
            details.update(target_meta_pub_date=bounds["earliest"], target_meta_pub_date_ceiling=bounds["latest"],
                           target_meta_pub_date_precision=bounds["precision"], target_meta_pub_date_source="PMC_PUBLICATION",
                           target_meta_pub_date_raw=json.dumps(xml_dates), target_meta_year=metadata.get("year", ""),
                           target_meta_month=metadata.get("month", ""))
        reason = "earliest_pubmed_or_pmc_publication_boundary"
    if not details.get("target_meta_pub_date"):
        return False
    record = {"pmid": pmid, "decision": "accept", "reason": reason, "pubmed": pubmed,
              "xml_dates": xml_dates, "selected_date": details["target_meta_pub_date"],
              "precision": details.get("target_meta_pub_date_precision", ""),
              "ceiling": details.get("target_meta_pub_date_ceiling", "")}
    verifier.audit.record("target_date_check", **record)
    verifier.audit.save_source("target_dates", pmid, json.dumps(record))
    return True

def _quality_candidate(sections, details, profile, verifier):
    """Cross-check identity/dates before the label-blind scope decision."""
    pmid = sections.get("pmid", "")
    evidence = get_paper_details(pmid, include_references=False)
    mesh_terms = {str(term).lstrip("*").split("/")[0] for term in (evidence or {}).get("mesh_terms", [])}
    reason = ""
    if not evidence:
        reason = "candidate_pubmed_unavailable"
    elif "Animals" in mesh_terms and "Humans" not in mesh_terms:
        reason = "candidate_indexed_non_human_only"
    elif evidence.get("doi") and sections.get("doi") and evidence["doi"].lower() != sections["doi"].lower():
        reason = "candidate_doi_conflict"
    else:
        xml_title = re.sub(r"[^\w]", "", sections.get("title", "").lower())
        medline_title = re.sub(r"[^\w]", "", evidence.get("title", "").lower())
        if xml_title != medline_title:
            from difflib import SequenceMatcher
            if SequenceMatcher(None, xml_title, medline_title).ratio() < 0.92:
                reason = "candidate_title_conflict"
        pubmed_date = evidence.get("target_meta_pub_date", "")
        pubmed_end = evidence.get("target_meta_pub_date_ceiling", "")
        # Verify the SELECTED date, not some other print/online date in JATS.
        # Both sources must also establish availability before the target.
        bounds = _candidate_publication_bounds(sections)
        if not (bounds["earliest"] and pubmed_date and pubmed_end and
                bounds["earliest"] <= pubmed_end and bounds["latest"] >= pubmed_date):
            reason = reason or "candidate_publication_sources_conflict_or_missing"
        if not pubmed_end or pubmed_end > details.get("target_meta_pub_date", ""):
            reason = reason or "candidate_pubmed_date_not_certainly_before_target"
    verifier.audit.record("candidate_crosscheck", pmid=pmid, target_meta_pmid=details["pmid"],
                          decision="reject" if reason else "accept", reason=reason,
                          xml_dates=sections.get("_date_evidence", {}),
                          pubmed_date=evidence.get("target_meta_pub_date", "") if evidence else "",
                          pubmed_ceiling=evidence.get("target_meta_pub_date_ceiling", "") if evidence else "",
                          mesh_terms=evidence.get("mesh_terms", []) if evidence else [],
                          target_boundary=details.get("target_meta_pub_date", ""))
    if reason:
        return False
    return verifier.candidate(details, profile, sections)["decision"] == "accept"

def _collect_quality_nonrefs(meta_id, details, target_meta, profile, verifier, seen,
                            research_question, successful_refs, search_query,
                            timeout_seconds, batch_size, stop_at_minimum_nonrefs,
                            collection_report):
    target = max(MIN_NONREFS, NONREF_MULTIPLIER * successful_refs)
    goal = MIN_NONREFS if stop_at_minimum_nonrefs else target
    summary = {"target_pmid": details["pmid"], "positive_count": successful_refs,
               "requested_negatives": target, "minimum_negatives": MIN_NONREFS,
               "negative_multiplier": NONREF_MULTIPLIER, "pilot": stop_at_minimum_nonrefs,
               "queries": [], "candidates_tried": 0, "unusable_full_text": 0,
               "temporal_rejections": 0, "scope_rejections": 0, "unverified_after_goal": 0}
    tried = set()
    rows = []
    limited = False
    query = search_query
    reason = "search_exhausted"
    try:
        # Try one bounded, broader search only for reviews below the minimum.
        # Citation exclusion, dates and the full candidate verifier still apply.
        for query_number in range(2):
            if query_number:
                if len(rows) >= MIN_NONREFS:
                    break
                broader = verifier.query(profile, broaden=True)
                if not broader or broader == query:
                    break
                query = broader
            query_goal = MIN_NONREFS if query_number else goal
            record_cap = min(NONREF_SEARCH_MAX_RECORDS, NONREF_SEARCH_PAGE_SIZE) if query_number else NONREF_SEARCH_MAX_RECORDS
            query_report = {"query": _with_publication_ceiling(query, target_meta["target_meta_pub_date"]),
                            "pages": 0, "records_visited": 0, "status": "in_progress",
                            "record_cap": record_cap, "fallback": bool(query_number)}
            summary["queries"].append(query_report)
            for page in iter_similar_paper_pages(
                    query, seen | tried, target_meta["target_meta_pub_date"],
                    page_size=min(NONREF_SEARCH_PAGE_SIZE, MIN_NONREFS * 4) if stop_at_minimum_nonrefs else NONREF_SEARCH_PAGE_SIZE,
                    max_records=record_cap):
                query_report["pages"] += 1
                query_report["records_visited"] += page["returned"]
                query_report["total_results"] = page["total_results"]
                new_candidates = list(dict.fromkeys(p for p in page["pmids"] if p not in seen and p not in tried))
                tried.update(new_candidates)
                summary["candidates_tried"] += len(new_candidates)
                fetched = _fetch_sections_for_pmids(new_candidates, seen, timeout_seconds, batch_size) if new_candidates else {}
                summary["unusable_full_text"] += len(new_candidates) - len(fetched)
                def verify_candidate(item):
                    valid, _ = _candidate_is_temporally_valid(
                        item[1], target_boundary=target_meta["target_meta_pub_date"], cited=False)
                    if not valid:
                        return "temporal_rejection"
                    return "accept" if _quality_candidate(item[1], details, profile, verifier) else "scope_rejection"

                workers = 1 if stop_at_minimum_nonrefs else VERIFICATION_WORKERS
                checks = ordered_checks(fetched.items(), verify_candidate, workers)
                consumed = 0
                try:
                    for (candidate, sections), decision in checks:
                        consumed += 1
                        if decision == "temporal_rejection":
                            summary["temporal_rejections"] += 1
                        elif decision == "scope_rejection":
                            summary["scope_rejections"] += 1
                        else:
                            rows.append(sections_to_row(meta_id, target_meta, research_question, sections, 0))
                            seen.add(candidate)
                        if len(rows) >= query_goal:
                            break
                finally:
                    checks.close()
                summary["unverified_after_goal"] += len(fetched) - consumed
                print(f"  Progress: {len(rows)}/{target} verified non-refs; "
                      f"visited {query_report['records_visited']}/{page['total_results']} search records")
                if len(rows) >= query_goal:
                    reason = "fallback_minimum_met" if query_number else (
                        "pilot_minimum_met" if stop_at_minimum_nonrefs else "ratio_target_met"
                    )
                    query_report["status"] = reason
                    break
                if page["limited"]:
                    limited = True
                    query_report["status"] = "search_limit"
                elif page["exhausted"]:
                    query_report["status"] = "search_exhausted"
            if len(rows) >= query_goal:
                break
        if len(rows) < goal and limited and reason != "fallback_minimum_met":
            reason = "search_limit"
    except (CandidateSearchError, SourceRetrievalError):
        reason = "retrieval_error"
        if summary["queries"]:
            summary["queries"][-1]["status"] = reason
        raise
    finally:
        summary.update({"accepted_negatives": len(rows), "stop_reason": reason,
                        "negative_shortfall": max(0, target - len(rows)),
                        "minimum_met": len(rows) >= MIN_NONREFS,
                        "retained_positive_prevalence": successful_refs / (successful_refs + len(rows))})
        if collection_report is not None:
            collection_report.update(summary)
        if BUILD_AUDIT:
            BUILD_AUDIT.record("negative_collection", **summary)
    return rows

def process_meta_analysis(meta_id: int, pmid: str,
                          timeout_seconds: int = DEFAULT_TIMEOUT,
                          batch_size: int = BATCH_SIZE,
                          target_meta_cutoff: str = "",
                          cache=None,
                          details: Optional[Dict] = None,
                          verifier=None,
                          excluded_candidates=None,
                          stop_at_minimum_nonrefs: bool = False,
                          collection_report: Optional[Dict] = None) -> List[List]:
    if stop_at_minimum_nonrefs and not verifier:
        raise ValueError("Early stopping requires the quality verifier")
    print(f"\n{'='*80}\nProcessing Meta-Analysis {meta_id} (PMID: {pmid})\n{'='*80}")
    rows: List[List] = []

    details = details or get_paper_details(pmid)
    if not details:
        print(f"Could not retrieve details for PMID {pmid}")
        return rows

    if verifier and not _quality_target_dates(details, verifier, timeout_seconds):
        print("[SKIP] Target publication provenance is unresolved.")
        return rows

    title     = details["title"]
    ref_pmids = details["reference_pmids"]

    if target_meta_cutoff:
        target_date = details.get("target_meta_pub_date", "")
        if not target_date:
            print("[SKIP] Target meta-analysis has no parseable publication date.")
            return rows
        if target_date < target_meta_cutoff:
            print(f"[SKIP] Target meta-analysis date {target_date} is before cutoff {target_meta_cutoff}.")
            return rows

    target_meta = {
        "target_meta_pmid": details.get("pmid", ""),
        "target_meta_title": title,
        "target_meta_year": details.get("target_meta_year", ""),
        "target_meta_month": details.get("target_meta_month", ""),
        "target_meta_pub_date": details.get("target_meta_pub_date", ""),
        "target_meta_article_types": details.get("target_meta_article_types", ""),
    }
    target_ceiling = details.get("target_meta_pub_date_ceiling", "")
    target_floor = target_meta["target_meta_pub_date"]
    target_precision = details.get("target_meta_pub_date_precision", "")
    target_source = details.get("target_meta_pub_date_source", "")
    if not target_ceiling and target_meta["target_meta_pub_date"]:
        fallback_target_date = _parse_medline_date(
            target_meta["target_meta_pub_date"], source="normalized_target_date"
        )
        target_ceiling = fallback_target_date["ceiling"]
        target_precision = target_precision or fallback_target_date["precision"]
        target_source = target_source or fallback_target_date["source"]
    if not target_ceiling:
        print("[SKIP] Target meta-analysis has no precision-aware publication ceiling.")
        return rows
    if not target_floor:
        print("[SKIP] Target meta-analysis has no publication-date floor.")
        return rows

    print(f"Title: {title}")
    print(
        "Target meta-analysis publication date: "
        f"{target_meta['target_meta_pub_date']} "
        f"(precision={target_precision}, source={target_source}, "
        f"interval={target_floor}..{target_ceiling})"
    )
    print(f"Found {len(ref_pmids)} references")

    if len(ref_pmids) < MIN_REFS_TOTAL:
        print(f"[SKIP] Only {len(ref_pmids)} references (minimum {MIN_REFS_TOTAL})")
        return rows

    # ---- cheap OA pre-check: skip hopeless metas before Ollama or any fetch ----
    if _oa_index_loaded:
        oa_ref_count = sum(1 for r in ref_pmids if r in _oa_index)
        print(f"OA-available references (pre-fetch estimate): {oa_ref_count}")
        if oa_ref_count < MIN_USABLE_REFS:
            print(f"[SKIP] Only {oa_ref_count} OA references "
                  f"(need >= {MIN_USABLE_REFS}). Dropping before fetch/Ollama.")
            return rows

    # research question (no fallback)
    print("Generating research question...")
    profile = verifier.profile(details) if verifier else None
    research_question = (profile["question"] if profile else None) if verifier else generate_research_question(
        title, cache=cache, cache_key=f"{pmid}:research_question"
    )
    if not research_question:
        print("[SKIP] Research question generation or source-grounding verification failed. No fallback.")
        return rows
    print(f"Research Question: {research_question}")

    # ---- references (label 1): batched fetch ----
    seen: Set[str] = {pmid} | set(excluded_candidates or [])
    print(f"\nFetching references in batches (batch_size={batch_size})...")
    ref_results = _fetch_sections_for_pmids(ref_pmids, seen, timeout_seconds, batch_size)
    temp_ref_rows: List[List] = []
    rejected_reference_dates: Dict[str, int] = {}
    eligible_refs = []
    for ref_pmid, secs in ref_results.items():
        valid_date, date_reason = _candidate_is_temporally_valid(
            secs, target_boundary=target_floor, cited=True
        )
        if not valid_date:
            rejected_reference_dates[date_reason] = rejected_reference_dates.get(date_reason, 0) + 1
            print(f"  [SKIP REF] PMID {ref_pmid}: {date_reason}")
            continue
        eligible_refs.append((ref_pmid, secs))

    if rejected_reference_dates:
        print(f"Reference date rejections: {rejected_reference_dates}")
        print("[SKIP] Fetched citation dates are unresolved; dropping the target before candidate inference.")
        return rows
    if len(eligible_refs) < MIN_USABLE_REFS:
        print(f"[SKIP] Only {len(eligible_refs)} temporally usable references; need {MIN_USABLE_REFS}.")
        return rows

    def verify_item(item):
        return not verifier or _quality_candidate(item[1], details, profile, verifier)

    workers = VERIFICATION_WORKERS if verifier and not stop_at_minimum_nonrefs else 1
    for (ref_pmid, secs), accepted in ordered_checks(eligible_refs, verify_item, workers):
        if accepted:
            temp_ref_rows.append(sections_to_row(meta_id, target_meta, research_question, secs, 1))
            seen.add(ref_pmid)

    # Every bibliography PMID is excluded from negative retrieval, including
    # cited papers whose OA/full-text/date fetch failed. This makes it
    # impossible for any known citation to be emitted later with label 0.
    seen.update(ref_pmids)

    successful_refs = len(temp_ref_rows)
    print(f"Successfully retrieved {successful_refs} usable full-text references")
    if successful_refs < MIN_USABLE_REFS:
        print(f"[SKIP] Only {successful_refs} usable refs (need >= {MIN_USABLE_REFS}). "
              f"Dropping meta-analysis.")
        return rows

    # ---- non-references (label 0): batched fetch + broadening ----
    print("\nGenerating search query for similar papers...")
    search_query = verifier.query(profile) if verifier else generate_search_query(
        research_question, cache=cache, cache_key=f"{pmid}:search_query:0"
    )
    if not search_query:
        print("[SKIP] Could not generate search query (Ollama failed). No fallback.")
        return rows
    print(f"Search Query: {search_query}")

    if verifier:
        nonref_rows = _collect_quality_nonrefs(
            meta_id, details, target_meta, profile, verifier, seen, research_question,
            successful_refs, search_query, timeout_seconds, batch_size,
            stop_at_minimum_nonrefs, collection_report)
        if len(nonref_rows) < MIN_NONREFS:
            print(f"[SKIP] Only {len(nonref_rows)} verified non-refs (need >= {MIN_NONREFS}).")
            return rows
        rows.extend(temp_ref_rows)
        rows.extend(nonref_rows)
        print(f"Total papers committed for Meta-Analysis {meta_id}: {len(rows)} "
              f"({successful_refs} refs + {len(nonref_rows)} non-refs)")
        return rows

    target_non_refs       = NONREF_MULTIPLIER * successful_refs
    min_non_refs_required = MIN_NONREFS if verifier else target_non_refs * NONREF_ACCEPT_FRACTION
    print(f"\nTargeting {target_non_refs} non-reference papers "
          f"(accept at >= {min_non_refs_required:.0f})...")

    tried: Set[str] = set()
    temp_nonref_rows: List[List] = []
    non_refs_retrieved = 0
    total_attempts     = 0
    current_query      = search_query
    broaden_attempts   = 0
    max_broaden        = 3

    while non_refs_retrieved < target_non_refs and total_attempts < target_non_refs * 20:
        needed = target_non_refs - non_refs_retrieved
        candidates = search_similar_papers(
            current_query,
            seen | tried,
            max_results=min(needed * 4, MIN_NONREFS * 4) if stop_at_minimum_nonrefs else needed * 4,
            publication_ceiling=target_floor,
        )
        print(f"  Found {len(candidates)} candidate papers")

        if not candidates:
            broaden_attempts += 1
            if broaden_attempts > max_broaden:
                print(f"  Reached max broaden attempts ({max_broaden}); stopping.")
                break
            print(f"  Broadening query (attempt {broaden_attempts}/{max_broaden})...")
            if verifier and broaden_attempts > 1:
                break
            new_query = verifier.query(profile, broaden=True) if verifier else generate_search_query(
                research_question, broaden=True, previous_query=current_query,
                cache=cache, cache_key=f"{pmid}:search_query:{broaden_attempts}",
            )
            if not new_query or new_query == current_query:
                print("  Could not generate a broader query; stopping.")
                break
            current_query = new_query
            print(f"  New broader query: {current_query}")
            continue

        new_cands = [p for p in candidates if p not in tried and p not in seen]
        tried.update(new_cands)
        total_attempts += len(new_cands)

        batch_results = _fetch_sections_for_pmids(new_cands, seen, timeout_seconds, batch_size)
        def eligible_candidates():
            for cand_pmid, secs in batch_results.items():
                valid_date, date_reason = _candidate_is_temporally_valid(
                    secs, target_boundary=target_floor, cited=False
                )
                if not valid_date:
                    print(f"  [SKIP NON-REF] PMID {cand_pmid}: {date_reason}")
                    continue
                yield cand_pmid, secs

        checks = ordered_checks(eligible_candidates(), verify_item, workers)
        try:
            for (cand_pmid, secs), accepted in checks:
                if accepted:
                    temp_nonref_rows.append(sections_to_row(meta_id, target_meta, research_question, secs, 0))
                    seen.add(cand_pmid)
                    non_refs_retrieved += 1
                if (non_refs_retrieved >= target_non_refs or
                        (stop_at_minimum_nonrefs and non_refs_retrieved >= min_non_refs_required)):
                    break
        finally:
            checks.close()

        print(f"  Progress: {non_refs_retrieved}/{target_non_refs} non-refs collected")
        if verifier and non_refs_retrieved >= min_non_refs_required:
            break

    print(f"\nSuccessfully retrieved {non_refs_retrieved}/{target_non_refs} non-reference papers")
    if non_refs_retrieved < min_non_refs_required:
        required_pct = int(NONREF_ACCEPT_FRACTION * 100)
        print(f"[SKIP] Only {non_refs_retrieved}/{target_non_refs} non-refs "
              f"(need >= {required_pct}% = {min_non_refs_required:.0f}). Dropping meta-analysis.")
        return rows

    rows.extend(temp_ref_rows)
    rows.extend(temp_nonref_rows)
    print(f"Total papers committed for Meta-Analysis {meta_id}: {len(rows)} "
          f"({successful_refs} refs + {non_refs_retrieved} non-refs)")
    return rows


# ------------------------------------------------------------------ main

def main(num_meta_analyses: int = 1000,
         output_file: str = "cardiology_meta_datasetFINAL.csv",
         start_from_meta_id: int = 1,
         timeout_seconds: int = DEFAULT_TIMEOUT,
         batch_size: int = BATCH_SIZE,
         oa_file_list: str = OA_FILE_LIST_CSV,
         auto_download: bool = False,
         allow_slow: bool = False,
         target_meta_cutoff: str = "",
         topic_queries: Optional[List[str]] = None):

    global _rl
    _rl = _make_rate_limiter()

    print("=" * 80)
    print("Cardiology MACE Full-Text Dataset Builder  [batched + OA-prefiltered]")
    print("=" * 80)
    print(f"NCBI API key: {'SET' if Entrez.api_key else 'NOT SET (slower rate limit)'}")
    load_oa_index(csv_path=oa_file_list, auto_download=auto_download)
    if not _oa_index_loaded:
        if not allow_slow:
            print("\n[ABORT] No OA index loaded. Download the OA file list (see above) "
                  "and re-run,\n        or pass --allow-slow to use the slow elink path "
                  "anyway. Exiting.")
            return
        print("[warn] Proceeding on the SLOW elink path (--allow-slow given).")
        _load_pmc_cache()

    print(f"Meta-analyses to process : {num_meta_analyses}")
    print(f"Starting from meta-ID    : {start_from_meta_id}")
    print(f"Timeout per request      : {timeout_seconds}s")
    print(f"Batch size               : {batch_size}")
    print(f"Output file              : {output_file}")
    print()

    meta_pmids = search_meta_analyses(max_results=num_meta_analyses, topic_queries=topic_queries)
    if not meta_pmids:
        print("No meta-analysis papers found. Exiting.")
        return

    file_exists  = os.path.exists(output_file)
    total_papers = successful_meta = skipped_meta = 0

    try:
        for meta_id, pmid in enumerate(meta_pmids, 1):
            if meta_id < start_from_meta_id:
                print(f"\n[SKIP] Skipping Meta-Analysis {meta_id} "
                      f"(starting from {start_from_meta_id})")
                continue
            try:
                rows = process_meta_analysis(
                    meta_id,
                    pmid,
                    timeout_seconds=timeout_seconds,
                    batch_size=batch_size,
                    target_meta_cutoff=target_meta_cutoff,
                )
                if rows:
                    mode = "a" if file_exists else "w"
                    with open(output_file, mode, newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(CSV_HEADER)
                            file_exists = True
                        writer.writerows(rows)
                    total_papers   += len(rows)
                    successful_meta += 1
                    print(f"\n[OK] Saved {len(rows)} papers from "
                          f"Meta-Analysis {meta_id} -> {output_file}")
                else:
                    skipped_meta += 1
                    print(f"\n[X] Skipped Meta-Analysis {meta_id} -- did not pass gates")
            except Exception as e:
                skipped_meta += 1
                print(f"Error processing meta-analysis {meta_id}: {e}")
                continue
    finally:
        if not _oa_index_loaded:
            _save_pmc_cache()

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total meta-analyses found : {len(meta_pmids)}")
    print(f"Successfully processed    : {successful_meta}")
    print(f"Skipped                   : {skipped_meta}")
    print(f"Total papers in dataset   : {total_papers}")
    print(f"Output saved to           : {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build a MACE meta-analysis full-text (sectioned) labeled dataset")
    parser.add_argument("-n", "--num-papers", type=int, default=5000,
                        help="Number of target meta-analysis/systematic-review papers to retrieve (default: 5000)")
    parser.add_argument("-o", "--output", type=str, default="cardiology_meta_datasetFINAL.csv",
                        help="Output CSV file path")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete existing output CSV before writing")
    parser.add_argument("-s", "--start-from", type=int, default=1,
                        help="Start from this meta-analysis ID (default: 1)")
    parser.add_argument("-t", "--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"Timeout (s) per HTTP request (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("-b", "--batch-size", type=int, default=BATCH_SIZE,
                        help=f"PMC IDs per efetch call (default: {BATCH_SIZE})")
    parser.add_argument("--oa-file-list", type=str, default=OA_FILE_LIST_CSV,
                        help=f"Path to the PMC OA file list CSV (default: {OA_FILE_LIST_CSV})")
    parser.add_argument("--download", action="store_true",
                        help="Auto-download the OA file list if missing (off by default)")
    parser.add_argument("--allow-slow", action="store_true",
                        help="If no OA index, fall back to the slow elink path instead of aborting")
    parser.add_argument("--email", type=str, help="Your email for NCBI Entrez")
    parser.add_argument("--api-key", type=str, help="NCBI API key for higher rate limits")
    parser.add_argument("--target-meta-cutoff", type=str, default="2024-01-01",
                        help="Skip target meta-analysis/systematic-review papers before this publication date")
    parser.add_argument("--topic-query", type=str, default=None,
                        help="Override the default MACE PubMed target-meta query with one query string")
    parser.add_argument("--topic-query-file", type=str, default=None,
                        help="Optional file containing one PubMed target-meta query per line")
    parser.add_argument("--prepare-dat-exp", action="store_true",
                        help="After retrieval, create train/validation/test split CSVs")
    parser.add_argument("--dat-exp-out-dir", type=str, default="data/dat_exp_splits",
                        help="Output directory for prepared split CSVs")
    parser.add_argument("--dat-exp-cutoff", type=str, default="2024-01-01",
                        help="Keep only target meta-analysis/systematic-review papers on or after this date")
    parser.add_argument("--group-col", type=str, default="meta_id",
                        help="Group column used to prevent train/validation/test leakage")
    parser.add_argument("--val-frac", type=float, default=0.15,
                        help="Validation fraction over target meta-analysis groups")
    parser.add_argument("--test-frac", type=float, default=0.15,
                        help="Test fraction over target meta-analysis groups")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Random seed for grouped train/validation/test split")
    args = parser.parse_args()

    if args.overwrite and os.path.exists(args.output):
        print(f"[overwrite] Removing existing output file: {args.output}")
        os.remove(args.output)

    if args.email:
        Entrez.email = args.email
    if args.api_key:
        Entrez.api_key = args.api_key

    topic_queries = []
    if args.topic_query:
        topic_queries.append(args.topic_query)
    if args.topic_query_file:
        topic_queries.extend(_read_topic_query_file(args.topic_query_file))
    if not topic_queries:
        topic_queries = None

    main(num_meta_analyses=args.num_papers,
         output_file=args.output,
         start_from_meta_id=args.start_from,
         timeout_seconds=args.timeout,
         batch_size=args.batch_size,
         oa_file_list=args.oa_file_list,
         auto_download=args.download,
         allow_slow=args.allow_slow,
         target_meta_cutoff=args.target_meta_cutoff,
         topic_queries=topic_queries)

    if args.prepare_dat_exp:
        if not os.path.exists(args.output):
            raise SystemExit(
                f"[prepare-dat-exp] Retrieval output does not exist: {args.output}. "
                "Dataset preparation was not run."
            )

        from pathlib import Path
        from . import prepare_dataset

        report = prepare_dataset(
            input_csv=Path(args.output),
            out_dir=Path(args.dat_exp_out_dir),
            cutoff=args.dat_exp_cutoff,
            group_col=args.group_col,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            seed=args.split_seed,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
