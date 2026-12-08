"""Generate the local OA lookup using PMC cross-references and ESearch.

The cross-reference file alone does not establish OA eligibility. Every batch
is intersected with PMC's Open Access search filter before it is retained.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import pickle
import sqlite3
import tempfile
import time
from pathlib import Path
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET

import requests

IDS_URL = "https://ftp.ncbi.nlm.nih.gov/pub/pmc/PMC-ids.csv.gz"
SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
OA_FILTER = "open access[filter] NOT pmc embargo[filter]"
PUBMED_OA_FILTER = "pubmed pmc open access[filter]"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH_SIZE = 500  # safely below ESearch's 10,000-result ceiling


def make_session() -> requests.Session:
    # Handle retries around the complete request, including status validation
    # and interrupted response bodies, rather than only inside the adapter.
    return requests.Session()


def _retry_disconnections(operation, delay: float = 10):
    """Retry transient HTTP/transfer failures until recovery or Ctrl+C."""
    while True:
        try:
            return operation()
        except requests.HTTPError as exc:
            response = exc.response
            status = response.status_code if response is not None else None
            if status not in {408, 425, 429} and not (status is not None and 500 <= status < 600):
                raise
            wait = delay
            retry_after = response.headers.get("Retry-After", "").strip()
            if retry_after:
                try:
                    seconds = float(retry_after) if retry_after.isdigit() else parsedate_to_datetime(retry_after).timestamp() - time.time()
                    if 0 <= seconds < float("inf"):
                        wait = max(delay, seconds)
                except (ValueError, TypeError, OverflowError):
                    pass
            response.close()
            print(f"[oa-index] NCBI returned HTTP {status}; retrying the same request "
                  f"in {wait:g}s. Ctrl+C to stop.", flush=True)
            time.sleep(wait)
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ContentDecodingError) as exc:
            if isinstance(exc, requests.exceptions.SSLError):
                raise
            print(f"[oa-index] Connection interrupted ({type(exc).__name__}); "
                  f"retrying the same request in {delay:g}s. Ctrl+C to stop.", flush=True)
            time.sleep(delay)


def _post(session, url, params):
    def request():
        response = session.post(url, data=params, timeout=(15, 120))
        response.raise_for_status()
        return response
    return _retry_disconnections(request, getattr(session, "_meta_screening_retry_delay", 10))


def download_ids(session: requests.Session, path: Path) -> None:
    """Publish only a fully transferred gzip; incomplete transfers are retried next run."""
    if path.exists():
        print(f"[oa-index] Reusing cached cross-reference download: {path}", flush=True)
        return
    print("[oa-index] Downloading NCBI PMC cross-references (large gzip file)...", flush=True)
    temporary = path.with_suffix(".part")
    def transfer():
        with session.get(IDS_URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            # Start this temporary file again after an interrupted stream.
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
    try:
        _retry_disconnections(transfer, getattr(session, "_meta_screening_retry_delay", 10))
        with temporary.open("rb") as handle:
            if handle.read(2) != b"\x1f\x8b":
                raise ValueError("PMC cross-reference download is not gzip data")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class SearchUnavailable(ValueError):
    """The PMC search backend exhausted its transient retries."""


def _search_identifiers(session: requests.Session, ids: list[str], *, db: str, oa_filter: str) -> set[str]:
    params = {
        "db": db, "retmode": "json", "retmax": len(ids),
        "term": "(" + " OR ".join(f"{value}[uid]" for value in ids) + ") AND " + oa_filter,
        "tool": "meta-analysis-screen",
    }
    if os.environ.get("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    for attempt in range(5):
        response = _post(session, SEARCH_URL, params)
        response.raise_for_status()
        payload = response.json()
        result = payload.get("esearchresult", {})
        error = str(payload.get("error") or result.get("ERROR") or result.get("error") or "").lower()
        transient = any(message in error for message in (
            "search backend failed", "cannot connect to solr",
            "search is temporarily unavailable", "api rate limit exceeded",
        ))
        if not transient:
            break
        if attempt == 4:
            raise SearchUnavailable(
                "NCBI search backend is temporarily unavailable after 5 attempts. "
                "No progress was lost; rerun the same command later to resume."
            )
        delay = 2 ** (attempt + 1)
        print(f"[oa-index] NCBI search temporarily unavailable; retrying in {delay}s "
              f"(attempt {attempt + 2}/5)...", flush=True)
        time.sleep(delay)
    result = payload.get("esearchresult", {})
    errors = result.get("errorlist") or {}
    # ESearch may include an ErrorList object containing only empty lists.
    # Its presence alone does not mean the query failed. Missing individual
    # UIDs are also valid exclusions (e.g. withdrawn cross-reference entries),
    # but an unrecognized OA filter must never be silently ignored.
    unexpected = {}
    for name, values in errors.items():
        if not values:
            continue
        terms = values if isinstance(values, list) else [values]
        if name.lower() == "phrasesnotfound" and all(
            str(term).strip().removesuffix("[uid]").strip().strip('"') in ids
            for term in terms
        ):
            continue
        unexpected[name] = values
    problem = payload.get("error") or result.get("ERROR") or result.get("error") or unexpected
    if problem or "count" not in result or "idlist" not in result:
        detail = json.dumps(problem or {"response_keys": list(payload), "result_keys": list(result)})
        for name in ("NCBI_API_KEY", "NCBI_EMAIL", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            secret = os.environ.get(name)
            if secret:
                detail = detail.replace(secret, "[redacted]")
        raise ValueError(f"NCBI ESearch rejected the batch: {detail[:500]}; batch was not saved")
    found = set(map(str, result["idlist"]))
    if len(found) != int(result["count"]) or not found.issubset(ids):
        raise ValueError("Truncated or unexpected ESearch result; batch was not saved")
    return found



def _search_oa_ids(session: requests.Session, ids: list[str]) -> set[str]:
    return _search_identifiers(session, ids, db="pmc", oa_filter=OA_FILTER)


def _search_oa_pmids(session: requests.Session, ids: list[str]) -> set[str]:
    return _search_identifiers(session, ids, db="pubmed", oa_filter=PUBMED_OA_FILTER)


def _parse_oa_metadata(text: str, requested: set[str], on_skip=None) -> set[str]:
    """Read NCBI's explicit OA/embargo flags, never infer OA from full-text availability."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("OA metadata lookup failed: invalid EFetch XML; batch was not saved") from exc
    def skip(pmcid, reason):
        if on_skip is None:
            raise ValueError(f"OA metadata lookup failed: {reason}; batch was not saved")
        on_skip(pmcid, reason)

    seen, eligible, rejected = set(), set(), set()
    for article in root.iter("article"):
        meta = article.find("./front/article-meta")
        if meta is None:
            continue
        identifiers = {
            (node.text or "").strip().removeprefix("PMC")
            for node in meta.findall("article-id")
            if node.get("pub-id-type") in {"pmcid", "pmcaid", "pmc"}
        }
        matches = identifiers & requested
        if len(matches) != 1:
            if on_skip is None:
                raise ValueError("OA metadata lookup failed: unexpected article identifier; batch was not saved")
            continue
        pmcid = matches.pop()
        if pmcid in seen:
            rejected.add(pmcid)
            eligible.discard(pmcid)
            skip(pmcid, "duplicate article/version")
            continue
        seen.add(pmcid)
        flags = {}
        for field in meta.findall("./custom-meta-group/custom-meta"):
            name = field.findtext("meta-name", "").strip()
            if name not in {"pmc-prop-open-access", "pmc-status-embargo"}:
                continue  # Other repeated custom metadata is unrelated to OA.
            value = field.findtext("meta-value", "").strip().lower()
            value = {"true": "yes", "1": "yes", "false": "no", "0": "no"}.get(value, value)
            if name in flags and flags[name] != value:
                rejected.add(pmcid)
                skip(pmcid, "conflicting OA/embargo flags")
            flags[name] = value
        if pmcid in rejected:
            continue
        oa = flags.get("pmc-prop-open-access")
        embargo = flags.get("pmc-status-embargo")
        positive, negative = {"yes", "true", "1"}, {"no", "false", "0"}
        if oa not in positive | negative or embargo not in positive | negative:
            skip(pmcid, "explicit OA/embargo flags missing or unrecognized")
            continue
        if oa in positive and embargo in negative:
            eligible.add(pmcid)
    for pmcid in sorted(requested - seen):
        skip(pmcid, "incomplete EFetch response: record missing")
    return eligible


def _fetch_oa_ids(session: requests.Session, ids: list[str]) -> set[str]:
    def record_skip(pmcid, reason):
        if not hasattr(session, "_meta_screening_oa_skips"):
            session._meta_screening_oa_skips = []
        session._meta_screening_oa_skips.append(("PMC" + pmcid, reason))
        print(f"[oa-index] Skipping PMC{pmcid}: {reason}; continuing.", flush=True)

    def fetch_chunk(chunk):
        # Rate-limit every request, including requests used to isolate bad IDs.
        time.sleep(getattr(session, "_meta_screening_request_interval", 0.4))
        params = {"db": "pmc", "id": ",".join(chunk), "retmode": "xml", "rettype": "full",
                  "tool": "meta-analysis-screen"}
        for env, key in (("NCBI_EMAIL", "email"), ("NCBI_API_KEY", "api_key")):
            if os.environ.get(env):
                params[key] = os.environ[env]
        try:
            response = _post(session, FETCH_URL, params)
        except requests.HTTPError as exc:
            response = exc.response
            status = response.status_code if response is not None else None
            if status not in {400, 413, 414}:
                raise
            # A global credential error must not turn every article into an
            # apparent record-level failure. Never print the response body.
            message = response.text.lower()
            response.close()
            if "api key invalid" in message or "invalid api key" in message or "api_key is invalid" in message:
                raise ValueError("NCBI rejected NCBI_API_KEY. Update it with meta-screening init; checkpoint preserved.") from None
            if len(chunk) > 1:
                print(f"[oa-index] HTTP {status} for {len(chunk)} articles; splitting the request to isolate rejected records.", flush=True)
                midpoint = len(chunk) // 2
                return fetch_chunk(chunk[:midpoint]) | fetch_chunk(chunk[midpoint:])
            record_skip(chunk[0], f"EFetch rejected this individual record (HTTP {status})")
            return set()
        return _parse_oa_metadata(getattr(response, "text", ""), set(chunk), on_skip=record_skip)

    found = set()
    fetch_batch_size = getattr(session, "_meta_screening_fetch_batch_size", 100)
    for start in range(0, len(ids), fetch_batch_size):
        found.update(fetch_chunk(ids[start:start + fetch_batch_size]))
    return found


def oa_ids(session: requests.Session, ids: list[str]) -> set[str]:
    if not getattr(session, "_meta_screening_use_efetch", False):
        try:
            return _search_oa_ids(session, ids)
        except SearchUnavailable:
            print("[oa-index] PMC search failed; switching to EFetch's explicit OA/embargo metadata flags.", flush=True)
            session._meta_screening_use_efetch = True
    return _fetch_oa_ids(session, ids)

def _write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            write(handle)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _has_valid_index(output_dir: Path) -> bool:
    """Recognize a usable local index so ordinary setup is repeatable."""
    cache = output_dir / "oa_pmid_to_pmcid.pkl"
    if cache.is_file():
        try:
            with cache.open("rb") as handle:
                mapping = pickle.load(handle)
            if isinstance(mapping, dict) and mapping and all(
                isinstance(k, str) and k.isdigit() and isinstance(v, str) and v.isdigit()
                for k, v in mapping.items()
            ):
                return True
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            pass
    csv_path = output_dir / "oa_file_list.csv"
    if csv_path.is_file():
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                header = [value.strip().lower() for value in next(reader, [])]
                pmid_i = next((i for i, value in enumerate(header) if "pmid" in value), None)
                pmcid_i = next((i for i, value in enumerate(header)
                                if "pmcid" in value or "accession" in value), None)
                if pmid_i is None or pmcid_i is None:
                    return False
                count = 0
                for row in reader:
                    if len(row) <= max(pmid_i, pmcid_i):
                        return False
                    pmid, pmcid = row[pmid_i].strip(), row[pmcid_i].strip().removeprefix("PMC")
                    if not pmid:
                        continue
                    if not pmid.isdigit() or not pmcid.isdigit():
                        return False
                    count += 1
                return count > 0
        except (OSError, UnicodeError, csv.Error):
            pass
    return False


def relocate_legacy_index(source: Path, destination: Path) -> bool:
    """Relocate generated lookup files only after every copy is verified."""
    import shutil
    source, destination = source.resolve(), destination.resolve()
    if source == destination or not _has_valid_index(source):
        return False
    names = ("oa_file_list.csv", "oa_pmid_to_pmcid.pkl", "oa_index_source.json", "oa_index_skipped.csv")
    def checksum(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    originals = {name: checksum(source / name) for name in names if (source / name).is_file()}
    destination.mkdir(parents=True, exist_ok=True)
    # Refuse conflicts before copying or removing anything.
    for name, digest in originals.items():
        target = destination / name
        if target.exists() and (not target.is_file() or checksum(target) != digest):
            raise ValueError(f"OA relocation conflicts with {target}; preserve both indexes and choose the intended one")
    for name, digest in originals.items():
        target = destination / name
        if not target.exists():
            temporary = target.with_name(target.name + ".tmp")
            shutil.copyfile(source / name, temporary)
            if checksum(temporary) != digest:
                raise ValueError("OA relocation checksum mismatch; source files were preserved")
            temporary.replace(target)
    if not _has_valid_index(destination):
        raise ValueError("Relocated OA index did not validate; source files were preserved")
    if any(checksum(source / name) != digest or checksum(destination / name) != digest
           for name, digest in originals.items()):
        raise ValueError("OA index changed during relocation; source files were preserved")
    for name in originals:
        (source / name).unlink()
    print(f"[oa-index] Relocated and checksum-verified existing lookup files to {destination}")
    return True


def generate_index(output_dir: Path, work_dir: Path, *, force: bool = False,
                   max_batches: int | None = None, retry_delay: float = 10,
                   fetch_batch_size: int = 100, oa_source: str = "auto") -> bool:
    """Return False when deliberately paused; never publish a partial lookup.

    Checkpoints are tied to an immutable downloaded cross-reference snapshot.
    Reusing work_dir resumes that snapshot; a fresh work_dir starts a refresh.
    """
    if oa_source not in {"auto", "pubmed"}:
        raise ValueError("OA source must be auto or pubmed")
    if not 0 < retry_delay < float("inf"):
        raise ValueError("Retry delay must be a finite positive number")
    if not isinstance(fetch_batch_size, int) or not 1 <= fetch_batch_size <= 500:
        raise ValueError("Fetch batch size must be between 1 and 500")
    output_dir = output_dir.expanduser().resolve()
    work_dir = work_dir.expanduser().resolve()
    if not force and output_dir == Path("data/oa").resolve() and not _has_valid_index(output_dir):
        relocate_legacy_index(Path.cwd(), output_dir)
    outputs = [output_dir / name for name in
               ("oa_file_list.csv", "oa_pmid_to_pmcid.pkl", "oa_index_source.json", "oa_index_skipped.csv")]
    if not force and _has_valid_index(output_dir):
        print(f"[oa-index] Reusing valid local index in {output_dir}")
        return True
    if any(path.is_dir() for path in outputs):
        raise ValueError("An index output path is a directory; choose another --output-dir.")
    if force:
        print(f"[oa-index] Regenerating index outputs in {output_dir}", flush=True)
    elif any(path.exists() for path in outputs[:2]):
        print(f"[oa-index] Existing index is invalid; rebuilding in {output_dir}", flush=True)
    else:
        print(f"[oa-index] No local OA CSV or cache found in {output_dir}; generating them.", flush=True)
    print("[oa-index] Index outputs are created only after all OA checks succeed.", flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    with make_session() as session:
        session._meta_screening_retry_delay = retry_delay
        session._meta_screening_fetch_batch_size = fetch_batch_size
        # NCBI allows 10 requests/sec with a key, 3 without; leave headroom.
        session._meta_screening_request_interval = 0.12 if os.environ.get("NCBI_API_KEY") else 0.4
        print(f"[oa-index] EFetch batch size: {fetch_batch_size}; minimum request pause: "
              f"{session._meta_screening_request_interval:g}s", flush=True)
        archive = work_dir / "PMC-ids.csv.gz"
        download_ids(session, archive)
        digest = hashlib.sha256()
        with archive.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        fingerprint = digest.hexdigest()
        with sqlite3.connect(work_dir / "progress.sqlite") as db:
            db.execute("CREATE TABLE IF NOT EXISTS skipped (identifier TEXT PRIMARY KEY, reason TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS mappings (pmid TEXT PRIMARY KEY, pmcid TEXT NOT NULL)")
            state = dict(db.execute("SELECT key, value FROM state"))
            if state and state.get("sha256") != fingerprint:
                raise ValueError("Cross-reference file changed. Use a fresh --work-dir.")
            db.execute("INSERT OR IGNORE INTO state VALUES ('sha256', ?)", (fingerprint,))
            db.execute("INSERT OR IGNORE INTO state VALUES ('started_at_utc', ?)",
                       (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
            db.commit()
            offset = int(state.get("offset", 0))
            if offset:
                print(f"[oa-index] Resuming after cross-reference row {offset:,}", flush=True)
            else:
                print("[oa-index] Starting OA checks at cross-reference row 0.", flush=True)
            if oa_source == "pubmed":
                print("[oa-index] Using PubMed's PMC Open Access filter (ID lists only; no article XML).", flush=True)
            elif state.get("used_metadata_fallback") == "yes":
                session._meta_screening_use_efetch = True
                print("[oa-index] Continuing with EFetch OA/embargo metadata verification.", flush=True)
            batches = 0
            last_request = 0.0

            def commit_batch(batch, row_number):
                nonlocal batches, last_request
                # EFetch rate-limits each request itself, including split requests.
                if oa_source == "pubmed" or not getattr(session, "_meta_screening_use_efetch", False):
                    time.sleep(max(0.0, session._meta_screening_request_interval - (time.monotonic() - last_request)))
                last_request = time.monotonic()
                session._meta_screening_oa_skips = []
                if oa_source == "pubmed":
                    eligible_pmids = _search_oa_pmids(session, sorted({pmid for pmid, _ in batch}))
                    found = {pmcid for pmid, pmcid in batch if pmid in eligible_pmids}
                else:
                    found = oa_ids(session, sorted({pmcid for _, pmcid in batch}))
                with db:
                    db.executemany("INSERT OR REPLACE INTO skipped VALUES (?, ?)", session._meta_screening_oa_skips)
                    if oa_source == "pubmed":
                        db.execute("INSERT OR REPLACE INTO state VALUES ('used_pubmed_filter', 'yes')")
                    if getattr(session, "_meta_screening_use_efetch", False):
                        db.execute("INSERT OR REPLACE INTO state VALUES ('used_metadata_fallback', 'yes')")
                    for pmid, pmcid in batch:
                        if pmcid not in found or (oa_source == "pubmed" and pmid not in eligible_pmids):
                            continue
                        # Persist the exclusion so later batches/resumes cannot
                        # reinsert an earlier mapping for this ambiguous PMID.
                        rejected_id = "PMID:" + pmid
                        if db.execute("SELECT 1 FROM skipped WHERE identifier=?", (rejected_id,)).fetchone():
                            continue
                        previous = db.execute("SELECT pmcid FROM mappings WHERE pmid=?", (pmid,)).fetchone()
                        if previous and previous[0] != pmcid:
                            reason = (f"ambiguous PMID-to-PMCID mapping: PMC{previous[0]} and PMC{pmcid}; "
                                      "all mappings for this PMID excluded")
                            db.execute("DELETE FROM mappings WHERE pmid=?", (pmid,))
                            db.execute("INSERT OR REPLACE INTO skipped VALUES (?, ?)", (rejected_id, reason))
                            print(f"[oa-index] Skipping PMID {pmid}: {reason}; continuing.", flush=True)
                            continue
                        db.execute("INSERT OR IGNORE INTO mappings VALUES (?, ?)", (pmid, pmcid))
                    db.execute("INSERT OR REPLACE INTO state VALUES ('offset', ?)", (str(row_number),))
                batches += 1
                print(f"[oa-index] Checked through cross-reference row {row_number:,}", flush=True)

            batch = []
            row_number = 0
            with gzip.open(archive, "rt", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not {"PMID", "PMCID"}.issubset(reader.fieldnames or []):
                    raise ValueError("PMC cross-reference CSV is missing PMID/PMCID columns")
                for row_number, row in enumerate(reader, 1):
                    if row_number <= offset:
                        continue
                    pmid = (row.get("PMID") or "").strip()
                    pmcid = (row.get("PMCID") or "").strip().removeprefix("PMC")
                    if not pmid:
                        continue  # no PubMed record to resolve
                    if not pmid.isdigit() or not pmcid.isdigit():
                        raise ValueError(f"Malformed identifier at cross-reference row {row_number}")
                    batch.append((pmid, pmcid))
                    if len(batch) == BATCH_SIZE:
                        commit_batch(batch, row_number)
                        batch = []
                        if max_batches is not None and batches >= max_batches:
                            print("[oa-index] Paused with checkpoint saved; no final index published.")
                            return False
            if batch:
                commit_batch(batch, row_number)
            mapping = dict(db.execute("SELECT pmid, pmcid FROM mappings ORDER BY CAST(pmid AS INTEGER)"))
            if not mapping:
                raise ValueError("No OA mappings found; refusing to publish an empty index")
            # Only after gzip EOF/CRC validation and all batches have succeeded.
            import io
            def write_csv(handle):
                wrapper = io.TextIOWrapper(handle, encoding="utf-8", newline="", write_through=True)
                try:
                    writer = csv.writer(wrapper)
                    writer.writerow(["PMID", "PMCID"])
                    writer.writerows((pmid, "PMC" + pmcid) for pmid, pmcid in mapping.items())
                    wrapper.flush()
                finally:
                    wrapper.detach()
            _write_atomic(outputs[0], write_csv)
            _write_atomic(outputs[1], lambda handle: pickle.dump(mapping, handle, protocol=pickle.HIGHEST_PROTOCOL))
            provenance = {
                "cross_reference_url": IDS_URL, "cross_reference_sha256": fingerprint,
                "oa_search_url": SEARCH_URL, "oa_filter": OA_FILTER,
                "pubmed_oa_filter": PUBMED_OA_FILTER,
                "used_pubmed_filter": db.execute("SELECT value FROM state WHERE key='used_pubmed_filter'").fetchone() is not None,
                "oa_metadata_fallback_url": FETCH_URL,
                "used_metadata_fallback": db.execute("SELECT value FROM state WHERE key='used_metadata_fallback'").fetchone() is not None,
                "cross_reference_rows": row_number, "mappings": len(mapping),
                "skipped_unverified_records": db.execute("SELECT COUNT(*) FROM skipped").fetchone()[0],
                "ambiguous_pmids_excluded": db.execute("SELECT COUNT(*) FROM skipped WHERE identifier LIKE 'PMID:%'").fetchone()[0],
                "skipped_records_file": "oa_index_skipped.csv",
                "started_at_utc": db.execute("SELECT value FROM state WHERE key='started_at_utc'").fetchone()[0],
                "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": "OA membership checked over the harvest duration; not a transactional NCBI snapshot.",
            }
            _write_atomic(outputs[2], lambda handle: handle.write((json.dumps(provenance, indent=2) + "\n").encode()))
            def write_skips(handle):
                wrapper = io.TextIOWrapper(handle, encoding="utf-8", newline="", write_through=True)
                try:
                    writer = csv.writer(wrapper)
                    writer.writerow(["identifier", "reason"])
                    writer.writerows(db.execute("SELECT identifier, reason FROM skipped ORDER BY identifier"))
                    wrapper.flush()
                finally:
                    wrapper.detach()
            _write_atomic(outputs[3], write_skips)
            print(f"[oa-index] Wrote {len(mapping):,} OA mappings to {output_dir}")
            return True
