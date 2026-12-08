from __future__ import annotations

import csv
import gzip
import json
import pickle
from pathlib import Path

import pytest

from meta_screening import oa_index


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class Session:
    def __init__(self):
        self.queries = []
        self.fail = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def post(self, url, data, timeout):
        self.queries.append(data)
        if self.fail:
            raise RuntimeError("offline")
        # Only two of the four fixture articles are OA.
        ids = [value for value in ("11", "33") if f"{value}[uid]" in data["term"]]
        return Response({"esearchresult": {"count": str(len(ids)), "idlist": ids}})


def fixture_archive(work):
    work.mkdir()
    with gzip.open(work / "PMC-ids.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["PMID", "PMCID"])
        writer.writerows([("101", "PMC11"), ("202", "PMC22"),
                          ("303", "PMC33"), ("404", "PMC44"), ("", "PMC55")])


def test_generation_resumes_and_only_publishes_oa_mappings(tmp_path, monkeypatch):
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    session = Session()
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    monkeypatch.setattr(oa_index, "BATCH_SIZE", 2)
    monkeypatch.setattr(oa_index.time, "sleep", lambda _: None)
    assert not oa_index.generate_index(output, work, max_batches=1)
    assert not output.exists()
    assert len(session.queries) == 1
    assert oa_index.generate_index(output, work)
    assert len(session.queries) == 2  # first batch was not requested again
    with (output / "oa_file_list.csv").open() as handle:
        assert list(csv.DictReader(handle)) == [
            {"PMID": "101", "PMCID": "PMC11"}, {"PMID": "303", "PMCID": "PMC33"}]
    with (output / "oa_pmid_to_pmcid.pkl").open("rb") as handle:
        assert pickle.load(handle) == {"101": "11", "303": "33"}
    report = json.loads((output / "oa_index_source.json").read_text())
    assert report["mappings"] == 2
    assert report["cross_reference_rows"] == 5
    assert "open access[filter]" in report["oa_filter"]
    assert oa_index.generate_index(output, work)
    assert len(session.queries) == 2  # repeat setup reuses the valid index


def test_failure_preserves_existing_outputs_and_can_resume(tmp_path, monkeypatch):
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    output.mkdir()
    csv_path = output / "oa_file_list.csv"
    csv_path.write_text("old-data")
    session = Session()
    session.fail = True
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    with pytest.raises(RuntimeError):
        oa_index.generate_index(output, work)
    assert csv_path.read_text() == "old-data"
    session.fail = False
    assert oa_index.generate_index(output, work)
    assert "old-data" not in csv_path.read_text()


def test_truncated_or_foreign_search_results_fail_closed():
    class BadSession:
        def post(self, *args, **kwargs):
            return Response({"esearchresult": {"count": "2", "idlist": ["11"]}})
    with pytest.raises(ValueError, match="Truncated"):
        oa_index.oa_ids(BadSession(), ["11", "22"])
    class WrongSession:
        def post(self, *args, **kwargs):
            return Response({"esearchresult": {"count": "1", "idlist": ["99"]}})
    with pytest.raises(ValueError, match="unexpected"):
        oa_index.oa_ids(WrongSession(), ["11", "22"])


def test_changed_cross_reference_cannot_resume(tmp_path, monkeypatch):
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    monkeypatch.setattr(oa_index, "make_session", Session)
    monkeypatch.setattr(oa_index, "BATCH_SIZE", 2)
    assert not oa_index.generate_index(output, work, max_batches=1)
    with gzip.open(work / "PMC-ids.csv.gz", "at") as handle:
        handle.write("505,PMC66\n")
    with pytest.raises(ValueError, match="changed"):
        oa_index.generate_index(output, work)


def test_generated_index_loads_in_existing_builder(tmp_path, monkeypatch):
    from meta_screening import retrieval_core as core
    from meta_screening.preflight import check_oa_index
    work = tmp_path / "work"
    fixture_archive(work)
    monkeypatch.setattr(oa_index, "make_session", Session)
    assert oa_index.generate_index(tmp_path, work)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core, "_oa_index", {})
    monkeypatch.setattr(core, "_oa_index_loaded", False)
    assert check_oa_index({}).status == "pass"
    assert core.load_oa_index()
    assert core._resolve_pmc_id("101") == "11"
    assert core._resolve_pmc_id("202") is None


def test_cli_redacts_network_errors(tmp_path, monkeypatch, capsys):
    import requests
    from meta_screening.cli import main
    def fail(*args, **kwargs):
        raise requests.ConnectionError("sensitive-value")
    monkeypatch.setattr(oa_index, "generate_index", fail)
    assert main(["prepare-oa-index", "--output-dir", str(tmp_path)]) == 2
    output = capsys.readouterr()
    assert "sensitive-value" not in output.err
    assert "ConnectionError" in output.err


def test_cli_rejects_nonpositive_batch_limit(capsys):
    from meta_screening.cli import main
    assert main(["prepare-oa-index", "--max-batches", "0"]) == 2
    assert "positive" in capsys.readouterr().err


def test_bad_cross_reference_never_publishes(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    with gzip.open(work / "PMC-ids.csv.gz", "wt") as handle:
        handle.write("<html>not a CSV</html>")
    monkeypatch.setattr(oa_index, "make_session", Session)
    with pytest.raises(ValueError, match="missing PMID/PMCID"):
        oa_index.generate_index(tmp_path / "out", work)
    assert not (tmp_path / "out").exists()


def test_setup_reuses_legacy_csv_without_network(tmp_path, monkeypatch):
    (tmp_path / "oa_file_list.csv").write_text("Accession ID,PMID\nPMC11,101\nPMC22,\n")
    def unexpected_network():
        raise AssertionError("Valid existing index must not trigger network access")
    monkeypatch.setattr(oa_index, "make_session", unexpected_network)
    assert oa_index.generate_index(tmp_path, tmp_path / "unused-work")
    assert not (tmp_path / "unused-work").exists()


def test_force_explicitly_regenerates_valid_index(tmp_path, monkeypatch):
    output, work = tmp_path / "out", tmp_path / "work"
    output.mkdir()
    (output / "oa_file_list.csv").write_text("PMID,PMCID\n999,PMC999\n")
    fixture_archive(work)
    session = Session()
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    assert oa_index.generate_index(output, work, force=True)
    assert len(session.queries) == 1
    assert "999" not in (output / "oa_file_list.csv").read_text()


def test_esearch_accepts_empty_error_lists_and_absent_requested_uids():
    class RealisticSession:
        def post(self, *args, **kwargs):
            return Response({"esearchresult": {
                "count": "1", "idlist": ["11"],
                "errorlist": {"fieldsnotfound": [], "phrasesnotfound": []}}})
    assert oa_index.oa_ids(RealisticSession(), ["11", "22"]) == {"11"}
    class MissingUIDSession:
        def post(self, *args, **kwargs):
            return Response({"esearchresult": {
                "count": "0", "idlist": [],
                "errorlist": {"fieldsnotfound": [], "phrasesnotfound": ["22[uid]"]}}})
    assert oa_index.oa_ids(MissingUIDSession(), ["22"]) == set()


def test_esearch_rejects_bad_oa_filters_with_redacted_details(monkeypatch):
    monkeypatch.setenv("NCBI_API_KEY", "secret-value")
    class RejectedSession:
        def post(self, *args, **kwargs):
            return Response({"esearchresult": {
                "count": "1", "idlist": ["11"],
                "errorlist": {"phrasesnotfound": ["bad-filter secret-value"]}}})
    with pytest.raises(ValueError, match="bad-filter") as error:
        oa_index.oa_ids(RejectedSession(), ["11"])
    assert "secret-value" not in str(error.value)
    assert "[redacted]" in str(error.value)


def test_ncbi_http_200_backend_outage_is_retried(monkeypatch):
    delays = []
    monkeypatch.setattr(oa_index.time, "sleep", delays.append)
    class RecoveringSession:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            if self.calls < 3:
                return Response({"error": "Search Backend failed: Cannot connect to SOLR"})
            return Response({"esearchresult": {"count": "1", "idlist": ["11"]}})
    session = RecoveringSession()
    assert oa_index.oa_ids(session, ["11"]) == {"11"}
    assert session.calls == 3
    assert delays == [2, 4]


def test_persistent_backend_outage_preserves_checkpoint_and_existing_output(tmp_path, monkeypatch):
    import sqlite3
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    output.mkdir()
    existing = output / "oa_file_list.csv"
    existing.write_text("<html>old invalid download</html>")
    class UnavailableSession(Session):
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            return Response({"error": "Search is temporarily unavailable. Cannot connect to SOLR"})
    session = UnavailableSession()
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    monkeypatch.setattr(oa_index.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="OA metadata lookup failed"):
        oa_index.generate_index(output, work)
    assert session.calls == 6  # five search attempts and one metadata attempt
    assert existing.read_text() == "<html>old invalid download</html>"
    with sqlite3.connect(work / "progress.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM mappings").fetchone()[0] == 0
        assert db.execute("SELECT value FROM state WHERE key='offset'").fetchone() is None
    assert (work / "PMC-ids.csv.gz").exists()


def test_missing_index_uses_existing_download(tmp_path, monkeypatch, capsys):
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    # No output directory or CSV exists. Cached download is independent of it.
    session = Session()  # has no GET method; redownloading would fail the test
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    assert oa_index.generate_index(output, work)
    assert (output / "oa_file_list.csv").is_file()
    messages = capsys.readouterr().out
    assert "No local OA CSV or cache found" in messages
    assert "Reusing cached cross-reference download" in messages
    assert "Starting OA checks" in messages


def test_missing_download_and_index_are_created(tmp_path, monkeypatch):
    work, output = tmp_path / "work", tmp_path / "out"
    compressed = gzip.compress(b"PMID,PMCID\n101,PMC11\n202,PMC22\n")
    class DownloadResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self, size):
            yield compressed
    class DownloadSession(Session):
        downloads = 0
        def get(self, url, **kwargs):
            assert url == oa_index.IDS_URL
            self.downloads += 1
            return DownloadResponse()
    session = DownloadSession()
    monkeypatch.setattr(oa_index, "make_session", lambda: session)
    assert oa_index.generate_index(output, work)
    assert session.downloads == 1
    assert (work / "PMC-ids.csv.gz").is_file()
    assert (output / "oa_file_list.csv").is_file()
    assert (output / "oa_pmid_to_pmcid.pkl").is_file()


def test_deleted_csv_still_allows_valid_pickle(tmp_path, monkeypatch):
    cache = tmp_path / "oa_pmid_to_pmcid.pkl"
    cache.write_bytes(pickle.dumps({"101": "11"}))
    def unexpected_network():
        raise AssertionError("A valid lookup cache is sufficient")
    monkeypatch.setattr(oa_index, "make_session", unexpected_network)
    assert oa_index.generate_index(tmp_path, tmp_path / "work")


def metadata_xml(pmcid, oa="yes", embargo="no"):
    return f'''<article><front><article-meta>
      <article-id pub-id-type="pmcid">PMC{pmcid}</article-id>
      <custom-meta-group>
        <custom-meta><meta-name>pmc-prop-open-access</meta-name><meta-value>{oa}</meta-value></custom-meta>
        <custom-meta><meta-name>pmc-status-embargo</meta-name><meta-value>{embargo}</meta-value></custom-meta>
      </custom-meta-group>
    </article-meta></front></article>'''


def test_failed_search_switches_to_explicit_metadata_and_stays_there(monkeypatch):
    monkeypatch.setattr(oa_index.time, "sleep", lambda _: None)
    class MetadataSession(Session):
        searches = 0
        fetches = 0
        def post(self, url, data, timeout):
            if url == oa_index.SEARCH_URL:
                self.searches += 1
                return Response({"error": "Search Backend failed: Cannot connect to SOLR"})
            assert url == oa_index.FETCH_URL
            self.fetches += 1
            result = Response({})
            result.text = '<pmc-articleset>' + ''.join(
                metadata_xml(value, oa="yes" if value == "11" else "no")
                for value in data["id"].split(",")) + '</pmc-articleset>'
            return result
    session = MetadataSession()
    assert oa_index.oa_ids(session, ["11", "22"]) == {"11"}
    assert oa_index.oa_ids(session, ["33"]) == set()
    assert session.searches == 5
    assert session.fetches == 2


def test_metadata_eligibility_excludes_non_oa_and_embargoed_articles():
    xml = '<pmc-articleset>' + metadata_xml("11") + metadata_xml("22", oa="no") + metadata_xml("33", embargo="yes") + '</pmc-articleset>'
    assert oa_index._parse_oa_metadata(xml, {"11", "22", "33"}) == {"11"}


def test_incomplete_or_unverifiable_metadata_cannot_be_used():
    with pytest.raises(ValueError, match="incomplete"):
        oa_index._parse_oa_metadata('<pmc-articleset>' + metadata_xml("11") + '</pmc-articleset>', {"11", "22"})
    with pytest.raises(ValueError, match="flags missing"):
        oa_index._parse_oa_metadata(metadata_xml("11", oa=""), {"11"})
    with pytest.raises(ValueError, match="unexpected article identifier"):
        oa_index._parse_oa_metadata(metadata_xml("99"), {"11"})


@pytest.mark.parametrize("error_type", [
    oa_index.requests.exceptions.ChunkedEncodingError,
    oa_index.requests.ConnectionError,
    oa_index.requests.Timeout,
])
def test_interrupted_efetch_retries_same_chunk_after_ten_seconds(monkeypatch, error_type):
    sleeps = []
    monkeypatch.setattr(oa_index.time, "sleep", sleeps.append)
    class DisconnectSession:
        requested = []
        def post(self, url, data, timeout):
            assert url == oa_index.FETCH_URL
            self.requested.append(data["id"])
            if len(self.requested) == 2:
                raise error_type("private connection details")
            result = Response({})
            result.text = '<pmc-articleset>' + ''.join(metadata_xml(value) for value in data['id'].split(',')) + '</pmc-articleset>'
            return result
    session = DisconnectSession()
    ids = list(map(str, range(1, 102)))
    assert oa_index._fetch_oa_ids(session, ids) == set(ids)
    assert len(session.requested) == 3
    assert session.requested[1] == session.requested[2] == "101"
    assert session.requested[0] != "101"
    assert sleeps == [0.4, 0.4, 10]


def test_disconnect_retries_can_be_interrupted_and_use_configured_delay(monkeypatch, capsys):
    calls, sleeps = [], []
    def disconnected():
        calls.append(1)
        raise oa_index.requests.exceptions.ChunkedEncodingError("secret-details")
    def stop(delay):
        sleeps.append(delay)
        if len(sleeps) == 3:
            raise KeyboardInterrupt
    monkeypatch.setattr(oa_index.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        oa_index._retry_disconnections(disconnected, 12)
    assert len(calls) == 3
    assert sleeps == [12, 12, 12]
    assert "secret-details" not in capsys.readouterr().out


def test_ssl_configuration_failure_is_not_retried(monkeypatch):
    def fail():
        raise oa_index.requests.exceptions.SSLError("bad certificate")
    def must_not_sleep(_):
        raise AssertionError("Certificate failures must not retry indefinitely")
    monkeypatch.setattr(oa_index.time, "sleep", must_not_sleep)
    with pytest.raises(oa_index.requests.exceptions.SSLError):
        oa_index._retry_disconnections(fail)


def test_interrupted_source_download_restarts_temporary_transfer(tmp_path, monkeypatch):
    compressed = gzip.compress(b"PMID,PMCID\n101,PMC11\n")
    sleeps = []
    monkeypatch.setattr(oa_index.time, "sleep", sleeps.append)
    class StreamResponse:
        def __init__(self, fail):
            self.fail = fail
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self, size):
            if self.fail:
                yield compressed[:5]
                raise oa_index.requests.exceptions.ChunkedEncodingError("disconnected")
            yield compressed
    class StreamSession:
        calls = 0
        def get(self, *args, **kwargs):
            self.calls += 1
            return StreamResponse(self.calls == 1)
    session = StreamSession()
    destination = tmp_path / "PMC-ids.csv.gz"
    oa_index.download_ids(session, destination)
    assert session.calls == 2
    assert destination.read_bytes() == compressed
    assert not destination.with_suffix('.part').exists()
    assert sleeps == [10]


def http_response(status, retry_after=None):
    response = oa_index.requests.Response()
    response.status_code = status
    response.url = "https://example.invalid/?secret=must-not-be-printed"
    response._content = b"private server response"
    response._content_consumed = True
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return response


@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503, 504])
def test_transient_http_errors_retry_the_same_efetch_request(monkeypatch, capsys, status):
    sleeps = []
    monkeypatch.setattr(oa_index.time, "sleep", sleeps.append)
    class HTTPFailureSession:
        calls = []
        def post(self, url, data, timeout):
            self.calls.append((url, data.copy()))
            if len(self.calls) < 3:
                return http_response(status)
            response = Response({})
            response.text = metadata_xml("11")
            return response
    session = HTTPFailureSession()
    assert oa_index._fetch_oa_ids(session, ["11"]) == {"11"}
    assert len(session.calls) == 3
    assert session.calls[0] == session.calls[1] == session.calls[2]
    assert sleeps == [0.4, 10, 10]
    messages = capsys.readouterr().out
    assert f"HTTP {status}" in messages
    assert "must-not-be-printed" not in messages
    assert "private server response" not in messages


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_http_failures_stop_without_retry(monkeypatch, status):
    class RejectedSession:
        def post(self, *args, **kwargs):
            return http_response(status)
    def must_not_sleep(_):
        raise AssertionError("Permanent HTTP error must not retry")
    monkeypatch.setattr(oa_index.time, "sleep", must_not_sleep)
    with pytest.raises(oa_index.requests.HTTPError):
        oa_index._post(RejectedSession(), oa_index.FETCH_URL, {})


@pytest.mark.parametrize("header, expected_wait", [("30", 30), ("5", 10), ("bad-value", 10)])
def test_http_retry_respects_longer_retry_after(monkeypatch, header, expected_wait):
    waits = []
    monkeypatch.setattr(oa_index.time, "sleep", waits.append)
    class RateLimitedSession:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            return http_response(429, header) if self.calls == 1 else http_response(200)
    assert oa_index._post(RateLimitedSession(), oa_index.FETCH_URL, {}).status_code == 200
    assert waits == [expected_wait]


def test_cli_http_error_identifies_status_without_credentials(tmp_path, monkeypatch, capsys):
    from meta_screening.cli import main
    def reject(*args, **kwargs):
        http_response(403).raise_for_status()
    monkeypatch.setattr(oa_index, "generate_index", reject)
    assert main(["prepare-oa-index", "--output-dir", str(tmp_path)]) == 2
    message = capsys.readouterr().err
    assert "HTTP 403" in message
    assert "must-not-be-printed" not in message


def test_unrelated_repeated_metadata_does_not_reject_oa_article():
    unrelated = '''<custom-meta><meta-name>history</meta-name><meta-value>one</meta-value></custom-meta>
    <custom-meta><meta-name>history</meta-name><meta-value>two</meta-value></custom-meta>'''
    xml = metadata_xml("11").replace('</custom-meta-group>', unrelated + '</custom-meta-group>')
    assert oa_index._parse_oa_metadata(xml, {"11"}) == {"11"}


def test_conflicting_oa_flags_skip_only_bad_record():
    conflict = '<custom-meta><meta-name>pmc-prop-open-access</meta-name><meta-value>no</meta-value></custom-meta>'
    bad = metadata_xml("22").replace('</custom-meta-group>', conflict + '</custom-meta-group>')
    skipped = []
    xml = '<pmc-articleset>' + metadata_xml("11") + bad + metadata_xml("33") + '</pmc-articleset>'
    assert oa_index._parse_oa_metadata(xml, {"11", "22", "33"}, lambda i, r: skipped.append((i, r))) == {"11", "33"}
    assert skipped == [("22", "conflicting OA/embargo flags")]


def test_generation_logs_bad_metadata_and_finishes(tmp_path, monkeypatch):
    work, output = tmp_path / "work", tmp_path / "out"
    fixture_archive(work)
    class MixedMetadataSession(Session):
        _meta_screening_use_efetch = True
        def post(self, url, data, timeout):
            response = Response({})
            response.text = '<pmc-articleset>' + ''.join(
                metadata_xml(value, oa="" if value == "22" else "yes")
                for value in data['id'].split(',')) + '</pmc-articleset>'
            return response
    monkeypatch.setattr(oa_index, "make_session", MixedMetadataSession)
    monkeypatch.setattr(oa_index.time, "sleep", lambda _: None)
    assert oa_index.generate_index(output, work)
    with (output / "oa_pmid_to_pmcid.pkl").open('rb') as handle:
        assert pickle.load(handle) == {"101": "11", "303": "33", "404": "44"}
    assert 'PMC22' in (output / "oa_index_skipped.csv").read_text()
    assert json.loads((output / "oa_index_source.json").read_text())["skipped_unverified_records"] == 1


def test_http_400_isolates_bad_article_and_preserves_rest_of_batch(monkeypatch):
    monkeypatch.setattr(oa_index.time, "sleep", lambda _: None)
    class BadArticleSession:
        calls = []
        def post(self, url, data, timeout):
            self.calls.append(data['id'])
            if '22' in data['id'].split(','):
                return http_response(400)
            result = Response({})
            result.text = '<pmc-articleset>' + ''.join(metadata_xml(i) for i in data['id'].split(',')) + '</pmc-articleset>'
            return result
    session = BadArticleSession()
    assert oa_index._fetch_oa_ids(session, ['11', '22', '33', '44']) == {'11', '33', '44'}
    assert session.calls == ['11,22,33,44', '11,22', '11', '22', '33,44']
    assert session._meta_screening_oa_skips == [('PMC22', 'EFetch rejected this individual record (HTTP 400)')]


def test_http_400_during_generation_logs_skip_and_saves_checkpoint(tmp_path, monkeypatch):
    import sqlite3
    work, output = tmp_path / 'work', tmp_path / 'out'
    fixture_archive(work)
    class RejectedArticleSession(Session):
        _meta_screening_use_efetch = True
        def post(self, url, data, timeout):
            if '22' in data['id'].split(','):
                return http_response(400)
            result = Response({})
            result.text = '<pmc-articleset>' + ''.join(metadata_xml(i) for i in data['id'].split(',')) + '</pmc-articleset>'
            return result
    monkeypatch.setattr(oa_index, 'make_session', RejectedArticleSession)
    monkeypatch.setattr(oa_index.time, 'sleep', lambda _: None)
    assert oa_index.generate_index(output, work)
    with (output / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'101': '11', '303': '33', '404': '44'}
    with sqlite3.connect(work / 'progress.sqlite') as db:
        assert db.execute("SELECT value FROM state WHERE key='offset'").fetchone()[0] == '5'
        assert db.execute('SELECT identifier FROM skipped').fetchall() == [('PMC22',)]
    assert 'HTTP 400' in (output / 'oa_index_skipped.csv').read_text()


def test_invalid_api_key_is_not_treated_as_bad_article(monkeypatch):
    monkeypatch.setattr(oa_index.time, 'sleep', lambda _: None)
    class InvalidKeySession:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            response = http_response(400)
            response._content = b'{"error":"API key invalid"}'
            return response
    session = InvalidKeySession()
    with pytest.raises(ValueError, match='NCBI_API_KEY'):
        oa_index._fetch_oa_ids(session, ['11', '22'])
    assert session.calls == 1
    assert not hasattr(session, '_meta_screening_oa_skips')


def ambiguous_archive(work):
    work.mkdir()
    with gzip.open(work / 'PMC-ids.csv.gz', 'wt', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['PMID', 'PMCID'])
        writer.writerows([('101', 'PMC11'), ('202', 'PMC22'),
                          ('101', 'PMC33'), ('101', 'PMC11'),
                          ('303', 'PMC44'), ('101', 'PMC55')])


def test_ambiguous_pmid_is_excluded_and_generation_continues(tmp_path, monkeypatch):
    work, output = tmp_path / 'work', tmp_path / 'out'
    ambiguous_archive(work)
    monkeypatch.setattr(oa_index, 'make_session', Session)
    monkeypatch.setattr(oa_index, 'oa_ids', lambda session, ids: set(ids))
    assert oa_index.generate_index(output, work)
    with (output / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'202': '22', '303': '44'}
    report = json.loads((output / 'oa_index_source.json').read_text())
    assert report['ambiguous_pmids_excluded'] == 1
    skips = (output / 'oa_index_skipped.csv').read_text()
    assert 'PMID:101' in skips
    assert 'PMC11 and PMC33' in skips


def test_ambiguous_pmid_exclusion_survives_batches_and_resume(tmp_path, monkeypatch):
    import sqlite3
    work, output = tmp_path / 'work', tmp_path / 'out'
    ambiguous_archive(work)
    monkeypatch.setattr(oa_index, 'make_session', Session)
    monkeypatch.setattr(oa_index, 'oa_ids', lambda session, ids: set(ids))
    monkeypatch.setattr(oa_index, 'BATCH_SIZE', 2)
    monkeypatch.setattr(oa_index.time, 'sleep', lambda _: None)
    assert not oa_index.generate_index(output, work, max_batches=1)
    assert not oa_index.generate_index(output, work, max_batches=1)
    with sqlite3.connect(work / 'progress.sqlite') as db:
        assert db.execute('SELECT pmcid FROM mappings WHERE pmid=?', ('101',)).fetchone() is None
        assert db.execute("SELECT value FROM state WHERE key='offset'").fetchone()[0] == '4'
    assert oa_index.generate_index(output, work)
    with (output / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'202': '22', '303': '44'}


def test_duplicate_identical_mapping_is_retained(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    with gzip.open(work / 'PMC-ids.csv.gz', 'wt') as handle:
        handle.write('PMID,PMCID\n101,PMC11\n101,PMC11\n')
    monkeypatch.setattr(oa_index, 'make_session', Session)
    monkeypatch.setattr(oa_index, 'oa_ids', lambda session, ids: set(ids))
    assert oa_index.generate_index(tmp_path / 'out', work)
    with (tmp_path / 'out' / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'101': '11'}


def test_large_fetch_batches_reduce_request_count_with_identical_results(monkeypatch):
    monkeypatch.setattr(oa_index.time, 'sleep', lambda _: None)
    class BatchSession:
        def __init__(self, size):
            self._meta_screening_fetch_batch_size = size
            self.calls = []
        def post(self, url, data, timeout):
            self.calls.append(data['id'])
            result = Response({})
            result.text = '<pmc-articleset>' + ''.join(metadata_xml(i) for i in data['id'].split(',')) + '</pmc-articleset>'
            return result
    ids = list(map(str, range(1, 501)))
    small, large = BatchSession(100), BatchSession(500)
    assert oa_index._fetch_oa_ids(small, ids) == oa_index._fetch_oa_ids(large, ids) == set(ids)
    assert len(small.calls) == 5
    assert len(large.calls) == 1


@pytest.mark.parametrize('key, interval', [(None, 0.4), ('test-key', 0.12)])
def test_preparation_uses_api_key_rate_limit(tmp_path, monkeypatch, key, interval):
    work = tmp_path / 'work'
    fixture_archive(work)
    if key:
        monkeypatch.setenv('NCBI_API_KEY', key)
    else:
        monkeypatch.delenv('NCBI_API_KEY', raising=False)
    session = Session()
    monkeypatch.setattr(oa_index, 'make_session', lambda: session)
    assert oa_index.generate_index(tmp_path / 'out', work, fetch_batch_size=500)
    assert session._meta_screening_fetch_batch_size == 500
    assert session._meta_screening_request_interval == interval


@pytest.mark.parametrize('size', [0, -1, 501])
def test_invalid_fetch_batch_size_is_rejected_before_download(tmp_path, size):
    with pytest.raises(ValueError, match='between 1 and 500'):
        oa_index.generate_index(tmp_path / 'out', tmp_path / 'work', fetch_batch_size=size)
    assert not (tmp_path / 'work').exists()


def test_pubmed_oa_filter_requests_pmids_and_returns_only_verified_ids():
    class PubMedSession:
        def post(self, url, data, timeout):
            assert url == oa_index.SEARCH_URL
            assert data['db'] == 'pubmed'
            assert data['term'] == '(101[uid] OR 202[uid]) AND pubmed pmc open access[filter]'
            assert data['retmax'] == 2
            return Response({'esearchresult': {'count': '1', 'idlist': ['101']}})
    assert oa_index._search_oa_pmids(PubMedSession(), ['101', '202']) == {'101'}


def test_pubmed_source_resumes_existing_metadata_checkpoint(tmp_path, monkeypatch):
    import sqlite3
    work, output = tmp_path / 'work', tmp_path / 'out'
    fixture_archive(work)
    monkeypatch.setattr(oa_index, 'BATCH_SIZE', 2)
    monkeypatch.setattr(oa_index.time, 'sleep', lambda _: None)
    monkeypatch.setattr(oa_index, 'make_session', Session)
    # Simulate a completed metadata batch, followed by switching sources.
    def previous_metadata(session, ids):
        session._meta_screening_use_efetch = True
        return {'11'}
    monkeypatch.setattr(oa_index, 'oa_ids', previous_metadata)
    assert not oa_index.generate_index(output, work, max_batches=1)
    batches = []
    def pubmed_filter(session, ids):
        batches.append(ids)
        return {'303'}
    monkeypatch.setattr(oa_index, '_search_oa_pmids', pubmed_filter)
    def no_xml(*args):
        raise AssertionError('PubMed mode must not request article XML')
    monkeypatch.setattr(oa_index, 'oa_ids', no_xml)
    assert oa_index.generate_index(output, work, oa_source='pubmed')
    assert batches == [['303', '404']]
    with (output / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'101': '11', '303': '33'}
    report = json.loads((output / 'oa_index_source.json').read_text())
    assert report['used_pubmed_filter']
    assert report['used_metadata_fallback']


def test_pubmed_eligibility_does_not_transfer_to_other_pmids(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    with gzip.open(work / 'PMC-ids.csv.gz', 'wt') as handle:
        handle.write('PMID,PMCID\n101,PMC11\n202,PMC11\n')
    monkeypatch.setattr(oa_index, 'make_session', Session)
    monkeypatch.setattr(oa_index, '_search_oa_pmids', lambda session, ids: {'101'})
    assert oa_index.generate_index(tmp_path / 'out', work, oa_source='pubmed')
    with (tmp_path / 'out' / 'oa_pmid_to_pmcid.pkl').open('rb') as handle:
        assert pickle.load(handle) == {'101': '11'}
