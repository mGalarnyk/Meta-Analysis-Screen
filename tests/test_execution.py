"""Offline throughput checks: no real NCBI or Ollama requests."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from meta_screening.execution import ordered_checks, verification_workers
from meta_screening.generation_quality import BuildAudit
from meta_screening.llm_cache import LLMCache


@pytest.mark.parametrize('value', [0, -1, 17, True, '4', 4.5, None])
def test_invalid_worker_counts_fail(value):
    with pytest.raises(ValueError):
        verification_workers({'execution': {'verification_workers': value}})


def test_worker_default_and_explicit_values():
    assert verification_workers({}) == 1
    assert verification_workers({'execution': {'verification_workers': 4}}) == 4


def test_checks_run_concurrently_but_results_stay_ordered():
    barrier = threading.Barrier(4, timeout=2)
    threads = set()
    lock = threading.Lock()
    def check(item):
        with lock:
            threads.add(threading.get_ident())
        barrier.wait()
        return item * 2
    assert list(ordered_checks(range(8), check, 4)) == [(i, i * 2) for i in range(8)]
    assert len(threads) == 4


def test_stopping_keeps_pending_work_bounded():
    called = []
    def check(item):
        called.append(item)
        return True
    checks = ordered_checks(range(100), check, 4)
    assert next(checks) == (0, True)
    checks.close()
    # Closing the map iterator may cancel work that has not started yet.
    # Required: item 0 completed, no duplicate work, and nothing beyond window 0.
    assert 0 in called
    assert 1 <= len(called) <= 4
    assert len(called) == len(set(called))
    assert set(called).issubset({0, 1, 2, 3})


def test_required_worker_exception_propagates():
    def check(item):
        if item == 1:
            raise ValueError('required source unavailable')
        return True
    with pytest.raises(ValueError, match='required source unavailable'):
        list(ordered_checks(range(4), check, 4))


def test_concurrent_cache_and_audit_preserve_complete_records(tmp_path):
    cache = LLMCache(tmp_path / 'responses.jsonl')
    audit = BuildAudit(tmp_path / 'quality')
    def work(i):
        content = json.dumps({'candidate': i})
        cache.get_or_call(str(i), content, 'fixture-model', lambda: content)
        audit.save_source('fixture', i, content)
        audit.record('fixture', identity=i)
        assert audit.load_source('fixture', i).decode() == content
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(24)))
    restored = LLMCache(tmp_path / 'responses.jsonl')
    for i in range(24):
        content = json.dumps({'candidate': i})
        assert restored.get(str(i), content, 'fixture-model') == content
    events = [json.loads(line) for line in (audit.directory / 'generation_audit.jsonl').read_text().splitlines()]
    assert len(events) == 48
    assert {e['identity'] for e in events if e['event'] == 'fixture'} == set(range(24))


def _mock_collection(monkeypatch, workers, bad_date=False):
    from meta_screening import retrieval_core as core
    refs = ['11', '12', '13']
    candidates = [str(i) for i in range(21, 30)]
    monkeypatch.setattr(core, 'VERIFICATION_WORKERS', workers)
    monkeypatch.setattr(core, '_oa_index_loaded', False)
    monkeypatch.setattr(core, 'MIN_REFS_TOTAL', 3)
    monkeypatch.setattr(core, 'MIN_USABLE_REFS', 2)
    monkeypatch.setattr(core, 'MIN_NONREFS', 2)
    monkeypatch.setattr(core, 'NONREF_MULTIPLIER', 2)
    monkeypatch.setattr(core, '_quality_target_dates', lambda *a: True)
    monkeypatch.setattr(core, '_candidate_is_temporally_valid',
                        lambda sec, **kw: (not (bad_date and sec['pmid'] == '12'), 'fixture'))
    monkeypatch.setattr(core, '_fetch_sections_for_pmids',
                        lambda ids, *a: {p: {'pmid': p} for p in ids})
    monkeypatch.setattr(core, 'iter_similar_paper_pages', lambda *a, **kw: iter([
        {'pmids': candidates, 'returned': len(candidates), 'total_results': len(candidates),
         'exhausted': True, 'limited': False}]))
    monkeypatch.setattr(core, 'sections_to_row', lambda meta_id, target, question, sec, label: [meta_id, sec['pmid'], label])
    calls = []
    def candidate_check(sec, *a):
        calls.append(sec['pmid'])
        return True
    monkeypatch.setattr(core, '_quality_candidate', candidate_check)
    verifier = SimpleNamespace(profile=lambda *a: {'question': 'Fixture question?'}, query=lambda *a, **kw: 'fixture')
    details = {'pmid': '1', 'title': 'Fixture review', 'reference_pmids': refs,
               'target_meta_pub_date': '2024-06-01', 'target_meta_pub_date_ceiling': '2024-06-01'}
    rows = core.process_meta_analysis(1, '1', details=details, verifier=verifier)
    return rows, calls


def test_serial_and_parallel_select_identical_rows_in_identical_order(monkeypatch):
    serial, _ = _mock_collection(monkeypatch, 1)
    parallel, _ = _mock_collection(monkeypatch, 4)
    assert parallel == serial == [[1, p, 1] for p in ['11', '12', '13']] + [[1, str(p), 0] for p in range(21, 27)]


def test_bad_reference_dates_reject_before_candidate_inference(monkeypatch):
    rows, calls = _mock_collection(monkeypatch, 4, bad_date=True)
    assert rows == []
    assert calls == []


def test_rolling_submission_does_not_wait_for_whole_window():
    release = threading.Event()
    third_started = threading.Event()
    def check(item):
        if item == 1:
            assert release.wait(2)
        if item == 2:
            third_started.set()
        return item
    checks = ordered_checks(range(4), check, 2)
    assert next(checks) == (0, 0)
    with ThreadPoolExecutor(max_workers=1) as consumer:
        waiting = consumer.submit(next, checks)
        try:
            assert third_started.wait(0.5), "A free slot must be replenished before slow item 1 finishes"
        finally:
            release.set()
        assert waiting.result() == (1, 1)
    assert list(checks) == [(2, 2), (3, 3)]
