"""Behavioral regressions recovered from the frozen rc11 generation source."""
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pytest

from meta_screening import retrieval_core as core


@pytest.mark.parametrize("namespace", ["", "urn:jats"] )
def test_journal_is_read_from_journal_metadata_not_article_or_citations(namespace):
    ns = f' xmlns="{namespace}"' if namespace else ""
    article = ET.fromstring(f"""<article{ns}><front><journal-meta>
      <journal-title-group><journal-title>Indian Journal of <italic>Surgical Oncology</italic></journal-title></journal-title-group>
      </journal-meta><article-meta><article-id pub-id-type="pmid">36091624</article-id>
      </article-meta></front><back><ref-list><ref><journal-title>Wrong citation journal</journal-title>
      </ref></ref-list></back></article>""")
    metadata = core._extract_metadata(article)
    assert metadata["journal"] == "Indian Journal of Surgical Oncology"
    assert metadata["pmid"] == "36091624"


def test_journal_abbreviation_fallback_and_missing_metadata():
    article = ET.fromstring('<article><front><journal-meta><journal-id journal-id-type="nlm-ta">J Test</journal-id></journal-meta><article-meta /></front></article>')
    assert core._extract_metadata(article)["journal"] == "J Test"
    assert core._extract_metadata(ET.fromstring('<article><front><article-meta /></front></article>'))["journal"] == ""

def test_pagination_visits_pages_even_when_first_page_is_fully_excluded(monkeypatch):
    calls = []

    def search(**kwargs):
        calls.append(kwargs)
        return Mock()

    records = iter([{'Count': '6', 'IdList': ['1', '2']},
                    {'Count': '6', 'IdList': ['3', '4']},
                    {'Count': '6', 'IdList': ['5', '6']}])
    monkeypatch.setattr(core, '_rl', Mock())
    monkeypatch.setattr(core.Entrez, 'esearch', search)
    monkeypatch.setattr(core.Entrez, 'read', lambda handle: next(records))
    pages = list(core.iter_similar_paper_pages('specific concepts', {'1', '2'},
                                               '2024-06-15', page_size=2, max_records=6))
    assert [page['pmids'] for page in pages] == [[], ['3', '4'], ['5', '6']]
    assert [call['retstart'] for call in calls] == [0, 2, 4]
    assert all('"2024/06/15"[Date - Publication]' in call['term'] for call in calls)
    assert pages[-1]['exhausted'] and not pages[-1]['limited']


def test_search_ceiling_is_reported_as_limit_not_exhaustion(monkeypatch):
    records = iter([{'Count': '10', 'IdList': ['1', '2']},
                    {'Count': '10', 'IdList': ['3', '4']}])
    monkeypatch.setattr(core, '_rl', Mock())
    monkeypatch.setattr(core.Entrez, 'esearch', lambda **kwargs: Mock())
    monkeypatch.setattr(core.Entrez, 'read', lambda handle: next(records))
    pages = list(core.iter_similar_paper_pages('concepts', set(), '2024-06-15', 2, 4))
    assert pages[-1]['limited'] and not pages[-1]['exhausted']


def test_candidate_search_reuses_saved_order_and_reapplies_exclusions(tmp_path, monkeypatch):
    from meta_screening.generation_quality import BuildAudit

    monkeypatch.setattr(core, 'BUILD_AUDIT', BuildAudit(tmp_path))
    monkeypatch.setattr(core, '_rl', Mock())
    search = Mock(return_value=Mock())
    monkeypatch.setattr(core.Entrez, 'esearch', search)
    monkeypatch.setattr(core.Entrez, 'read', lambda handle: {'Count': '3', 'IdList': ['3', '1', '2']})
    args = ('concepts', '2024-06-15')
    first = list(core.iter_similar_paper_pages(args[0], {'1'}, args[1]))
    # A resumed build sees the first response even if PubMed now ranks it differently.
    monkeypatch.setattr(core.Entrez, 'read', lambda handle: {'Count': '3', 'IdList': ['2', '1', '3']})
    repeat = list(core.iter_similar_paper_pages(args[0], {'2'}, args[1]))

    assert first[0]['pmids'] == ['3', '2']
    assert repeat[0]['pmids'] == ['3', '1']
    assert repeat[0]['total_results'] == 3
    assert search.call_count == 1


@pytest.mark.parametrize('record', [{'Count': '20', 'IdList': []}, {'ERROR': 'failed'}])
def test_search_errors_do_not_look_like_exhaustion(monkeypatch, record):
    monkeypatch.setattr(core, '_rl', Mock())
    monkeypatch.setattr(core.Entrez, 'esearch', lambda **kwargs: Mock())
    monkeypatch.setattr(core.Entrez, 'read', lambda handle: record)
    with pytest.raises(core.CandidateSearchError):
        list(core.iter_similar_paper_pages('concepts', set(), '2024-06-15'))


def _page(ids, *, exhausted=False, limited=False):
    return {'pmids': ids, 'returned': len(ids), 'total_results': 100,
            'exhausted': exhausted, 'limited': limited}


def _quality_run(monkeypatch, pages, *, failed=frozenset(), pilot=False, fallback=None):
    refs = ['101', '102', '103']
    details = {'title': 'Clinical review', 'reference_pmids': refs, 'pmid': '999',
               'target_meta_pub_date': '2024-06-15', 'target_meta_pub_date_ceiling': '2024-06-15'}
    verifier = Mock()
    verifier.profile.return_value = {'question': 'Which clinical studies address this question?'}
    verifier.query.side_effect = lambda profile, broaden=False: (
        'broader concepts' if broaden and fallback is not None else 'specific concepts'
    )
    checked = []

    def verify(sections, *args):
        checked.append(sections['pmid'])
        return sections['pmid'] not in failed

    def fetch(pmids, *args):
        return {pmid: {'pmid': pmid, 'title': 'Clinical paper', 'abstract': 'text' * 60,
                       'year': '2023', 'month': '06', 'day': '15',
                       'pub_date': '2023-06-15', 'pub_date_precision': 'day'} for pmid in pmids}

    monkeypatch.setattr(core, '_oa_index_loaded', False)
    monkeypatch.setattr(core, 'MIN_REFS_TOTAL', 3)
    monkeypatch.setattr(core, 'MIN_USABLE_REFS', 3)
    monkeypatch.setattr(core, 'MIN_NONREFS', 10)
    monkeypatch.setattr(core, 'NONREF_MULTIPLIER', 9)
    monkeypatch.setattr(core, 'VERIFICATION_WORKERS', 1)
    monkeypatch.setattr(core, 'BUILD_AUDIT', None)
    monkeypatch.setattr(core, '_quality_target_dates', lambda *args: True)
    monkeypatch.setattr(core, '_quality_candidate', verify)
    monkeypatch.setattr(core, '_fetch_sections_for_pmids', fetch)
    def search(query, *args, **kwargs):
        if query == 'broader concepts':
            assert kwargs['max_records'] <= core.NONREF_SEARCH_PAGE_SIZE
            return iter(fallback)
        return iter(pages)

    monkeypatch.setattr(core, 'iter_similar_paper_pages', search)
    report = {}
    rows = core.process_meta_analysis(1, '999', details=details, verifier=verifier,
                                      stop_at_minimum_nonrefs=pilot, collection_report=report)
    return rows, report, checked


def test_production_collects_multiple_pages_to_nine_negatives_per_citation(monkeypatch):
    pages = [_page([str(i) for i in range(201, 215)]),
             _page([str(i) for i in range(215, 235)], exhausted=True)]
    rows, report, checked = _quality_run(monkeypatch, pages, failed={'201', '202'})
    assert sum(row[-1] == 1 for row in rows) == 3
    assert sum(row[-1] == 0 for row in rows) == 27
    assert report['stop_reason'] == 'ratio_target_met'
    assert report['negative_shortfall'] == 0
    assert report['retained_positive_prevalence'] == .1
    assert report['queries'][0]['pages'] == 2
    assert not {'201', '202'} & {row[core.CSV_HEADER.index('pmid')] for row in rows}
    assert len(checked) == 32  # 3 citations + 27 accepted + 2 rejected


@pytest.mark.parametrize('limited,reason', [(False, 'search_exhausted'), (True, 'search_limit')])
def test_real_shortfalls_retain_reviews_above_minimum(monkeypatch, limited, reason):
    rows, report, _ = _quality_run(monkeypatch, [_page([str(i) for i in range(201, 213)],
                                                      exhausted=not limited, limited=limited)])
    assert len(rows) == 15
    assert report['accepted_negatives'] == 12
    assert report['negative_shortfall'] == 15
    assert report['stop_reason'] == reason
    assert report['minimum_met']


def test_pilot_still_stops_at_minimum_and_reports_that_reason(monkeypatch):
    rows, report, _ = _quality_run(monkeypatch, [_page([str(i) for i in range(201, 231)])], pilot=True)
    assert len(rows) == 13
    assert report['stop_reason'] == 'pilot_minimum_met'


def test_sparse_search_fallback_checks_new_candidates_and_stops_at_minimum(monkeypatch):
    first = [str(i) for i in range(201, 209)]
    rows, report, checked = _quality_run(
        monkeypatch, [_page(first, exhausted=True)], failed={'210'},
        fallback=[_page(['101', '201', '210', '211', '212', '213'], exhausted=True)],
    )
    assert len(rows) == 13
    assert report['stop_reason'] == 'fallback_minimum_met'
    assert len(report['queries']) == 2
    assert checked.count('101') == checked.count('201') == 1
    assert '210' in checked and '213' not in checked



from meta_screening.generation_quality import BuildAudit
from meta_screening.llm_cache import LLMCache

def test_source_cache_reuse_is_checked_and_does_not_modify_original(tmp_path):
    old = BuildAudit(tmp_path / 'old')
    old.save_source('details', ['1', True], 'original source')
    before = {p.name: p.read_bytes() for p in (tmp_path / 'old/sources').iterdir()}
    current = BuildAudit(tmp_path / 'new', [tmp_path / 'old'])
    assert current.load_source('details', ['1', True]) == b'original source'
    assert before == {p.name: p.read_bytes() for p in (tmp_path / 'old/sources').iterdir()}
    assert current.load_source('details', ['1', True]) == b'original source'
    next((tmp_path / 'old/sources').glob('*.data')).write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        BuildAudit(tmp_path / 'third', [tmp_path / 'old']).load_source('details', ['1', True])


def test_only_matching_cached_model_requests_are_reused(tmp_path):
    old_path = tmp_path / 'old.jsonl'
    old = LLMCache(old_path)
    old.put('same-inputs', 'prompt', 'model', 'answer')
    before = old_path.read_bytes()
    current = LLMCache(tmp_path / 'new.jsonl', [old_path])
    assert current.get('same-inputs', 'changed prompt', 'model') is None
    assert current.get('same-inputs', 'prompt', 'different model') is None
    assert current.get('same-inputs', 'prompt', 'model') == 'answer'
    assert old_path.read_bytes() == before
    assert LLMCache(tmp_path / 'new.jsonl').get('same-inputs', 'prompt', 'model') == 'answer'




def test_network_failure_leaves_target_unresolved(monkeypatch):
    operation = Mock(side_effect=TimeoutError("temporary"))
    sleeps = []
    monkeypatch.setattr(core.time, "sleep", sleeps.append)
    with pytest.raises(core.SourceRetrievalError, match="failed after 3 attempts"):
        core._retry_network(operation, description="test", attempts=3)
    assert operation.call_count == 3
    assert sleeps == [5.0, 10.0]


def test_network_retry_returns_success(monkeypatch):
    operation = Mock(side_effect=[TimeoutError("temporary"), b"source"])
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    assert core._retry_network(operation, description="test") == b"source"

from pathlib import Path

def test_quality_collection_and_clean_size_reports_survive_resume(tmp_path, monkeypatch):
    import pandas as pd
    import yaml

    from meta_screening import dataset_builder as builder
    from meta_screening.progress_ledger import ProgressLedger

    cfg = yaml.safe_load(Path('configs/cardiology_three_topic.yaml').read_text())
    cfg['dataset']['expansion_goals'] = {'minimum_clean_pairs': 100, 'minimum_target_reviews': 10}
    cfg['topics'] = cfg['topics'][:1]
    cfg['topics'][0]['required_concept_groups'] = [['clinical']]
    monkeypatch.setenv('NCBI_EMAIL', 'test@example.com')
    monkeypatch.setattr(core, 'load_oa_index', lambda **kwargs: None)
    monkeypatch.setattr(core, '_oa_index_loaded', True)
    monkeypatch.setattr(core, 'search_meta_analyses', lambda **kwargs: ['999'])
    details = {'pmid': '999', 'title': 'Clinical review', 'target_meta_pub_date': '2024-06-15'}
    monkeypatch.setattr(core, 'get_paper_details', lambda pmid: details)
    monkeypatch.setattr(core.ollama, 'list', lambda: {'models': [{'model': 'qwen2.5:14b', 'digest': cfg['llm']['expected_digest']}]})
    verifier = Mock()
    verifier.target.return_value = {'decision': 'accept'}
    monkeypatch.setattr(builder, 'ScopeVerifier', lambda *args: verifier)

    def process(meta_id, pmid, collection_report, **kwargs):
        collection_report.update(target_pmid=pmid, positive_count=3, accepted_negatives=27,
                                 stop_reason='ratio_target_met', negative_shortfall=0)
        return [[meta_id] + [''] * (len(core.CSV_HEADER) - 2) + [label]
                for label in [1, 1, 1] + [0] * 27]

    monkeypatch.setattr(core, 'process_meta_analysis', process)
    monkeypatch.setattr('meta_screening.quality_audit.audit_rows', lambda *args: {'passed': True})

    def split(**kwargs):
        out = kwargs['out_dir']
        for name, labels in [('train', ['1', '0', '0']), ('validation', ['1', '0']), ('test', ['1', '0'])]:
            pd.DataFrame({'meta_id': [name] * len(labels), 'label': labels}).to_csv(out / f'{name}_clean.csv', index=False)
        return {}

    monkeypatch.setattr('meta_screening.prepare_dataset.prepare_dataset', split)
    args = {'cfg': cfg, 'output_file': tmp_path / 'raw.csv', 'split_dir': tmp_path / 'splits',
            'num_per_topic': 1500, 'overwrite': False}
    report = builder.build_dataset(**args)
    assert report['negative_collection']['retained_negative_count'] == 27
    assert report['expansion_size_check']['clean_pairs'] == 7
    assert report['expansion_size_check']['positive_count'] == 3
    assert not report['expansion_size_check']['minimum_pairs_met']
    ledger = ProgressLedger(tmp_path / 'splits/checkpoint/progress.jsonl')
    assert ledger.get('999')['negative_collection']['accepted_negatives'] == 27
    monkeypatch.setattr(core, 'process_meta_analysis', Mock(side_effect=AssertionError('must not reprocess')))
    resumed = builder.build_dataset(**args)
    assert resumed['negative_collection'] == report['negative_collection']
