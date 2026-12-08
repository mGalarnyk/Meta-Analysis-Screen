import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

from meta_screening import retrieval_core as core
from meta_screening.dataset_builder import _title_gate_diagnostics
from meta_screening.generation_quality import (
    BuildAudit,
    ScopeVerifier,
    concept_query,
    source_defined_aliases,
    validate_profile_groups,
)
from meta_screening.ordered_article import PARSER_VERSION
from meta_screening.text_fields import add_merged_text_fields


def article(body, back="", extra_front="", floats=""):
    return (f'<article article-type="research-article"><front><article-meta>'
            f'<article-id pub-id-type="pmid">123</article-id><article-id pub-id-type="pmc">456</article-id>'
            f'<title-group><article-title>A useful paper</article-title></title-group>'
            f'<abstract><p>The entire abstract is retained here.</p></abstract>{extra_front}'
            f'</article-meta></front><body>{body}</body><back>{back}</back>{floats}</article>').encode()


def test_full_text_keeps_other_between_methods_and_results():
    parsed = core._parse_pmc_article(article(
        '<p>Opening introduction without a heading.</p>'
        '<sec><title>Methods</title><p>Methods first.</p></sec>'
        '<sec><title>Honey and antioxidant activity</title><p>Thematic middle.</p></sec>'
        '<sec><title>Results</title><p>Results last.</p></sec>'
        '<sec><title>Conclusions and limitations</title><p>Done.</p></sec>'
    ))
    full = parsed['full_text']
    assert full.index('Opening') < full.index('Methods first') < full.index('Thematic middle') < full.index('Results last') < full.index('Done.')
    assert 'Opening' in parsed['introduction']
    assert 'Thematic middle' in parsed['other']
    assert 'Done.' in parsed['conclusion']  # no short-section deletion
    assert 'Done.' not in parsed['discussion']


def test_nested_sections_inherit_context_without_duplicate_content():
    parsed = core._parse_pmc_article(article(
        '<sec><title>Methods</title><p>Overview.</p>'
        '<sec><title>Participants</title><p>Enrolled people.</p></sec>'
        '<sec><title>Results</title><p>Explicit nested result.</p></sec></sec>'
    ))
    assert 'Enrolled people.' in parsed['methods']
    assert 'Explicit nested result.' in parsed['results']
    assert parsed['full_text'].count('Enrolled people.') == 1
    assert parsed['full_text'].count('Explicit nested result.') == 1


def test_front_notes_and_ancillary_body_keep_position_and_consistent_bucket():
    xml = article('<sec><title>Methods</title><p>Study procedure.</p>'
                  '<funding-group><p>Funding note.</p></funding-group><p>Procedure continues.</p></sec>')
    xml = xml.replace(b'<abstract>', b'<author-notes><p>Front correspondence.</p></author-notes><abstract>')
    parsed = core._parse_pmc_article(xml)
    assert parsed['full_text'].index('Front correspondence.') < parsed['full_text'].index('The entire abstract')
    assert parsed['full_text'].index('Study procedure.') < parsed['full_text'].index('Funding note.') < parsed['full_text'].index('Procedure continues.')
    assert 'Funding note.' in parsed['other'] and 'Funding note.' not in parsed['methods']


def test_explicit_line_breaks_do_not_merge_scientific_values():
    parsed = core._parse_pmc_article(article('<p>First<break/>second.</p>'
        '<table-wrap><table><tr><td>10<break/>20</td></tr></table></table-wrap>'))
    assert 'First second.' in parsed['full_text']
    assert '10 20' in parsed['full_text'] and '1020' not in parsed['full_text']


def test_nested_license_links_are_retained_without_changing_article_text():
    license_xml = ('<permissions><license xmlns:xlink="http://www.w3.org/1999/xlink">'
                   '<license-p>This article is licensed under '
                   '<ext-link xlink:href="https://creativecommons.org/licenses/by/4.0/">CC BY</ext-link>.'
                   '</license-p></license></permissions>')
    body = '<p>The actual human study text.</p>'
    plain = core._parse_pmc_article(article(body))
    licensed = core._parse_pmc_article(article(body, extra_front=license_xml))
    assert licensed['full_text'] == plain['full_text']
    assert licensed['_parse_audit']['licenses'] == [{
        'text': 'This article is licensed under CC BY.',
        'url': 'https://creativecommons.org/licenses/by/4.0/', 'type': '',
    }]


@pytest.mark.parametrize('url', ['https://creativecommons.org/licenses/by/4.0/',
                               'https://creativecommons.org/licenses/by-nc/4.0/'])
def test_ali_license_ref_keeps_explicit_url_and_article_text(url):
    license_xml = ('<permissions><license xmlns:ali="http://www.niso.org/schemas/ali/1.0/">'
                   f'<ali:license_ref specific-use="textmining">{url}</ali:license_ref>'
                   '<license-p>The publisher license statement.</license-p></license></permissions>')
    body = '<p>Unchanged study narrative.</p>'
    plain = core._parse_pmc_article(article(body))
    licensed = core._parse_pmc_article(article(body, extra_front=license_xml))
    assert licensed['full_text'] == plain['full_text']
    assert licensed['_parse_audit']['licenses'][0]['url'] == url
    # Restricted URLs stay restricted metadata; extraction never rewrites them as CC BY.
    assert licensed['_parse_audit']['parser_version'] == PARSER_VERSION


def test_formula_alternatives_keep_one_expression_without_latex_preamble():
    xml = article(
        '<p>Index: <inline-formula><alternatives>'
        r'<tex-math>\documentclass{minimal}\begin{document}$\frac{x}{y}$\end{document}</tex-math>'
        '<m:math xmlns:m="http://www.w3.org/1998/Math/MathML"><m:mfrac>'
        '<m:mi>x</m:mi><m:mi>y</m:mi></m:mfrac></m:math>'
        '<inline-graphic href="eq.gif"/></alternatives></inline-formula> applies.</p>'
    )
    parsed = core._parse_pmc_article(xml)
    assert r'Index: $\frac{x}{y}$ applies.' in parsed['full_text']
    assert parsed['_parse_audit']['missing_source_blocks'] == []
    legacy = core._parse_pmc_article(xml, parser_version="ordered-jats-v2.1")
    assert r'\documentclass' in legacy['full_text']
    assert r'\end{document}xy applies.' in legacy['full_text']


def test_mathml_only_formula_preserves_fraction_structure_and_following_prose():
    parsed = core._parse_pmc_article(article(
        '<p>Ratio: <inline-formula><m:math xmlns:m="http://www.w3.org/1998/Math/MathML">'
        '<m:mfrac><m:mn>1</m:mn><m:mn>2</m:mn></m:mfrac></m:math></inline-formula> is half.</p>'
    ))
    assert ':mfrac>' in parsed['full_text']
    assert parsed['full_text'].count(' is half.') == 1
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_collective_and_transliterated_author_names_are_read_from_jats():
    parsed = core._parse_pmc_article(article('<p>Body.</p>', extra_front=(
        '<contrib-group><contrib contrib-type="author"><collab>Trialists’ Collaboration'
        '<contrib-group><contrib><name><surname>Member</surname></name></contrib></contrib-group>'
        '</collab></contrib><contrib contrib-type="author"><name-alternatives>'
        '<name xml:lang="zh"><surname>王</surname><given-names>阳洋</given-names></name>'
        '<name><surname>WANG</surname><given-names>Yangyang</given-names></name>'
        '</name-alternatives></contrib><contrib contrib-type="editor"><name><surname>Editor</surname>'
        '</name></contrib></contrib-group>'
    )).replace(b'<article ', b'<article xml:lang="en" '))
    assert parsed['authors'] == 'Trialists’ Collaboration; WANG Yangyang'


def test_numbered_study_limitations_are_extracted_as_discussion():
    parsed = core._parse_pmc_article(article(
        '<sec><title>5.2. Study limitations</title><p>Single-centre study.</p></sec>'
    ))
    assert 'Single-centre study.' in parsed['discussion']
    assert 'Single-centre study.' not in parsed['other']


def test_review_materials_identify_topics_titles_and_labels_without_human_judgments(tmp_path):
    from meta_screening.quality_pilot import REVIEW_FIELDS, write_review_materials
    sample = pd.DataFrame([{
        'topic_id': 'cardio_oncology', 'topic_name': 'Cardio-oncology', 'meta_id': '4',
        'target_meta_pmid': '100', 'target_meta_title': 'Review title', 'pmid': '200',
        'title': 'Candidate <title>', 'label': '0', 'pmcid': '300',
        'research_question': 'The target question?', 'topic_research_question': 'Topic scope?',
        'pub_date': '2020-01-01', 'pub_date_precision': 'day', 'target_meta_pub_date': '2024-01-01',
        'full_text': 'First.\n\nLast.', **{k: '' for k in core.SECTION_KEYS},
    }], index=[17])
    write_review_materials(sample, tmp_path / 'review', BuildAudit(tmp_path / 'audit'))
    written = pd.read_csv(tmp_path / 'review/adjudication.csv', dtype=str, keep_default_na=False)
    assert written.iloc[0]['review_id'] == '1'
    for field in ['topic_id', 'topic_name', 'target_meta_title', 'title', 'label', 'research_question']:
        assert written.iloc[0][field] == sample.iloc[0][field]
    assert written[REVIEW_FIELDS].eq('').all().all()
    document = (tmp_path / 'review/review.html').read_text()
    assert 'Candidate &lt;title&gt;' in document
    assert 'First.\n\nLast.' in document
    assert 'Cardio-oncology (cardio_oncology)' in document


def test_back_matter_and_captions_retained_bibliography_excluded():
    parsed = core._parse_pmc_article(article(
        '<sec><title>Introduction</title><p>Read figure <xref rid="f1">1</xref>.</p>'
        '<p>Next paragraph.</p></sec>',
        back='<ack><p>Thank you.</p></ack><sec><title>Disclosures</title><p>No conflicts.</p></sec>'
             '<ref-list><ref><mixed-citation>Excluded bibliography.</mixed-citation></ref></ref-list>',
        floats='<floats-group><fig id="f1"><label>Figure 1</label><caption><p>Useful caption.</p></caption>'
               '<graphic href="binary-image"/></fig></floats-group>'
    ))
    full = parsed['full_text']
    assert full.index('Read figure') < full.index('Useful caption') < full.index('Next paragraph')
    assert full.count('Useful caption') == 1
    assert 'Thank you.' in parsed['other'] and 'No conflicts.' in parsed['other']
    assert 'Excluded bibliography' not in full and 'binary-image' not in full


def test_figure_caption_encoded_as_statement_is_retained():
    parsed = core._parse_pmc_article(article('<sec><title>Results</title>'
        '<fig id="F1"><label>Figure 1</label><graphic href="figure.jpg"/>'
        '<statement><p>Flowchart diagram depicting the inclusion process.</p></statement></fig></sec>'))
    assert 'Flowchart diagram depicting the inclusion process.' in parsed['full_text']
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_figure_description_paragraphs_outside_caption_are_retained():
    parsed = core._parse_pmc_article(article('<fig><caption><title>Mechanism.</title></caption>'
        '<graphic href="figure.jpg"/><p>Description outside caption.</p><p>Attribution.</p></fig>'))
    assert 'Mechanism.' in parsed['full_text']
    assert 'Description outside caption.' in parsed['full_text']
    assert 'Attribution.' in parsed['full_text']
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_table_paragraph_with_nested_list_has_readable_boundaries_and_coverage():
    parsed = core._parse_pmc_article(article('<table-wrap><table><tr><td><p>Events:'
        '<list><list-item><p>Heart failure.</p></list-item><list-item><p>Arrhythmia.</p></list-item></list>'
        '</p></td></tr></table></table-wrap>'))
    assert 'Events: Heart failure. Arrhythmia.' in parsed['full_text']
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_combined_section_retained_once_and_merged_view_has_source_order():
    parsed = core._parse_pmc_article(article(
        '<sec><title>Conclusions</title><p>Conclusion first.</p></sec>'
        '<sec><title>Discussion and conclusion</title><p>Combined later.</p></sec>'
    ))
    assert parsed['full_text'].count('Combined later.') == 1
    assert parsed['discussion_conclusion'].index('Conclusion first') < parsed['discussion_conclusion'].index('Combined later')


def test_finalization_preserves_full_text_and_removes_no_tables():
    source = 'Beginning.\n\nThematic middle.\n\nResults.\n\nDisclosures.'
    frame = pd.DataFrame([{'title': 'Paper', 'abstract': 'Abstract', 'full_text': source,
                           'results': 'Results.', 'other': 'Thematic middle.\n\nDisclosures.',
                           'full_text_no_tables': 'obsolete', 'full_text_no_tables_llama3_tokens': 9}])
    for _ in range(2):
        frame = add_merged_text_fields(frame)
    assert frame.iloc[0]['full_text'] == source
    assert not any('no_tables' in c for c in frame.columns)
    assert frame.iloc[0]['full_text_chars'] == len(source)


def test_cannot_recover_source_order_from_legacy_buckets():
    with pytest.raises(ValueError, match='Reparse source XML'):
        add_merged_text_fields(pd.DataFrame([{'abstract': 'text', 'other': 'text'}]))


def test_acceptance_date_is_not_publication_date():
    parsed = core._parse_pmc_article(article('<p>Body.</p>', extra_front=
        '<history><date date-type="accepted"><year>2018</year><month>3</month><day>4</day></date></history>'))
    assert parsed['pub_date'] == ''


def test_earliest_publication_date_wins_not_date_type_rank():
    parsed = core._parse_pmc_article(article('<p>Body.</p>', extra_front=
        '<pub-date pub-type="ppub"><year>2020</year><month>1</month><day>1</day></pub-date>'
        '<pub-date pub-type="epub"><year>2021</year><month>1</month><day>1</day></pub-date>'))
    assert parsed['pub_date'] == '2020-01-01'


def test_electronic_collection_date_is_not_publication_evidence():
    xml = article('<p>Body.</p>', extra_front=
        '<pub-date date-type="pub" publication-format="electronic" iso-8601-date="2026-09-29"/>'
        '<pub-date date-type="collection" publication-format="electronic"><year>2026</year></pub-date>')
    parsed = core._parse_pmc_article(xml)
    assert parsed['pub_date'] == '2026-09-29'
    assert parsed['pub_date_precision'] == 'day'
    assert [item['dtype'] for item in parsed['_date_evidence']['candidates']] == ['pub electronic']

    preserved = core._parse_pmc_article(xml, parser_version="ordered-jats-v2.3")
    assert preserved['pub_date'] == '2026-01-01'


@pytest.mark.parametrize('event', ['collection', 'corrected', 'accepted', 'received'])
def test_explicit_nonpublication_event_cannot_be_promoted_by_media_format(event):
    xml = article('<p>Body.</p>', extra_front=(
        f'<pub-date date-type="{event}" publication-format="online" iso-8601-date="2026-09-29"/>'))
    assert core._parse_pmc_article(xml)['pub_date'] == ''


def test_nested_article_ids_cannot_replace_primary_identity():
    parsed = core._parse_pmc_article(article('<p>Body.</p>', back=
        '<ref-list><ref><article-id pub-id-type="pmid">999</article-id></ref></ref-list>'))
    assert parsed['pmid'] == '123'


@pytest.mark.parametrize('topic,title', [
    ('cardio_oncology', 'Immune checkpoint inhibitors for gastric cancer survival'),
    ('pharmacology', 'Dose-response effects of screen time on academic performance'),
    ('preventive_cardiology_risk', 'Breast cancer incidence risk prediction models'),
])
def test_audit_topic_near_misses_fail_required_concept_groups(topic, title):
    cfg = yaml.safe_load(Path('configs/cardiology_three_topic.yaml').read_text())
    definition = next(t for t in cfg['topics'] if t['topic_id'] == topic)
    assert not _title_gate_diagnostics(definition, title)['accepted']


def verifier(tmp_path, response):
    topic = {'topic_id': 'cardio_oncology', 'scope_policy': {'include': 'Cancer and cardiovascular'},
             'required_concept_groups': [['cancer'], ['cardiovascular', 'cardiotoxicity']]}
    call = Mock(return_value=json.dumps(response))
    return ScopeVerifier(topic, call, None, 'model', BuildAudit(tmp_path)), call


def test_hallucinated_acceptance_quote_fails_closed(tmp_path):
    gate, _ = verifier(tmp_path, {'decision': 'accept', 'reason': 'fits',
                                'evidence': [{'source': 'target', 'quote': 'An invented cardiovascular outcome'}]})
    result = gate.target({'pmid': '1', 'title': 'Cancer efficacy meta-analysis', 'abstract': 'Tumour survival only.'})
    assert result['decision'] == 'uncertain'
    assert result['reason'] == 'unsupported_acceptance'


def test_candidate_label_is_never_in_verifier_prompt(tmp_path):
    gate, call = verifier(tmp_path, {'decision': 'reject', 'reason': 'unrelated', 'evidence': []})
    gate.candidate({'pmid': '1', 'title': 'Review title', 'abstract': 'Review abstract'},
                   {'question': 'Grounded question?', 'query_groups': [['cancer'], ['cardiotoxicity']]},
                   {'pmid': '2', 'title': 'Candidate', 'abstract': 'Text', 'label': 1})
    assert '"label"' not in call.call_args.args[0]


def test_broadening_keeps_every_essential_question_anchor(tmp_path):
    gate, _ = verifier(tmp_path, {})
    profile = {'query_groups': [['trastuzumab'], ['heart failure'], ['adults']]}
    query = gate.query(profile, broaden=True)
    assert query != gate.query(profile)
    # Any two of three source-grounded groups can retrieve a candidate.
    # The verifier still receives all three groups.
    assert '("trastuzumab"[Title/Abstract]) AND ("adults"[Title/Abstract])' in query
    assert all(term in query for term in ['cancer', 'cardiovascular', 'trastuzumab', 'heart failure'])
    assert 'adults' in query


def test_query_groups_cannot_replace_named_biomarker_with_generic_protein():
    with pytest.raises(ValueError, match='generic substitute'):
        validate_profile_groups([['coronary', 'artery'], ['calcification'], ['protein', 'CRP']],
                                'C-reactive protein and coronary artery calcification')
    validate_profile_groups([['C-reactive protein', 'CRP'], ['coronary artery calcification', 'CAC']],
                            'C-reactive protein and coronary artery calcification')


def test_background_mention_cannot_rescue_unsupported_candidate_evidence(tmp_path):
    gate, _ = verifier(tmp_path, {'decision': 'accept', 'reason': 'Both concern coronary risk',
        'evidence': [{'source': 'target', 'sentence': 0}, {'source': 'candidate', 'sentence': 2}],
        'concepts': {'0': {'status': 'background_only', 'sentences': [1]},
                     '1': {'status': 'central', 'sentences': [2]}}})
    result = gate.candidate(
        {'pmid': '1', 'title': 'C-reactive protein and coronary artery calcification.'},
        {'question': 'Is CRP associated with coronary artery calcification?',
         'query_groups': [['C-reactive protein', 'CRP'], ['coronary artery calcification', 'CAC']]},
        {'pmid': '2', 'title': 'Cortisol and coronary artery calcification.',
         'abstract': 'C-reactive protein is an established biomarker. We examined cortisol and coronary artery calcification.'})
    assert result['decision'] == 'uncertain'
    assert result['reason'] == 'noncentral_required_concept'


def test_specific_drug_can_support_class_concept_with_cited_evidence(tmp_path):
    gate, call = verifier(tmp_path, {'decision': 'accept', 'reason': 'Drug class member studied',
        'evidence': {'target': [0], 'candidate': [0]},
        'population': {'status': 'human', 'sentences': [0]},
        'concepts': {'0': {'status': 'central', 'sentences': [0]},
                     '1': {'status': 'central', 'sentences': [0]}}})
    result = gate.candidate({'pmid': '1', 'title': 'Beta-blockers prevent anthracycline-induced cardiotoxicity.'},
        {'question': 'Do beta-blockers prevent anthracycline-induced cardiotoxicity?',
         'query_groups': [['beta-blockers'], ['anthracycline-induced cardiotoxicity']]},
        {'pmid': '2', 'title': 'Carvedilol prevents LVEF decline during doxorubicin treatment in patients.'})
    assert result['decision'] == 'accept'
    assert result['concepts']['0']['quotes'] == ['Carvedilol prevents LVEF decline during doxorubicin treatment in patients.']
    call.assert_called_once()


def test_server_context_exhaustion_cannot_return_accepted_json(monkeypatch):
    monkeypatch.setattr(core.ollama, 'chat', lambda **kwargs: {
        'message': {'content': '{"decision":"accept"}'}, 'prompt_eval_count': 8100, 'done_reason': 'stop'})
    assert core.call_llama3('test', json_output=True) == ''


def test_matching_later_print_date_cannot_validate_earlier_wrong_date(tmp_path, monkeypatch):
    gate, call = verifier(tmp_path, {})
    monkeypatch.setattr(core, 'get_paper_details', lambda *a, **k: {
        'title': 'Same paper', 'target_meta_pub_date': '2025-01-01', 'target_meta_pub_date_ceiling': '2025-01-01'})
    sections = {'pmid': '1', 'title': 'Same paper', 'pub_date': '2020-01-01', 'pub_date_precision': 'day',
                '_date_evidence': {'candidates': [
                    {'year': '2020', 'month': '1', 'day': '1', 'precision': 'day'},
                    {'year': '2025', 'month': '1', 'day': '1', 'precision': 'day'}]}}
    assert not core._quality_candidate(sections, {'pmid': '2', 'target_meta_pub_date': '2024-01-01'}, {}, gate)
    call.assert_not_called()


def test_target_earlier_pmc_publication_tightens_temporal_boundary(tmp_path, monkeypatch):
    gate, _ = verifier(tmp_path, {})
    monkeypatch.setattr(core, '_oa_index_loaded', True)
    monkeypatch.setattr(core, '_oa_index', {'123': '456'})
    monkeypatch.setattr(core, '_efetch_pmc_batch', lambda *a, **k: article('<p>Body</p>', extra_front=
        '<pub-date pub-type="epub"><year>2023</year><month>12</month><day>1</day></pub-date>'))
    details = {'pmid': '123', 'target_meta_pub_date': '2024-02-01',
               'target_meta_pub_date_ceiling': '2024-02-01', 'target_meta_pub_date_precision': 'day'}
    assert core._quality_target_dates(details, gate)
    assert details['target_meta_pub_date'] == '2023-12-01'
    assert details['target_meta_pub_date_source'] == 'PMC_PUBLICATION'
    assert not core._candidate_is_temporally_valid({'pub_date': '2024-01-01', 'pub_date_precision': 'day'},
                                                  target_boundary=details['target_meta_pub_date'], cited=True)[0]


def test_source_defined_acronym_supports_exact_concept_without_invention():
    groups = [['coronary artery calcification']]
    assert source_defined_aliases(groups, 'Coronary artery calcification (CAC) was measured.') == [
        ['coronary artery calcification', 'CAC']]
    assert groups == [['coronary artery calcification']]
    assert source_defined_aliases(groups, 'Coronary artery calcification (baseline) was measured.') == groups


def test_question_check_accepts_singleton_group_format_and_deduplicates_aliases(tmp_path):
    responses = [
        json.dumps({
            "question": "Do anthracyclines increase heart failure?",
            "population": "",
            "exposure": "anthracyclines",
            "outcome": "heart failure",
            "query_groups": [["anthracyclines", "Anthracyclines"], ["heart failure", "HF", "HF"]],
        }),
        '{"decision":"accept","reason":"Supported","evidence":{"target":[0]}}',
    ]
    prompts = []

    def provider(prompt, **kwargs):
        prompts.append(prompt)
        return responses.pop(0)

    verifier = ScopeVerifier({"topic_id": "cardio_oncology"}, provider, None, "mock", BuildAudit(tmp_path))
    profile = verifier.profile({
        "pmid": "1", "title": "Anthracyclines and heart failure (HF) in adults.", "abstract": "",
    })
    assert profile["query_groups"] == [["anthracyclines"], ["heart failure", "HF"]]
    assert "A one-term group is valid" in prompts[1]
    assert "source-defined abbreviation" in prompts[1]


def test_schema_constrained_evidence_mapping_is_resolved(tmp_path):
    gate, call = verifier(tmp_path, {'decision': 'accept', 'reason': 'fits', 'evidence': {'target': [0]},
                                  'population': {'status': 'human', 'sentences': [0]}})
    result = gate.target({'pmid': '1', 'title': 'Cardio-oncology meta-analysis.'})
    assert result['decision'] == 'accept'
    assert result['evidence'][0]['quote'] == 'Cardio-oncology meta-analysis.'
    assert call.call_args.kwargs['json_schema']['properties']['evidence']['required'] == ['target']


def test_generated_query_cannot_inject_pubmed_syntax():
    with pytest.raises(ValueError):
        concept_query([['cancer"[All Fields] OR everything']])


def test_quoted_biomedical_abbreviation_can_contain_parentheses():
    term = 'sodium-glucose co-transporter-2 (SGLT2) inhibitors'
    validate_profile_groups([[term], ['anthracycline therapy']], term + ' during anthracycline therapy')
    assert concept_query([[term]]) == '("' + term + '"[Title/Abstract])'
    with pytest.raises(ValueError):
        concept_query([[term + '" OR (Humans[MeSH Terms])']])


@pytest.mark.parametrize('population', [None, {'status': 'non_human', 'sentences': [0]},
                                      {'status': 'human', 'sentences': []},
                                      {'status': 'human', 'sentences': [999]}])
def test_candidate_requires_supported_human_population(tmp_path, population):
    response = {'decision': 'accept', 'reason': 'Concepts match',
                'evidence': {'target': [0], 'candidate': [0]},
                'concepts': {'0': {'status': 'central', 'sentences': [0]},
                             '1': {'status': 'central', 'sentences': [0]}}}
    if population is not None:
        response['population'] = population
    gate, call = verifier(tmp_path, response)
    result = gate.candidate({'pmid': '1', 'title': 'Cancer immunotherapy cardiotoxicity in patients.'},
        {'question': 'What is immunotherapy cardiotoxicity?', 'query_groups': [['immunotherapy'], ['cardiotoxicity']]},
        {'pmid': '2', 'title': 'Humanized mouse experiments of immunotherapy cardiotoxicity.'})
    assert result['decision'] == 'uncertain'
    assert result['reason'] in {'human_population_not_supported', 'unsupported_population_evidence'}
    prompt = call.call_args.args[0]
    assert 'Topic policy:' in prompt
    assert 'humanized mouse experiments do not qualify' in prompt
    assert '"label"' not in prompt


def test_mixed_study_can_pass_with_actual_human_component_evidence(tmp_path):
    gate, _ = verifier(tmp_path, {'decision': 'accept', 'reason': 'Human outcomes studied',
        'evidence': {'target': [0], 'candidate': [1]},
        'concepts': {'0': {'status': 'central', 'sentences': [1]},
                     '1': {'status': 'central', 'sentences': [1]}},
        'population': {'status': 'mixed_human', 'sentences': [1]}})
    result = gate.candidate({'pmid': '1', 'title': 'Anthracycline cardiotoxicity in patients.'},
        {'question': 'What is anthracycline cardiotoxicity?', 'query_groups': [['anthracycline'], ['cardiotoxicity']]},
        {'pmid': '2', 'title': 'A translational study of myocardial injury.',
         'abstract': 'We measured anthracycline cardiotoxicity in 33 breast cancer patients and 16 rats.'})
    assert result['decision'] == 'accept'
    assert result['population']['quotes'] == [
        'We measured anthracycline cardiotoxicity in 33 breast cancer patients and 16 rats.']


def test_animal_only_indexing_cannot_be_overridden_by_accepting_model(tmp_path, monkeypatch):
    gate, call = verifier(tmp_path, {'decision': 'accept'})
    monkeypatch.setattr(core, 'get_paper_details', lambda *a, **k: {
        'title': 'Humanized mouse model of cancer therapy.', 'mesh_terms': ['Animals', 'Mice'],
        'target_meta_pub_date': '2020-01-01', 'target_meta_pub_date_ceiling': '2020-01-01'})
    assert not core._quality_candidate(
        {'pmid': '1', 'title': 'Humanized mouse model of cancer therapy.',
         'pub_date': '2020-01-01', 'pub_date_precision': 'day'},
        {'pmid': '2', 'target_meta_pub_date': '2024-01-01'}, {}, gate)
    call.assert_not_called()
    event = json.loads((tmp_path / 'generation_audit.jsonl').read_text().splitlines()[-1])
    assert event['reason'] == 'candidate_indexed_non_human_only'


def test_old_cached_details_recover_species_without_mutating_snapshot(tmp_path, monkeypatch):
    audit = BuildAudit(tmp_path)
    original = {'pmid': '1', 'title': 'Animal study'}
    audit.save_source('details', ['1', False], json.dumps(original))
    audit.save_source('pubmed', '1', json.dumps({'MH': ['Animals', 'Mice']}))
    monkeypatch.setattr(core, 'BUILD_AUDIT', audit)
    details = core.get_paper_details('1', include_references=False)
    assert details['mesh_terms'] == ['Animals', 'Mice']
    assert json.loads(audit.load_source('details', ['1', False])) == original


def test_priority_run_provides_only_target_identities_for_revalidation(tmp_path):
    from meta_screening.quality_pilot import load_priority_targets
    (tmp_path / 'state.json').write_text(json.dumps({'accepted': [
        {'topic_id': 'a', 'pmid': '123', 'meta_id': 9, 'label': 1},
        {'topic_id': 'a', 'pmid': '123', 'meta_id': 9}]}))
    targets, digest = load_priority_targets(tmp_path, ['a', 'b'])
    assert targets == {'a': ['123'], 'b': []}
    assert len(digest) == 64
    with pytest.raises(ValueError, match='Invalid priority'):
        load_priority_targets(tmp_path, ['b'])


def test_malformed_verifier_response_is_uncertain(tmp_path):
    gate, call = verifier(tmp_path, {})
    call.return_value = 'not JSON'
    assert gate.target({'pmid': '1', 'title': 'Review'})['decision'] == 'uncertain'


def test_inline_display_object_keeps_both_sides_of_paragraph_in_order():
    parsed = core._parse_pmc_article(article('<sec><title>Results</title><p>Before.'
        '<table-wrap><label>Table 1</label><caption><p>Caption.</p></caption>'
        '<table><tr><th>Value</th></tr><tr><td>42</td></tr></table></table-wrap>'
        'After.</p></sec>'))
    full = parsed['full_text']
    assert full.index('Before.') < full.index('Table 1') < full.index('After.')
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_table_wrap_with_multiple_tables_keeps_all_panels():
    parsed = core._parse_pmc_article(article('<sec><title>Results</title><table-wrap>'
        '<label>Table 1</label><table><tr><td><p>First panel.</p></td></tr></table>'
        '<table><tr><td><p>Second panel.</p></td></tr></table></table-wrap></sec>'))
    assert parsed['full_text'].index('First panel.') < parsed['full_text'].index('Second panel.')
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_image_only_table_cannot_silently_pass_complete_text_gate():
    xml = article('<p>' + 'Substantive study text. ' * 50 + '</p>'
        '<table-wrap><label>Table 1</label><graphic href="table.jpg"/></table-wrap>')
    xml = xml.replace(b'The entire abstract is retained here.', b'An informative abstract. ' * 10)
    parsed = core._parse_pmc_article(xml)
    assert '[TABLE: Table 1]' in parsed['full_text']
    assert not core._is_usable(parsed)


def test_nested_table_cells_are_retained_once():
    parsed = core._parse_pmc_article(article('<table-wrap><table><tr><td>Outer cell.'
        '<table><tr><td>Nested value.</td></tr></table></td></tr></table></table-wrap>'))
    assert parsed['full_text'].count('Outer cell.') == 1
    assert parsed['full_text'].count('Nested value.') == 1


def test_non_section_container_heading_is_preserved():
    parsed = core._parse_pmc_article(article('<list><title>Summary points</title>'
                                           '<list-item><p>Important point.</p></list-item></list>'))
    assert 'Summary points' in parsed['full_text']
    assert parsed['_parse_audit']['missing_source_blocks'] == []


def test_parser_recovers_source_heading_aliases_and_keeps_pinned_previous_output():
    xml = article(
        '<sec><title>2.1. Data sources and search strategy</title><p>We searched PubMed.</p></sec>'
        '<sec><title>Key findings</title><p>Five trials were eligible.</p></sec>'
        '<sec><title>Implications for practice</title><p>The effect may be small.</p></sec>'
    )
    current = core._parse_pmc_article(xml)
    previous = core._parse_pmc_article(xml, parser_version="ordered-jats-v2.2")
    assert "We searched PubMed." in current["methods"]
    assert "Five trials were eligible." in current["results"]
    assert "The effect may be small." in current["discussion"]
    assert all(not previous[key] for key in ("methods", "results", "discussion"))
    assert previous["full_text"] == current["full_text"]
    assert current["_parse_audit"]["missing_source_blocks"] == []


def test_parser_never_moves_supplement_into_a_primary_body_ablation():
    parsed = core._parse_pmc_article(article(
        '<sec><title>Results</title><p>Main outcome.</p>'
        '<sec><title>Supporting information</title>'
        '<sec><title>Methods</title><p>Supplement procedure.</p></sec></sec></sec>'
    ))
    assert "Main outcome." in parsed["results"]
    assert "Supplement procedure." in parsed["other"]
    assert not parsed["methods"]
    assert "Supplement procedure." in parsed["full_text"]


def test_cached_source_checksum_is_enforced(tmp_path):
    audit = BuildAudit(tmp_path)
    audit.save_source('xml', ['1'], b'<article/>')
    assert audit.load_source('xml', ['1']) == b'<article/>'
    next(audit.sources.glob('*.data')).write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        audit.load_source('xml', ['1'])


def test_pilot_sampling_is_diverse_deterministic_and_both_labels():
    from meta_screening.quality_pilot import sample_review
    frame = pd.DataFrame([{'topic_id': t, 'meta_id': f'{t}-{m}', 'label': str(l), 'pmid': f'{t}-{m}-{l}-{i}'}
                          for t in ['a', 'b', 'c'] for m in range(3) for l in [0, 1] for i in range(3)])
    sample = sample_review(frame)
    assert len(sample) == 25
    assert sample.pmid.nunique() == 25
    assert sample.groupby('topic_id').meta_id.nunique().to_dict() == {'a': 3, 'b': 3, 'c': 3}
    assert sample.groupby('meta_id').label.nunique().min() == 2
    assert sample.equals(sample_review(frame))


def test_order_change_is_detected_even_when_character_counts_match():
    from meta_screening.truncation_audit import cross_check_against_raw
    raw = pd.DataFrame([{'meta_id': '1', 'pmid': '2', 'abstract': 'A', 'full_text': 'A B C'}])
    split = pd.DataFrame([{'meta_id': '1', 'pmid': '2', 'abstract': 'A', 'full_text': 'C B A'}])
    report = cross_check_against_raw(split, raw, 0.9)
    assert report.iloc[0]['possible_truncation_vs_raw']


def test_source_sentence_selection_copies_exact_evidence(tmp_path):
    gate, _ = verifier(tmp_path, {'decision': 'accept', 'reason': 'fits',
                                'population': {'status': 'human', 'sentences': [1]},
                                'evidence': [{'source': 'target', 'sentence': 1}]})
    result = gate.target({'pmid': '1', 'title': 'Cardio-oncology meta-analysis.',
                         'abstract': 'We assess cardiac toxicity of cancer therapy.'})
    assert result['decision'] == 'accept'
    assert result['evidence'][0]['quote'] == 'We assess cardiac toxicity of cancer therapy.'


def test_invalid_source_sentence_cannot_support_acceptance(tmp_path):
    gate, _ = verifier(tmp_path, {'decision': 'accept', 'reason': 'fits',
                                'evidence': [{'source': 'target', 'sentence': 900}]})
    assert gate.target({'pmid': '1', 'title': 'Cardio-oncology review.'})['decision'] == 'uncertain'


def test_article_parse_cache_reuses_only_identical_source_bytes(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET
    audit = BuildAudit(tmp_path / "quality")
    monkeypatch.setattr(core, "BUILD_AUDIT", audit)
    parse = Mock(wraps=core._parse_article_element)
    monkeypatch.setattr(core, "_parse_article_element", parse)
    first = ET.fromstring(article('<p>' + 'body text ' * 80 + '</p>'))
    a = core._cached_parse_article(first)
    a["title"] = "Caller mutation"
    b = core._cached_parse_article(first)
    assert b["title"] == "A useful paper"
    assert parse.call_count == 1
    changed = ET.fromstring(article('<p>' + 'different body ' * 80 + '</p>'))
    assert core._cached_parse_article(changed)["full_text"] != b["full_text"]
    assert parse.call_count == 2


def test_missing_required_title_is_rejected_before_model_inference(tmp_path,monkeypatch):
    xml=article('<p>'+'source body '*100+'</p>').replace(b'<article-title>A useful paper</article-title>',b'')
    audit=BuildAudit(tmp_path/'quality')
    monkeypatch.setattr(core,'BUILD_AUDIT',audit)
    monkeypatch.setattr(core,'_resolve_pmc_id',lambda _: '456')
    monkeypatch.setattr(core,'_efetch_pmc_batch',lambda *a,**k:xml)
    monkeypatch.setattr(core,'_is_usable',lambda _:True)
    assert core._fetch_sections_for_pmids(['123'],set())=={}
    events=[json.loads(line) for line in (audit.directory/'generation_audit.jsonl').read_text().splitlines()]
    assert any(e.get('reason')=='missing_required_source_fields' and e['fields']==['title'] for e in events)
