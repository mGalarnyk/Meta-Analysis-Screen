"""Check the additional human-review sample on skewed, overlapping pools."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    'generation_review', Path(__file__).parents[1] / 'scripts/create_generation_review.py'
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_balanced_review_covers_scarce_topic_without_repeated_papers():
    rows = []
    for topic, reviews in [('large', 6), ('small', 2)]:
        for review in range(reviews):
            for label in ['0', '1']:
                for paper in range(5 if label == '0' else 2):
                    rows.append({'topic_id': topic, 'target_meta_pmid': f'{topic}-{review}',
                                 'pmid': f'{topic}-{review}-{label}-{paper}', 'label': label})
    source = pd.DataFrame(rows)
    # Repeated candidate papers in different target pairs must not be repeated.
    duplicate = source.iloc[[0]].copy()
    duplicate['target_meta_pmid'] = 'other-review'
    source = pd.concat([source, duplicate], ignore_index=True)
    result = module.balanced_review(source, per_label=12)
    assert result.label.value_counts().to_dict() == {'1': 12, '0': 12}
    assert result.pmid.nunique() == 24
    assert set(result.topic_id) == {'large', 'small'}
    assert result[result.label == '1'].target_meta_pmid.nunique() == 8
    assert result.equals(module.balanced_review(source.sample(frac=1, random_state=9), per_label=12))
    assert len(source) == len(rows) + 1


def test_balanced_review_caps_both_labels_at_available_count():
    source = pd.DataFrame([
        {'topic_id': 'topic', 'target_meta_pmid': 'target', 'pmid': str(i),
         'label': '1' if i < 3 else '0'} for i in range(10)
    ])
    result = module.balanced_review(source)
    assert result.label.value_counts().to_dict() == {'1': 3, '0': 3}
    with pytest.raises(ValueError, match='Both citation labels'):
        module.balanced_review(source[source.label == '0'])
