"""Frozen PubMed retrieval queries for the three topic corpora.

One file per topic. The publication-date filter is appended at runtime by
``meta_screening.dataset_builder._with_target_date_filter`` using
``dataset.target_meta_cutoff`` from the YAML config, so these files contain
the term block only.
"""
