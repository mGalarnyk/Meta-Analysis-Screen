# PubMed target queries

[Active YAML queries](../../../configs/cardiology_three_topic.yaml) ·
[Generation and screening prompts](../../../docs/PROMPTS.md)

The builder searches PubMed for target reviews in preventive cardiology,
cardio-oncology, and pharmacology. The active queries are the
`target_meta_query` entries in the YAML. The builder adds the publication
lower bound from `dataset.target_meta_cutoff` at runtime.

The text files below are reference queries for the three topics. To change
the searches for a new build, copy the YAML, edit the relevant topic, and
pass it to `meta-screening generate` with `--config`.

| Topic | Reference query |
|---|---|
| Preventive cardiology | [preventive_cardiology.txt](preventive_cardiology.txt) |
| Cardio-oncology | [cardio_oncology.txt](cardio_oncology.txt) |
| Pharmacology | [pharmacology.txt](pharmacology.txt) |

Candidate retrieval uses the verified bibliography and a review-specific
search query. See the [construction methods](../../../docs/METHODOLOGY.md)
for how the builder retrieves and checks cited and uncited candidates.
