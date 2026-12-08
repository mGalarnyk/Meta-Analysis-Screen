# Prompt reference

[Dataset construction](#dataset-construction) · [Screening](#screening) ·
[Parser review](#parser-review) · [PubMed topic queries](../src/meta_screening/queries/)

The package loads the prompt text linked below. The run configuration selects
the generation model. The screening command uses the specified model server
and records the screening prompt hash.

## Dataset construction

The builder uses the target review's title and abstract to generate a
research question and query concepts. It checks target scope, question
fidelity, and candidate scope against source evidence. The builder assigns
citation labels from the checked bibliography after verification.

| Purpose | Prompt resource |
|---|---|
| Shared verification instructions | [System](../src/meta_screening/prompts/scope_v2_system.txt) |
| Target scope | [Target](../src/meta_screening/prompts/scope_v2_target.txt) |
| Research question and search concepts | [Profile](../src/meta_screening/prompts/scope_v2_profile.txt) |
| Source grounding of question and concepts | [Question fidelity](../src/meta_screening/prompts/scope_v2_question_fidelity.txt) |
| Candidate scope | [Candidate](../src/meta_screening/prompts/scope_v2_candidate.txt) |
| Required concepts, population and evidence | [Concepts](../src/meta_screening/prompts/scope_v2_concepts.txt), [population](../src/meta_screening/prompts/scope_v2_population.txt), [evidence](../src/meta_screening/prompts/scope_v2_evidence.txt) |

The [three-topic configuration](../configs/cardiology_three_topic.yaml)
contains the PubMed target-review queries and scope rules. The
[generation verifier](../src/meta_screening/generation_quality.py) renders
candidate searches from the generated concepts and broadens them when
needed. It validates the required JSON fields and cited source sentences.
See the [construction methods](METHODOLOGY.md) for the retrieval workflow.

## Screening

The [screening prompt](../src/meta_screening/prompts/screening.txt) receives
the review question, review title, and a selected view of the candidate.
Its response is a JSON object with one integer field, `label`. A 1 means
retain for human screening. A 0 means exclude under the evidence supplied.
The inference runner handles preparation and token budgets. See
[section-aware inference](INFERENCE.md) for supported inputs and evaluation.

## Parser review

The [parse-quality prompt](../src/meta_screening/prompts/parse_quality.txt)
supports a model-based check of section fields against extracted full text.
Use the source XML and parser receipts for definitive text comparisons.
See [parser validation](PARSER_REPAIR.md).
