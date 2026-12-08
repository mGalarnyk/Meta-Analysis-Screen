"""Source-grounded scope gates. Citation labels are never model inputs.

Audits and source snapshots are companion files, not benchmark features.
"""

from __future__ import annotations

import hashlib
import json
from .io_utils import retry_transient_io
import threading
from collections import OrderedDict
from copy import deepcopy
from .execution import locked
import re
from importlib.resources import files
from pathlib import Path


def _prompt(name):
    return files("meta_screening.prompts").joinpath(name).read_text(encoding="utf-8")


QUALITY_VERSION = "scope-v2"
TEMPORAL_POLICY = "candidate_latest_on_or_before_target_earliest"


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def normalized(value):
    return " ".join(str(value).split())


def validate_profile_groups(groups, source):
    concept_query(groups)
    # These words alone cannot name a review-specific exposure/outcome. In
    # particular, protein is not a synonym for C-reactive protein, nor is
    # artery a synonym for coronary artery calcification.
    generic = {
        "protein",
        "artery",
        "disease",
        "drug",
        "drugs",
        "treatment",
        "therapy",
        "outcome",
        "outcomes",
        "risk",
        "patients",
        "adults",
        "association",
        "effects",
        "efficacy",
        "safety",
        "dose",
        "dose response",
    }
    if any(normalized(term).lower() in generic for group in groups for term in group):
        raise ValueError("Query uses a generic substitute for a specific concept")
    if any(
        normalized(group[0]).lower() not in normalized(source).lower()
        for group in groups
    ):
        raise ValueError("Query anchor is absent from the target")


def source_defined_aliases(groups, source):
    """Add only abbreviations explicitly defined next to a grounded phrase."""
    expanded = []
    for group in groups:
        terms_by_spelling = {}
        for term in group:
            terms_by_spelling.setdefault(normalized(term).casefold(), term)
        for term in tuple(terms_by_spelling.values()):
            pattern = re.escape(term) + r"\s*\(([A-Za-z][A-Za-z0-9-]{1,14})\)"
            for match in re.finditer(pattern, source, re.IGNORECASE):
                alias = match.group(1)
                if any(c.isupper() for c in alias):
                    terms_by_spelling.setdefault(alias.casefold(), alias)
        expanded.append(list(terms_by_spelling.values()))
    return expanded


def concept_query(groups):
    """Build a query from data, never execute model-provided PubMed syntax."""
    if not isinstance(groups, list) or not groups or len(groups) > 6:
        raise ValueError("Query requires one to six concept groups")
    rendered = []
    for group in groups:
        if not isinstance(group, list) or not 1 <= len(group) <= 40:
            raise ValueError("Each concept group requires 1-40 terms")
        terms = []
        for term in group:
            if not isinstance(term, str) or not re.fullmatch(
                r"[\w][\w +/().'\-]{0,100}", term.strip()
            ):
                raise ValueError("Invalid query term")
            terms.append('"' + term.strip() + '"[Title/Abstract]')
        rendered.append("(" + " OR ".join(terms) + ")")
    return " AND ".join(rendered)


class BuildAudit:
    def __init__(self, directory, source_cache_dirs=(), *, replay=False):
        self._lock = threading.RLock()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sources = self.directory / "sources"
        self.sources.mkdir(exist_ok=True)
        self.source_cache_dirs = [Path(p) / "sources" for p in source_cache_dirs]
        self.replay = replay
        self._parsed_articles = OrderedDict()
        self.parse_cache_hits = 0
        self.parse_cache_misses = 0

    @locked
    def cached_article(self, source_sha256, parse):
        if source_sha256 in self._parsed_articles:
            self.parse_cache_hits += 1
            self._parsed_articles.move_to_end(source_sha256)
            return deepcopy(self._parsed_articles[source_sha256])
        self.parse_cache_misses += 1
        result = parse()
        self._parsed_articles[source_sha256] = deepcopy(result)
        if len(self._parsed_articles) > 512:
            self._parsed_articles.popitem(last=False)
        return result

    @locked
    def record(self, event, **payload):
        path = self.directory / "generation_audit.jsonl"

        def append_record():
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"event": event, **payload}, ensure_ascii=False, default=str) + "\n")
                handle.flush()

        retry_transient_io(append_record, description=f"append generation audit {path}")

    @locked
    def save_source(self, kind, identity, content):
        if isinstance(content, str):
            content = content.encode()
        digest = hashlib.sha256(content).hexdigest()
        path = self.sources / f"{kind}-{digest}.data"
        if not path.exists():
            retry_transient_io(
                lambda: path.write_bytes(content),
                description=f"write source snapshot {path}",
            )
        index = self.sources / f"{kind}-request-{fingerprint(identity)}.json"
        retry_transient_io(
            lambda: index.write_text(
                json.dumps({"sha256": digest, "path": path.name}), encoding="utf-8"
            ),
            description=f"write source index {index}",
        )
        self.record("source", kind=kind, identity=identity, sha256=digest, path=path.name)
        return digest

    @locked
    def load_source(self, kind, identity):
        index = self.sources / f"{kind}-request-{fingerprint(identity)}.json"
        if not index.exists():
            for directory in self.source_cache_dirs:
                cached_index = directory / index.name
                if not cached_index.exists():
                    continue
                entry = json.loads(
                    retry_transient_io(
                        lambda: cached_index.read_text(encoding="utf-8"),
                        description=f"read cached source index {cached_index}",
                    )
                )
                cached_source = directory / entry["path"]
                content = retry_transient_io(
                    cached_source.read_bytes,
                    description=f"read cached source snapshot {cached_source}",
                )
                if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                    raise ValueError("Cached source checksum mismatch")
                self.save_source(kind, identity, content)
                self.record("source_cache_reuse", kind=kind, identity=identity,
                            sha256=entry["sha256"], cache_directory=str(directory))
                return content
            if self.replay:
                raise ValueError(f"Missing recorded {kind} input: {fingerprint(identity)}")
            return None
        entry = json.loads(
            retry_transient_io(
                lambda: index.read_text(encoding="utf-8"),
                description=f"read source index {index}",
            )
        )
        source = self.sources / entry["path"]
        content = retry_transient_io(
            source.read_bytes,
            description=f"read source snapshot {source}",
        )
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Cached source checksum mismatch")
        return content


class ScopeVerifier:
    def __init__(self, topic, call, cache, model, audit, settings=None):
        self.topic = topic
        self.call = call
        self.cache = cache
        self.model = model
        self.audit = audit
        self.settings = settings or {}

    def _request(
        self, stage, identity, instructions, sources, schema, response_schema=None
    ):
        prompt = (
            _prompt("scope_v2_system.txt")
            + instructions
            + (
                "\nTopic policy:\n" + json.dumps(self.topic["scope_policy"])
                if stage in {"target", "candidate", "candidate_body"}
                else ""
            )
            + "\nOutput schema/example (replace values):\n"
            + json.dumps(schema)
            + "\nSource documents:\n"
            + json.dumps(sources, ensure_ascii=False)
        )
        # Cheap preflight heuristic. call_llama3 separately checks the server's
        # actual prompt token count and completion status before returning JSON.
        if len(prompt) > 18000:
            result = {
                "decision": "uncertain",
                "reason": "evidence_exceeds_generation_budget",
            }
        else:
            key = fingerprint(
                [
                    QUALITY_VERSION,
                    stage,
                    identity,
                    self.settings,
                    sources,
                    prompt,
                    response_schema,
                ]
            )

            def invoke():
                return self.call(
                    prompt, max_retries=2, json_output=True, json_schema=response_schema
                )

            raw = (
                self.cache.get_or_call(key, prompt, self.model, invoke)
                if self.cache
                else invoke()
            )
            try:
                result = json.loads(raw)
                if not isinstance(result, dict):
                    raise TypeError("not an object")
            except (TypeError, ValueError):
                result = {"decision": "uncertain", "reason": "invalid_json"}
            self.audit.record(
                "llm_response",
                stage=stage,
                identity=identity,
                prompt_hash=fingerprint(prompt),
                sources=sources,
                response=raw,
                model=self.model,
                settings=self.settings,
            )
        return result

    def _decision(
        self,
        stage,
        identity,
        instructions,
        sources,
        required_sources,
        concept_groups=None,
        population_source=None,
    ):
        # Let the model SELECT source sentences; the program copies their exact
        # text. This avoids a correct decision failing solely because the model
        # paraphrased a quotation or inserted an ellipsis.
        catalogs = {}
        displayed = dict(sources)
        for source in required_sources:
            catalogs[source] = [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+|\n+", sources[source])
                if len(part.strip()) >= 12
            ]
            displayed[source] = "\n".join(
                f"[{i}] {part}" for i, part in enumerate(catalogs[source])
            )
        schema = {
            "decision": "accept|reject|uncertain",
            "reason": "brief reason",
            "evidence": {source: [0] for source in required_sources},
        }
        response_schema = {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["accept", "reject", "uncertain"],
                },
                "reason": {"type": "string"},
                "evidence": {
                    "type": "object",
                    "properties": {
                        source: {
                            "type": "array",
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": max(0, len(catalogs[source]) - 1),
                            },
                            "maxItems": 8,
                        }
                        for source in required_sources
                    },
                    "required": required_sources,
                    "additionalProperties": False,
                },
            },
            "required": ["decision", "reason", "evidence"],
            "additionalProperties": False,
        }
        if concept_groups:
            schema["concepts"] = {
                str(i): {
                    "status": "central|background_only|absent|uncertain",
                    "sentences": [0],
                }
                for i in range(len(concept_groups))
            }
            response_schema["properties"]["concepts"] = {
                "type": "object",
                "properties": {
                    str(i): {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": [
                                    "central",
                                    "background_only",
                                    "absent",
                                    "uncertain",
                                ],
                            },
                            "sentences": {
                                "type": "array",
                                "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": max(0, len(catalogs["candidate"]) - 1),
                                },
                                "maxItems": 4,
                            },
                        },
                        "required": ["status", "sentences"],
                        "additionalProperties": False,
                    }
                    for i in range(len(concept_groups))
                },
                "required": [str(i) for i in range(len(concept_groups))],
                "additionalProperties": False,
            }
            response_schema["required"].append("concepts")
            instructions += _prompt("scope_v2_concepts.txt")
        if population_source:
            schema["population"] = {
                "status": "human|mixed_human|non_human|uncertain",
                "sentences": [0],
            }
            response_schema["properties"]["population"] = {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["human", "mixed_human", "non_human", "uncertain"],
                    },
                    "sentences": {
                        "type": "array",
                        "maxItems": 4,
                        "items": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": max(0, len(catalogs[population_source]) - 1),
                        },
                    },
                },
                "required": ["status", "sentences"],
                "additionalProperties": False,
            }
            response_schema["required"].append("population")
            instructions += _prompt("scope_v2_population.txt").format(
                population_source=population_source.upper()
            )
        instructions += (
            _prompt("scope_v2_evidence.txt") + ", ".join(required_sources) + "."
        )
        result = self._request(
            stage, identity, instructions, displayed, schema, response_schema
        )
        if result.get("decision") not in {"accept", "reject", "uncertain"}:
            result = {"decision": "uncertain", "reason": "invalid_decision"}
        evidence = result.get("evidence", [])
        if isinstance(evidence, dict):
            evidence = [
                {"source": source, "sentence": indices}
                for source, indices in evidence.items()
            ]
        valid_sources = set()
        valid = isinstance(evidence, list)
        resolved = []
        for item in evidence if valid else []:
            if not isinstance(item, dict):
                valid = False
                break
            source, index = item.get("source"), item.get("sentence")
            indices = index if isinstance(index, list) else [index]
            if (
                not isinstance(source, str)
                or source not in catalogs
                or not indices
                or len(indices) > 8
            ):
                valid = False
                break
            for index in indices:
                if isinstance(index, str) and index.isdigit():
                    index = int(index)
                if type(index) is not int or not 0 <= index < len(catalogs[source]):
                    valid = False
                    break
                resolved.append(
                    {
                        "source": source,
                        "sentence": index,
                        "quote": catalogs[source][index],
                    }
                )
                valid_sources.add(source)
        if result["decision"] == "accept" and (
            not valid or not set(required_sources).issubset(valid_sources)
        ):
            result = {
                "decision": "uncertain",
                "reason": "unsupported_acceptance",
                "original": result,
            }
        else:
            result["evidence"] = resolved
        if concept_groups and result["decision"] == "accept":
            concepts = result.get("concepts", {})
            for i, group in enumerate(concept_groups):
                evidence = (
                    concepts.get(str(i), {}) if isinstance(concepts, dict) else {}
                )
                indices = (
                    evidence.get("sentences", []) if isinstance(evidence, dict) else []
                )
                if (
                    not isinstance(evidence, dict)
                    or evidence.get("status") != "central"
                ):
                    result = {
                        "decision": "uncertain",
                        "reason": "noncentral_required_concept",
                        "concept": group,
                        "original": result,
                    }
                    break
                if (
                    not isinstance(indices, list)
                    or not indices
                    or len(indices) > 4
                    or any(
                        type(j) is not int or not 0 <= j < len(catalogs["candidate"])
                        for j in indices
                    )
                ):
                    result = {
                        "decision": "uncertain",
                        "reason": "unsupported_concept_match",
                        "concept": group,
                        "original": result,
                    }
                    break
                evidence["quotes"] = [catalogs["candidate"][j] for j in indices]
        if population_source and result["decision"] == "accept":
            population = result.get("population", {})
            indices = (
                population.get("sentences", []) if isinstance(population, dict) else []
            )
            if not isinstance(population, dict) or population.get("status") not in {
                "human",
                "mixed_human",
            }:
                result = {
                    "decision": "uncertain",
                    "reason": "human_population_not_supported",
                    "original": result,
                }
            elif (
                not isinstance(indices, list)
                or not indices
                or len(indices) > 4
                or any(
                    type(j) is not int or not 0 <= j < len(catalogs[population_source])
                    for j in indices
                )
            ):
                result = {
                    "decision": "uncertain",
                    "reason": "unsupported_population_evidence",
                    "original": result,
                }
            else:
                population["source"] = population_source
                population["quotes"] = [catalogs[population_source][j] for j in indices]
        self.audit.record(
            "scope_decision",
            stage=stage,
            identity=identity,
            topic_id=self.topic["topic_id"],
            **result,
        )
        return result

    def target(self, details):
        source = details["title"] + "\n" + details.get("abstract", "")
        return self._decision(
            "target",
            details["pmid"],
            _prompt("scope_v2_target.txt"),
            {
                "target": source,
                "publication_types": details.get("target_meta_article_types", ""),
            },
            ["target"],
            population_source="target",
        )

    def profile(self, details):
        source = details["title"] + "\n" + details.get("abstract", "")
        result = self._request(
            "profile",
            details["pmid"],
            _prompt("scope_v2_profile.txt"),
            {"target": source},
            {
                "question": "question?",
                "population": "",
                "exposure": "",
                "outcome": "",
                "query_groups": [["essential concept", "synonym"], ["second concept"]],
            },
            {
                "type": "object",
                "properties": {
                    **{
                        key: {"type": "string"}
                        for key in ("question", "population", "exposure", "outcome")
                    },
                    "query_groups": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 3,
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 5,
                            "items": {"type": "string"},
                        },
                    },
                },
                "required": [
                    "question",
                    "population",
                    "exposure",
                    "outcome",
                    "query_groups",
                ],
                "additionalProperties": False,
            },
        )
        try:
            question = result["question"]
            if (
                not isinstance(question, str)
                or not 15 <= len(question) <= 1200
                or not question.endswith("?")
            ):
                raise ValueError("invalid question")
            if not 2 <= len(result["query_groups"]) <= 3:
                raise ValueError("invalid concept groups")
            validate_profile_groups(result["query_groups"], source)
            result["query_groups"] = source_defined_aliases(
                result["query_groups"], source
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.audit.record(
                "profile_rejected", identity=details["pmid"], reason="invalid_profile",
                topic_id=self.topic["topic_id"], detail=str(exc),
            )
            return None
        checked = self._decision(
            "question_fidelity",
            details["pmid"],
            _prompt("scope_v2_question_fidelity.txt"),
            {"target": source, "proposed_profile": json.dumps(result)},
            ["target"],
        )
        if checked["decision"] != "accept":
            return None
        return result

    def query(self, profile, broaden=False):
        from itertools import combinations

        groups = profile["query_groups"]
        rendered = concept_query(groups)
        if broaden and len(groups) > 1:
            # Lexical retrieval can miss a concept that appears in the full
            # text. The verifier still checks the complete, unchanged profile.
            rendered = " OR ".join(
                "(" + concept_query(list(subset)) + ")"
                for subset in combinations(groups, len(groups) - 1)
            )
        return (
            "("
            + concept_query(self.topic["required_concept_groups"])
            + ") AND ("
            + rendered
            + ")"
        )

    def candidate(self, details, profile, sections):
        target = details["title"] + "\n" + details.get("abstract", "")
        candidate = sections.get("title", "") + "\n" + sections.get("abstract", "")
        # A drug-class question can be answered by a study naming a member
        # drug rather than the class. Require cited semantic concept matches.
        groups = source_defined_aliases(profile.get("query_groups", []), candidate)
        if not groups:
            result = {"decision": "uncertain", "reason": "missing_grounded_concepts"}
            self.audit.record(
                "scope_decision",
                stage="candidate",
                identity=[details["pmid"], sections.get("pmid", "")],
                topic_id=self.topic["topic_id"],
                **result,
            )
            return result
        sources = {
            "target": target,
            "question": profile["question"],
            "required_concepts": {str(i): group for i, group in enumerate(groups)},
            "candidate": candidate,
        }
        instructions = _prompt("scope_v2_candidate.txt")
        identity = [details["pmid"], sections.get("pmid", "")]
        decision = self._decision(
            "candidate",
            identity,
            instructions,
            sources,
            ["target", "candidate"],
            groups,
            population_source="candidate",
        )
        if decision["decision"] == "uncertain":
            # One bounded second pass using explicitly identified excerpted
            # evidence. Full canonical text is not modified or truncated.
            excerpt = "\n".join(
                k.upper() + ":\n" + sections.get(k, "")[:1800]
                for k in ("methods", "results", "conclusion")
                if sections.get(k, "")
            )
            if excerpt.strip():
                sources["candidate"] += (
                    "\nBODY EXCERPTS (not complete paper):\n" + excerpt
                )
                decision = self._decision(
                    "candidate_body",
                    identity,
                    instructions,
                    sources,
                    ["target", "candidate"],
                    groups,
                    population_source="candidate",
                )
        return decision
