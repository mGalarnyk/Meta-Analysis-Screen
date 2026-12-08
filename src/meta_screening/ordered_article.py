"""Deterministic JATS reading-order extraction, independent of section buckets.

Only the retained textual representation is serialized into existing public
fields. Block provenance and exceptions belong in the build audit sidecar.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from copy import copy
from functools import partial
from xml.etree import ElementTree as ET

LEGACY_PARSER_VERSION = "ordered-jats-v2.1"
PREVIOUS_PARSER_VERSION = "ordered-jats-v2.2"
SECTION_RECOVERY_PARSER_VERSION = "ordered-jats-v2.3"
PARSER_VERSION = "ordered-jats-v2.4"
SECTIONS = (
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "other",
)
EXCLUDED = {
    "ref-list",
    "graphic",
    "inline-graphic",
    "media",
    "permissions",
    "journal-meta",
    "sub-article",
    "response",
}
ANCILLARY = {
    "ack",
    "funding-group",
    "author-notes",
    "fn-group",
    "notes",
    "app-group",
    "app",
    "glossary",
}
BLOCK_BOUNDARIES = {"break", "p", "title", "list-item", "tr", "td", "th"}
BODY_TITLE = re.compile(r"(?P<scope>/body(?:/sec\[\d+\])+)/title")
TOP_LEVEL_PARAGRAPH = re.compile(r"/body/sec\[\d+\]/p\[\d+\]")
CONCLUDING_PARAGRAPH = re.compile(r"(?:in conclusion|to conclude)[,:]\s+\S", re.IGNORECASE)
ANCILLARY_PATH = re.compile(
    r"/(?:" + "|".join(sorted(ANCILLARY | {"supplementary-material", "inline-supplementary-material"})) + r")(?:\[|/|$)"
)
ADMIN_HEADING = re.compile(
    r"^(?:acknowledg\w*|funding|disclosures?|conflicts? of interest|competing interests?|"
    r"declaration of (?:competing interests?|conflicts? of interest)|"
    r"(?:author(?:s| s)?|credit authorship|authorship) contributions?|"
    r"data (?:and code )?availability|ethics (?:approval|statement|and dissemination)|"
    r"supplement\w*|appendi\w*|supporting information|publisher s note|copyright|"
    r"online content|reporting summary)\b"
)
CONCLUSION_BACK_MATTER_HEADING = re.compile(
    r"(?:acknowlege?ments?|availability of (?:supporting )?data(?: and materials)?|"
    r"ethics (?:consent and permissions|approval and consent to participate)|"
    r"ethical approval(?: and informed consent)?|patient and public involvement)"
)
SUPPLEMENTARY_CAPTION = re.compile(
    r"^(supplement(?:al|ary) (?:fig(?:ure)?\.?|table)\s+[SA]?\d+[a-z]?)[.:]\s+\S",
    re.IGNORECASE,
)
CAPTION_ABBREVIATIONS = re.compile(
    r"\b[A-Z][A-Z0-9-]+,\s+[^;\n]+;\s+[A-Z][A-Z0-9-]+,\s+[^;\n]+$"
)
SECTION_ALIASES = {
    "introduction": r"background and objectives|study background|context and rationale",
    "methods": (
        r"search strateg(?:y|ies)(?: and (?:study selection|selection criteria))?|"
        r"literature search(?: and study selection)?|data sources?(?: and (?:search strateg(?:y|ies)|study selection))?|"
        r"data collection(?: and (?:analysis|synthesis))?|data extraction(?: and (?:synthesis|quality assessment))?|"
        r"eligibility criteria|study selection|inclusion and exclusion criteria|statistical analyses|"
        r"evidence acquisition|review methods"
    ),
    "results": (
        r"study results|(?:main|primary|secondary|overall|pooled) results|"
        r"(?:key|principal) findings|results of (?:the |this )?(?:study|review|analysis|meta analysis)"
    ),
    "discussion": (
        r"discussions|discussion of (?:the )?(?:results|findings)|"
        r"interpretation of (?:the )?(?:results|findings)|clinical relevance|"
        r"(?:clinical |research )?implications for (?:clinical )?practice|implications for future research|"
        r"comparison with (?:other|previous|prior) studies|study strengths and limitations"
    ),
    "conclusion": r"overall conclusions?|study conclusions?|summary and conclusions?",
}
ALIAS_FIELDS = {section: re.compile(pattern) for section, pattern in SECTION_ALIASES.items()}


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def formula_source(node):
    name = tag(node)
    if name == "alternatives":
        for representation in ("tex-math", "math"):
            for element in node:
                if tag(element) == representation and (value := formula_source(element)):
                    return value
    elif name == "tex-math":
        expression = "".join(node.itertext()).strip()
        preamble, start, body = expression.partition(r"\begin{document}")
        if start and (not preamble.strip() or preamble.startswith(r"\documentclass")):
            if body.endswith(r"\end{document}"):
                return body.removesuffix(r"\end{document}").strip()
        return expression
    elif name == "math":
        # MathML structure carries operators that are absent from its text
        # nodes, including the division in a fraction.
        math = copy(node)
        math.tail = None
        return ET.tostring(math, encoding="unicode")
    return None


def text(node, *, legacy=False):
    def fragments(el):
        formula = None if legacy else formula_source(el)
        if formula is not None:
            yield formula
            return
        if el.text:
            yield el.text
        for nested in el:
            block = tag(nested) in BLOCK_BOUNDARIES
            if block:
                yield " "
            yield from fragments(nested)
            if block:
                yield " "
            if nested.tail:
                yield nested.tail

    return " ".join("".join(fragments(node)).split()) if node is not None else ""


def child(node, name):
    return (
        next((el for el in node if tag(el) == name), None) if node is not None else None
    )


def mixed_segments(node, *, legacy=False):
    """Yield inline prose and embedded display objects in document order."""
    if tag(node) in EXCLUDED:
        return
    if tag(node) == "break":
        yield " "
        return
    if tag(node) in {"fig", "table-wrap"}:
        yield node
        return
    formula = None if legacy else formula_source(node)
    if formula is not None:
        yield formula
        return
    if node.text:
        yield node.text
    for el in node:
        if tag(el) in BLOCK_BOUNDARIES:
            yield " "
        yield from mixed_segments(el, legacy=legacy)
        if tag(el) in BLOCK_BOUNDARIES:
            yield " "
        if el.tail:
            yield el.tail


def heading_bucket(heading, sec_type="", parent="other", *, legacy=False):
    """Prefer explicit headings; never classify via accidental substrings."""
    h = re.sub(r"[^\w\s]", " ", heading.lower())
    h = " ".join(h.split())
    if not legacy and re.fullmatch(
        r"(?:\d+\s+)*(?:study limitations?|limitations? of (?:the|this) study|(?:study )?strengths? and (?:study )?limitations?)",
        h,
    ):
        return "discussion"
    if re.search(
        r"\b(acknowledg\w*|disclosure\w*|funding|conflicts?|contributions?|availability|ethics|consent)\b",
        h,
    ):
        return "other"
    # Combined sections are indivisible, and appear once in full_text.
    if re.search(r"\bresults?\b", h) and re.search(r"\bdiscussion\b", h):
        return "results"
    if re.search(r"\bdiscussion\b", h):
        return "discussion"
    if re.search(r"\b(conclusions?|concluding remarks|final remarks)\b", h):
        return "conclusion"
    patterns = {
        "introduction": r"^(?:\d+\s+)?(?:introduction|background|background and aims|rationale|objectives?|aims?|purpose|overview)$",
        "methods": r"\b(methods?|methodology|materials and methods|experimental procedures|study design|statistical analysis|patients and methods|subjects and methods)\b",
        "results": r"^(?:\d+\s+)?(?:results?|findings|main findings)$",
        "discussion": r"^(?:\d+\s+)?(?:limitations?|strengths and limitations|clinical implications|interpretation)$",
    }
    for bucket, pattern in patterns.items():
        if re.search(pattern, h):
            return bucket
    st = re.sub(r"[^a-z]", " ", sec_type.lower()).split()
    for value in st:
        mapped = {
            "intro": "introduction",
            "introductory": "introduction",
            "materials": "methods",
            "discussion": "discussion",
            "conclusions": "conclusion",
        }.get(value, value)
        if mapped in SECTIONS:
            return mapped
    return parent


def normalized_heading(value):
    heading = " ".join(re.sub(r"[^\w\s]", " ", value.lower()).split())
    return re.sub(r"^(?:\d+\s+)+", "", heading)


def explicit_section(heading):
    for section, pattern in ALIAS_FIELDS.items():
        if heading == section or pattern.fullmatch(heading):
            return section
    return None


def supplementary_caption_blocks(blocks):
    """Recognize captions flattened to prose and a directly adjacent abbreviation legend."""
    for index, block in enumerate(blocks):
        path = block["source_path"]
        if block["section"] != "conclusion" or not path.startswith("/body/"):
            continue
        if not (caption := SUPPLEMENTARY_CAPTION.match(block["text"])):
            continue
        indices = [index]
        if block["kind"] == "text" and index + 1 < len(blocks):
            following = blocks[index + 1]
            parent, _, element = following["source_path"].rpartition("/")
            if (element.startswith("p[") and parent == path.rsplit("/", 1)[0]
                and following["section"] == "conclusion" and following["kind"] == "text"
                and CAPTION_ABBREVIATIONS.search(following["text"])):
                indices.append(index + 1)
        yield ("other", caption[1], path, "supplementary_caption"), indices


def classify_body_blocks(blocks, *, repair_conclusion=False):
    """Return section changes justified by full headings or inline labels."""
    scopes = {}
    protected = {}
    for block in blocks:
        match = BODY_TITLE.fullmatch(block["source_path"])
        if not match or block["kind"] != "heading":
            continue
        heading = block["text"].lstrip("#").strip()
        normalized = normalized_heading(heading)
        scope = match["scope"]
        if ADMIN_HEADING.search(normalized) or (
            repair_conclusion and block["section"] == "conclusion"
            and CONCLUSION_BACK_MATTER_HEADING.fullmatch(normalized)
        ):
            protected[scope] = heading
            continue
        section = explicit_section(normalized)
        if not section:
            canonical = heading_bucket(heading)
            if canonical != "other" and canonical == block["section"]:
                section = canonical
        if section:
            scopes[scope] = (section, heading, scope, "body_heading")

    captions = {
        index: proposal
        for proposal, indices in supplementary_caption_blocks(blocks)
        for index in indices
    } if repair_conclusion else {}
    proposals = defaultdict(list)
    for index, block in enumerate(blocks):
        path = block.get("anchor_path", block["source_path"])
        if not path.startswith("/body/"):
            continue
        parts = path.split("/")
        ancestors = ["/".join(parts[:size]) for size in range(len(parts), 2, -1)]
        if ANCILLARY_PATH.search(path):
            proposals[("other", "", path, "ancillary_xml")].append(index)
            continue
        administrative = next((scope for scope in ancestors if scope in protected), None)
        if administrative is not None:
            proposals[("other", protected[administrative], administrative, "ancillary_heading")].append(index)
            continue
        if index in captions:
            proposals[captions[index]].append(index)
            continue
        if block["section"] == "other" and block["kind"] == "text":
            label, colon, remainder = block["text"].partition(":")
            if colon and remainder.strip() and (section := explicit_section(normalized_heading(label))):
                proposals[(section, label, path, "inline_label")].append(index)
                continue
        match = next((scopes[scope] for scope in ancestors if scope in scopes), None)
        if match:
            proposals[match].append(index)

    assignments = {}
    moves = []
    for (section, heading, path, phase), indices in proposals.items():
        if section != "other" and not any(blocks[i]["kind"] == "text" for i in indices):
            continue
        changed = [i for i in indices if blocks[i]["section"] != section]
        if changed:
            assignments.update((i, section) for i in changed)
            moves.append({
                "section": section, "heading": heading, "source_path": path, "phase": phase,
                "blocks": len(changed), "characters": sum(len(blocks[i]["text"]) for i in changed),
            })

    def section_at(index):
        return assignments.get(index, blocks[index]["section"])

    if not any(section_at(i) == "conclusion" for i in range(len(blocks))):
        discussion_prose = [
            i for i, block in enumerate(blocks)
            if block["kind"] == "text" and section_at(i) == "discussion"
            and block["source_path"].startswith("/body/")
        ]
        if len(discussion_prose) >= 2:
            final = discussion_prose[-1]
            block = blocks[final]
            path = block["source_path"]
            if (
                TOP_LEVEL_PARAGRAPH.fullmatch(path)
                and sum(b["source_path"] == path for b in blocks) == 1
                and CONCLUDING_PARAGRAPH.match(block["text"])
            ):
                assignments[final] = "conclusion"
                moves.append({
                    "section": "conclusion",
                    "heading": block["text"].split(",", 1)[0].split(":", 1)[0],
                    "source_path": path, "phase": "terminal_conclusion",
                    "blocks": 1, "characters": len(block["text"]),
                })
    return assignments, moves


def render_blocks(blocks, assignments=None):
    sections = defaultdict(list)
    ordered, discussion_conclusion = [], []
    for index, block in enumerate(blocks):
        value = block["text"]
        section = assignments.get(index, block["section"]) if assignments else block["section"]
        ordered.append(value)
        sections[section].append(value)
        if section in ("discussion", "conclusion"):
            discussion_conclusion.append(value)
    return {
        **{section: "\n\n".join(sections[section]) for section in SECTIONS},
        "discussion_conclusion": "\n\n".join(discussion_conclusion),
        "full_text": "\n\n".join(ordered),
    }


def extract_article(article, render_table, render_fig, *, legacy=False, recover_sections=True):
    """Return canonical fields plus internal block/coverage/license evidence."""
    blocks = []
    warnings = []
    excluded = []
    seen_nodes = set()
    seen_objects = set()
    floats = {}
    render_text = partial(text, legacy=legacy)
    front = child(article, "front")
    article_meta = child(front, "article-meta")
    body = child(article, "body")
    back = child(article, "back")
    for container in article:
        if tag(container) in {"floats-group", "floats-wrap"}:
            for el in container.iter():
                if tag(el) in {"fig", "table-wrap"} and el.get("id"):
                    floats[el.get("id")] = el

    def emit(value, bucket, path, kind="text"):
        if value and value.strip():
            value = value.strip()
            blocks.append(
                {
                    "text": value,
                    "section": bucket,
                    "source_path": path,
                    "kind": kind,
                    "sha256": hashlib.sha256(value.encode()).hexdigest(),
                }
            )

    def object_block(node, bucket, path, *, anchor_path=None):
        identity = node.get("id") or f"node:{id(node)}"
        if identity in seen_objects:
            return
        seen_objects.add(identity)
        value = render_table(node) if tag(node) == "table-wrap" else render_fig(node)
        if tag(node) == "table-wrap":
            for el in node:
                if tag(el) == "table-wrap-foot":
                    value += "\n" + render_text(el)
            if not any(tag(el) == "table" for el in node.iter()):
                warnings.append(
                    {"reason": "table_cells_unavailable", "source_path": path}
                )
        if value and value.strip():
            emit(value, bucket, path, tag(node))
            if recover_sections and not legacy and anchor_path:
                blocks[-1]["anchor_path"] = anchor_path

    def walk(node, bucket, path, level=2):
        if id(node) in seen_nodes:
            return
        seen_nodes.add(id(node))
        name = tag(node)
        if name in ANCILLARY:
            bucket = "other"
        if name in EXCLUDED:
            excluded.append({"tag": name, "source_path": path})
            return
        if name in {"fig", "table-wrap"}:
            object_block(node, bucket, path)
            return
        if name in {"sec", "app", "ack", "notes", "boxed-text"}:
            title = render_text(child(node, "title"))
            bucket = heading_bucket(title, node.get("sec-type", ""), bucket, legacy=legacy)
            if name in ANCILLARY:
                bucket = "other"
            if title:
                emit(
                    "#" * min(level, 6) + " " + title,
                    bucket,
                    path + "/title",
                    "heading",
                )
            elif name in {"ack", "app"}:
                emit(
                    "## " + {"ack": "Acknowledgements", "app": "Appendix"}[name],
                    bucket,
                    path,
                    "heading",
                )
        if name == "title":
            emit("#" * min(level, 6) + " " + render_text(node), bucket, path, "heading")
            return
        formula = None if legacy else formula_source(node)
        if formula is not None:
            emit(formula, bucket, path)
            return
        if name in {
            "p",
            "disp-quote",
            "verse-group",
            "preformat",
            "disp-formula",
            "fn",
        }:
            buffer = []

            def flush():
                emit(" ".join("".join(buffer).split()), bucket, path)
                buffer.clear()

            for segment in mixed_segments(node, legacy=legacy):
                if isinstance(segment, str):
                    buffer.append(segment)
                else:
                    flush()
                    object_block(segment, bucket, path + "/" + tag(segment))
            flush()
            for el in node.iter():
                if tag(el) == "xref":
                    for rid in el.get("rid", "").split():
                        if rid in floats:
                            object_block(floats[rid], bucket, "/floats-group/" + rid, anchor_path=path)
            return
        if name == "list":
            for i, el in enumerate(node):
                walk(el, bucket, f"{path}/{tag(el)}[{i}]", level + 1)
            return
        children = list(node)
        if not children:
            emit(render_text(node), bucket, path)
            return
        if node.text and node.text.strip():
            emit(" ".join(node.text.split()), bucket, path + "/text()")
        for i, el in enumerate(children):
            if tag(el) == "label" or (
                tag(el) == "title"
                and name in {"sec", "app", "ack", "notes", "boxed-text"}
            ):
                continue
            walk(el, bucket, f"{path}/{tag(el)}[{i}]", level + 1)
            if el.tail and el.tail.strip():
                emit(" ".join(el.tail.split()), bucket, path + f"/tail[{i}]")

    if article_meta is not None:
        # Walk retained front matter in its original order, including notes
        # that precede the abstract in the source.
        for i, el in enumerate(article_meta):
            if tag(el) == "abstract":
                emit(
                    "## Abstract",
                    "abstract",
                    f"/front/article-meta/abstract[{i}]",
                    "heading",
                )
                before = len(blocks)
                walk(el, "abstract", f"/front/article-meta/abstract[{i}]")
                for block in blocks[before:]:
                    block["section"] = "abstract"
            elif tag(el) in ANCILLARY:
                walk(el, "other", f"/front/article-meta/{tag(el)}[{i}]")
    if body is not None:
        opening = True
        for i, el in enumerate(body):
            name = tag(el)
            bucket = "introduction" if opening and name == "p" else "other"
            if (
                opening
                and name == "sec"
                and not render_text(child(el, "title"))
                and not el.get("sec-type")
            ):
                bucket = "introduction"
            if name == "sec":
                opening = False
            walk(el, bucket, f"/body/{name}[{i}]")
    if back is not None:
        walk(back, "other", "/back")
    for rid, el in floats.items():
        if rid not in seen_objects:
            warnings.append({"reason": "unreferenced_float", "id": rid})
            object_block(el, "other", "/floats-group/" + rid)
    if recover_sections and not legacy:
        assignments, _ = classify_body_blocks(blocks)
        for index, section in assignments.items():
            blocks[index]["section"] = section
    fields = render_blocks(blocks)
    licenses = []
    if article_meta is not None:
        for el in article_meta.iter():
            if tag(el) == "license":
                # JATS uses both linked URLs and ALI license_ref text nodes.
                urls = list(
                    dict.fromkeys(
                        url
                        for node in el.iter()
                        for url in (
                            node.get(
                                "{http://www.w3.org/1999/xlink}href",
                                node.get("href", ""),
                            ),
                            render_text(node)
                            if node.tag
                            == "{http://www.niso.org/schemas/ali/1.0/}license_ref"
                            else "",
                        )
                        if url
                    )
                )
                for url in urls or [""]:
                    licenses.append(
                        {
                            "text": render_text(el),
                            "url": url,
                            "type": el.get("license-type", ""),
                        }
                    )
    # Independent source coverage check: every narrative paragraph and heading
    # in retained regions must occur in the output, regardless of its bucket.
    parents = {c: parent for parent in article.iter() for c in parent}
    missing = []
    flattened = " ".join(fields["full_text"].split())
    for region in [body, back]:
        if region is None:
            continue
        for node in region.iter():
            if tag(node) not in {"p", "title"}:
                continue
            ancestor = node
            excluded_node = False
            while ancestor in parents:
                if tag(ancestor) in EXCLUDED:
                    excluded_node = True
                    break
                ancestor = parents[ancestor]
            if excluded_node:
                continue
            # Tables and figures nested inside a paragraph are separate blocks.
            # Check each surrounding prose run, and their own captions below.
            runs, buffer = [], []
            for segment in mixed_segments(node, legacy=legacy):
                if isinstance(segment, str):
                    buffer.append(segment)
                else:
                    runs.append(" ".join("".join(buffer).split()))
                    buffer = []
            runs.append(" ".join("".join(buffer).split()))
            for expected in runs:
                if expected and expected not in flattened:
                    missing.append({"tag": tag(node), "text": expected})
    fields["_parse_audit"] = {
        "parser_version": LEGACY_PARSER_VERSION if legacy else (
            PARSER_VERSION if recover_sections else PREVIOUS_PARSER_VERSION
        ),
        "blocks": blocks,
        "warnings": warnings,
        "excluded": excluded,
        "licenses": licenses,
        "missing_source_blocks": missing,
        "source_sha256": hashlib.sha256(ET.tostring(article)).hexdigest(),
    }
    return fields
