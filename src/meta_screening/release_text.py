"""Source-backed display formatting for completed Parquet releases."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import re
from xml.etree import ElementTree as ET

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .prepare_dataset import _add_benchmark_usable_columns
from .text_fields import DEFAULT_TOKEN_TEXT_COLS, SECTION_COLS, token_lengths


MATHML = "{http://www.w3.org/1998/Math/MathML}"
SVG = "{http://www.w3.org/2000/svg}"
FRAGMENT = re.compile(
    r'<(?P<prefix>(?:[\w.-]+:)?)(?P<tag>math|svg)(?=[\s/>])[^>]*?'
    r'(?:/>|>.*?</(?P=prefix)(?P=tag)\s*>)',
    re.DOTALL,
)
FRAGMENT_START = r"<(?:[\w.-]+:)?(?:math|svg)[\s/>]"
GROUPS = {"math", "mrow", "mstyle", "mpadded", "mtd"}
DERIVED_FLAGS = (
    "has_abstract", "has_intro", "has_methods", "has_results", "has_discussion",
    "has_conclusion", "has_canonical_body", "canonical_body_chars", "other_dominant",
    "other_huge", "benchmark_usable_strict",
)
VARIANTS = {
    "normal": "mathrm", "bold": "mathbf", "italic": "mathit", "bold-italic": "mathbfit",
    "double-struck": "mathbb", "fraktur": "mathfrak", "bold-fraktur": "mathbffrak",
    "script": "mathcal", "bold-script": "mathbfscr", "sans-serif": "mathsf",
    "bold-sans-serif": "mathbfsf", "sans-serif-italic": "mathsfit",
    "sans-serif-bold-italic": "mathbfsfit", "monospace": "mathtt",
}


class UnsupportedMath(ValueError):
    pass


def _multiscripts(node, inherited_variant):
    base, *scripts = node
    groups = {"post": []}
    side = "post"
    for child in scripts:
        if child.tag == MATHML + "mprescripts":
            if side != "post" or len(child) or (child.text or "").strip():
                raise UnsupportedMath
            side = "pre"
            groups[side] = []
        elif child.tag == MATHML + "none" and not len(child) and not (child.text or "").strip():
            groups[side].append("absent")
        else:
            groups[side].append(_linear_math(child, inherited_variant))

    if any(len(values) % 2 for values in groups.values()):
        raise UnsupportedMath
    parts = [f"base={_linear_math(base, inherited_variant)}"]
    for side, values in groups.items():
        if values:
            pairs = ", ".join(f"(sub={sub}, sup={sup})" for sub, sup in zip(values[::2], values[1::2]))
            parts.append(f"{side}=[{pairs}]")
    if len(parts) == 1:
        raise UnsupportedMath
    return "scripts(" + "; ".join(parts) + ")"


def _linear_math(node, inherited_variant=None):
    if not node.tag.startswith(MATHML):
        raise UnsupportedMath
    name = node.tag.removeprefix(MATHML)
    variant = node.get("mathvariant", inherited_variant)
    if variant is not None and variant not in VARIANTS:
        raise UnsupportedMath
    if name in {"mi", "mn", "mo", "mtext"} and not len(node):
        value = node.text or ""
        if variant is not None:
            value = f"\\{VARIANTS[variant]}{{{value}}}"
        return value
    if name in {"mspace", "maligngroup", "malignmark"} and not len(node):
        return " "
    if (node.text or "").strip() or any((child.tail or "").strip() for child in node):
        raise UnsupportedMath
    if name == "mmultiscripts" and len(node) >= 3:
        return _multiscripts(node, variant)

    children = [_linear_math(child, variant) for child in node]
    if name in GROUPS:
        return "".join(children)
    if name == "mfrac" and len(children) == 2 and node.get("linethickness") is None:
        return f"({children[0]})/({children[1]})"
    if name in {"msub", "msup"} and len(children) == 2:
        script = "_" if name == "msub" else "^"
        return f"({children[0]}){script}({children[1]})"
    if name == "msubsup" and len(children) == 3:
        return f"({children[0]})_({children[1]})^({children[2]})"
    if name == "msqrt" and children:
        return f"sqrt({''.join(children)})"
    if name == "mroot" and len(children) == 2:
        return f"root({children[1]}, {children[0]})"
    if name == "mover" and len(children) == 2:
        return f"overset({children[1]}, {children[0]})"
    if name == "munder" and len(children) == 2:
        return f"underset({children[1]}, {children[0]})"
    if name == "munderover" and len(children) == 3:
        return f"overset({children[2]}, underset({children[1]}, {children[0]}))"
    if name == "mtr" and all(child.tag == MATHML + "mtd" for child in node):
        return "[" + ", ".join(children) + "]"
    if name == "mtable" and all(child.tag == MATHML + "mtr" for child in node):
        return "array(" + ", ".join(children) + ")"
    if name == "mfenced":
        delimiters = "".join(node.get("separators", ",").split())
        interleaved = children[:1]
        for index, value in enumerate(children[1:]):
            if delimiters:
                interleaved.append(delimiters[min(index, len(delimiters) - 1)])
            interleaved.append(value)
        return node.get("open", "(") + "".join(interleaved) + node.get("close", ")")
    raise UnsupportedMath


@lru_cache(maxsize=4096)
def _render_markup(fragment, element):
    try:
        root = ET.fromstring(fragment)
    except ET.ParseError:
        return fragment, f"{element}_malformed"
    if root.tag == SVG + "svg":
        # A vector path is graphical evidence. Keep its exact reference
        # representation unless equivalent source text is available.
        return fragment, "svg_preserved"
    if root.tag != MATHML + "math":
        return fragment, None
    try:
        rendered = _linear_math(root)
    except UnsupportedMath:
        return fragment, "mathml_preserved"
    return (rendered, "mathml_converted") if rendered.strip() else (fragment, "mathml_preserved")


def _format_cell(value):
    counts = Counter()

    def replace(match):
        rendered, outcome = _render_markup(match[0], match["tag"])
        if outcome:
            counts[outcome] += 1
        return rendered

    return FRAGMENT.sub(replace, value), counts


def _replace_column(table, name, changes):
    index = table.schema.get_field_index(name)
    field = table.schema.field(index)
    values = table.column(index).to_pylist()
    for row, value in changes.items():
        values[row] = str(value) if (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)) else value
    return table.set_column(index, field, pa.array(values, type=field.type))


def clean_display_table(table, *, tokenizer=None):
    """Format recognized MathML and update affected text-derived release fields.

    Only inspect text columns. Preserve pair identity, column order and null
    positions. Keep complex and non-MathML fragments byte-for-byte. The caller
    supplies the release tokenizer if stored token counts need recomputing.
    """
    report = {"rows_changed": 0, "fields": {}}
    changes = {}
    for name in DEFAULT_TOKEN_TEXT_COLS:
        if name not in table.schema.names:
            continue
        candidates = pc.indices_nonzero(pc.fill_null(pc.match_substring_regex(table[name], FRAGMENT_START), False))
        affected = {}
        counts = Counter()
        for row, value in zip(candidates.to_pylist(), pc.take(table[name], candidates).to_pylist()):
            updated, rendered = _format_cell(value)
            counts.update(rendered)
            if updated != value:
                affected[row] = updated
        if counts:
            report["fields"][name] = {"rows_changed": len(affected), **dict(counts)}
        if affected:
            changes[name] = affected

    token_fields = {name for name in changes if f"{name}_llama3_tokens" in table.schema.names}
    if token_fields and tokenizer is None:
        raise ValueError("Supply the release tokenizer to recompute changed Llama 3 token counts.")

    rows = sorted({row for affected in changes.values() for row in affected})
    report["rows_changed"] = len(rows)
    for name, affected in changes.items():
        table = _replace_column(table, name, affected)
        chars = f"{name}_chars"
        if chars in table.schema.names:
            table = _replace_column(table, chars, {row: len(value) for row, value in affected.items()})
        if name in token_fields:
            tokens = dict(zip(affected, token_lengths(affected.values(), tokenizer)))
            table = _replace_column(table, f"{name}_llama3_tokens", tokens)

    flags = [name for name in DERIVED_FLAGS if name in table.schema.names]
    if rows and flags:
        cols = [name for name in (*SECTION_COLS, "full_text") if name in table.schema.names]
        batch = table.select(cols).take(pa.array(rows)).to_pydict()
        derived = _add_benchmark_usable_columns(pd.DataFrame(batch, index=rows))
        for name in flags:
            table = _replace_column(table, name, derived[name].to_dict())
    return table, report
