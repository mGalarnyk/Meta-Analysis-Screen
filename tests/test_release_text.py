import pyarrow as pa
import pytest


MATHML = (
    '<m:math xmlns:m="http://www.w3.org/1998/Math/MathML">'
    '<m:mfrac><m:msub><m:mi>x</m:mi><m:mn>1</m:mn></m:msub>'
    '<m:msqrt><m:mi>y</m:mi></m:msqrt></m:mfrac></m:math>'
)
LINEAR_MATH = "((x)_(1))/(sqrt(y))"


class CharacterTokenizer:
    def __call__(self, values, **_):
        return {"input_ids": [[0] * len(value) for value in values]}


def test_release_display_updates_only_affected_values_and_derived_fields():
    from meta_screening.release_text import clean_display_table

    original = pa.table({
        "pmid": ["1", "2", "3"],
        "label": ["0", "1", "0"],
        "abstract": ["a" * 100, "Baseline text.", "Null methods."],
        "methods": ["Model " + MATHML, "Plain prose.", None],
        "methods_chars": [str(6 + len(MATHML)), "12", "0"],
        "methods_llama3_tokens": ["unknown", "3", "0"],
        "has_methods": ["True", "False", "False"],
        "has_canonical_body": ["True", "False", "False"],
        "canonical_body_chars": [str(6 + len(MATHML)), "12", "0"],
        "full_text": ["Before " + MATHML + " after.", "Plain prose.", "Null methods."],
        "full_text_chars": [len(MATHML) + 14, 12, 13],
        "full_text_llama3_tokens": [999, 3, 2],
    })
    corrected, report = clean_display_table(original, tokenizer=CharacterTokenizer())
    methods = "Model " + LINEAR_MATH
    full_text = "Before " + LINEAR_MATH + " after."
    assert corrected.schema.equals(original.schema)
    assert corrected["pmid"].equals(original["pmid"])
    assert corrected["label"].equals(original["label"])
    assert corrected["methods"].to_pylist() == [methods, "Plain prose.", None]
    assert corrected["full_text"].to_pylist() == [full_text, "Plain prose.", "Null methods."]
    assert corrected["methods_chars"].to_pylist() == [str(len(methods)), "12", "0"]
    assert corrected["methods_llama3_tokens"].to_pylist() == [str(len(methods)), "3", "0"]
    assert corrected["full_text_chars"].to_pylist() == [len(full_text), 12, 13]
    assert corrected["full_text_llama3_tokens"].to_pylist() == [len(full_text), 3, 2]
    assert corrected["has_methods"].to_pylist() == ["False", "False", "False"]
    assert corrected["has_canonical_body"].to_pylist() == ["False", "False", "False"]
    assert corrected["canonical_body_chars"].to_pylist() == [str(len(methods)), "12", "0"]
    assert report["rows_changed"] == 1
    assert report["fields"]["methods"]["mathml_converted"] == 1
    repeated, result = clean_display_table(corrected)
    assert repeated.equals(corrected)
    assert result["rows_changed"] == 0


def test_keeps_unsupported_and_nonmathml_fragments_verbatim():
    from meta_screening.release_text import clean_display_table

    unsupported = '<math xmlns="http://www.w3.org/1998/Math/MathML"><mglyph alt="×"/></math>'
    nonmath = '<math xmlns="urn:literal-example">invalid example</math>'
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 1 L2 3"/></svg>'
    table = pa.table({"full_text": [unsupported + " " + nonmath + " " + svg]})
    cleaned, report = clean_display_table(table)
    assert cleaned.equals(table)
    assert report["rows_changed"] == 0
    assert report["fields"]["full_text"]["mathml_preserved"] == 1
    assert report["fields"]["full_text"]["svg_preserved"] == 1


def test_requires_real_tokenizer_input_when_existing_counts_are_affected():
    from meta_screening.release_text import clean_display_table

    table = pa.table({"full_text": [MATHML], "full_text_llama3_tokens": ["999"]})
    with pytest.raises(ValueError, match="tokenizer"):
        clean_display_table(table)


def test_renders_fenced_values_with_explicit_source_separators():
    from meta_screening.release_text import clean_display_table

    xml = (
        '<n:math xmlns:n="http://www.w3.org/1998/Math/MathML"><n:mfenced open="[" close="]" separators="; ">'
        '<n:mi>A</n:mi><n:mi>B</n:mi><n:mi>C</n:mi></n:mfenced><n:mo>≠</n:mo>'
        '<n:mi mathvariant="double-struck">R</n:mi></n:math>'
    )
    table, _ = clean_display_table(pa.table({"full_text": [xml]}))
    assert table["full_text"][0].as_py() == "[A;B;C]≠\\mathbb{R}"


def test_self_closing_fragment_does_not_swallow_next_equation():
    from meta_screening.release_text import clean_display_table

    empty = '<m:math xmlns:m="http://www.w3.org/1998/Math/MathML"/>'
    original = pa.table({"full_text": [empty + " then " + MATHML]})
    table, report = clean_display_table(original)
    assert table["full_text"][0].as_py() == empty + " then " + LINEAR_MATH
    assert report["fields"]["full_text"]["mathml_preserved"] == 1
    assert report["fields"]["full_text"]["mathml_converted"] == 1


def test_inheritable_variant_applies_to_each_token_and_respects_overrides():
    from meta_screening.release_text import clean_display_table

    xml = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML"><mstyle mathvariant="bold">'
        '<msub><mi>x</mi><mi mathvariant="normal">i</mi></msub></mstyle></math>'
    )
    table, _ = clean_display_table(pa.table({"full_text": [xml]}))
    assert table["full_text"][0].as_py() == "(\\mathbf{x})_(\\mathrm{i})"


def test_multiscript_representation_preserves_pre_post_and_empty_slots():
    from meta_screening.release_text import clean_display_table

    xml = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML"><mmultiscripts>'
        '<mi>T</mi><mi>i</mi><none/><mprescripts/><none/><mi>j</mi>'
        '</mmultiscripts></math>'
    )
    table, report = clean_display_table(pa.table({"full_text": [xml]}))
    assert table["full_text"][0].as_py() == (
        "scripts(base=T; post=[(sub=i, sup=absent)]; pre=[(sub=absent, sup=j)])"
    )
    assert report["fields"]["full_text"]["mathml_converted"] == 1

    incomplete = xml.replace("<mi>j</mi>", "")
    table, report = clean_display_table(pa.table({"full_text": [incomplete]}))
    assert table["full_text"][0].as_py() == incomplete
    assert report["fields"]["full_text"]["mathml_preserved"] == 1
