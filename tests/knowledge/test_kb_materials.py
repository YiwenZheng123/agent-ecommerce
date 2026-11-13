from pathlib import Path

import pytest

from app.knowledge.chunker import chunk_markdown
from app.knowledge.materials import read_material

KB = Path(__file__).resolve().parents[2] / "data" / "kb"
EXPECTED = {
    "product-faq.md": "faq",
    "returns-policy.md": "policy",
    "after-sales-manual.md": "manual",
    "product-specs.md": "spec",
}


def _chunks(name: str):
    ctype, body = read_material(KB / name)
    return chunk_markdown(body, ctype, source=name)


def test_materials_declare_type():
    for name, ctype in EXPECTED.items():
        assert read_material(KB / name)[0] == ctype


def test_read_material_rejects_bad_header(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("# no header\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_material(p)
    p.write_text("<!-- content_type: novel -->\n# t\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_material(p)


def test_each_material_chunks():
    for name in EXPECTED:
        chunks = _chunks(name)
        assert chunks, name
        assert all(c.answer.strip() for c in chunks), name


def test_after_sales_table_split_with_headers():
    chunks = _chunks("after-sales-manual.md")
    tables = [c for c in chunks if c.answer.lstrip().startswith("|")]
    assert len(tables) >= 2
    first_lines = {c.answer.splitlines()[0] for c in tables}
    assert len(first_lines) == 1
    assert "Region" in first_lines.pop()
    for c in tables:
        assert c.answer.splitlines()[1].lstrip().startswith("|---") or "---" in c.answer.splitlines()[1]


def test_returns_policy_triggers_paragraph_and_sentence_split():
    _, body = read_material(KB / "returns-policy.md")
    chunks = _chunks("returns-policy.md")
    by_group: dict[str, list] = {}
    for c in chunks:
        by_group.setdefault(c.group_key, []).append(c)
    assert len(by_group) >= 6
    assert any(len(v) >= 3 for v in by_group.values())
    # a single paragraph over 400 chars exists and was split at sentences
    long_paras = [p for p in body.split("\n\n") if len(p) > 400 and not p.lstrip().startswith(("#", "|"))]
    assert long_paras
    assert all(len(c.answer) <= 400 + 80 + 40 for c in chunks)


def test_product_specs_has_sections_and_table():
    chunks = _chunks("product-specs.md")
    assert len({c.group_key for c in chunks}) >= 10
    assert any(c.answer.lstrip().startswith("|") for c in chunks)


def test_faq_postage_question_present():
    chunks = _chunks("product-faq.md")
    hits = [
        c for c in chunks
        if "postage" in c.questions.lower() and c.category.endswith("Delivery")
    ]
    assert hits
    q = hits[0].questions
    assert q.splitlines()[0] == "What are the delivery charges?"
    assert "How much does shipping cost?" in q
    assert len(chunks) >= 12
