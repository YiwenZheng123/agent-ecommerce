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
    m = read_material(KB / name)
    return chunk_markdown(m.body, m.content_type, source=name, product_category=m.product_category)


def test_materials_declare_type():
    for name, ctype in EXPECTED.items():
        assert read_material(KB / name).content_type == ctype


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
    body = read_material(KB / "after-sales-manual.md").body
    src = [ln for ln in body.splitlines() if ln.startswith("|")]
    header, sep = src[0], src[1]
    assert "Region" in header
    chunks = _chunks("after-sales-manual.md")
    tables = [c for c in chunks if c.answer.lstrip().startswith("|")]
    assert len(tables) >= 2
    for c in tables:
        lines = c.answer.splitlines()
        assert lines[0] == header
        assert lines[1] == sep
        assert all(ln in src for ln in lines)


def test_returns_policy_triggers_paragraph_and_sentence_split():
    chunks = _chunks("returns-policy.md")
    by_group: dict[str, list] = {}
    for c in chunks:
        by_group.setdefault(c.group_key, []).append(c)
    assert len(by_group) >= 6

    cond = [v for v in by_group.values() if v[0].section_path.endswith("Item condition")]
    assert len(cond) == 1 and len(cond[0]) == 3  # one chunk per paragraph
    assert len({c.answer for c in cond[0]}) == 3

    ret = [v for v in by_group.values() if v[0].section_path.endswith("How to start a return")]
    assert len(ret) == 1 and len(ret[0]) >= 2
    for c in ret[0]:
        assert c.answer.rstrip().endswith((".", "?", "!"))
        assert len(c.answer) <= 400 + 80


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


def test_read_material_product_category(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("<!-- content_type: faq -->\n<!-- product_category: apparel -->\n# t\n", encoding="utf-8")
    m = read_material(p)
    assert (m.content_type, m.product_category) == ("faq", "apparel")
    assert m.body == "# t\n"
    p.write_text("<!-- content_type: faq -->\n# t\n", encoding="utf-8")
    m = read_material(p)
    assert m.product_category == "general"
    assert m.body == "# t\n"
    p.write_text("<!-- content_type: faq -->\n<!-- product_category: toys -->\n# t\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_material(p)


def _guide_sections():
    """(level, heading, marker) for every ## / ### in product-guides.md; marker applies to the ## and its ###."""
    out = []
    lines = (KB / "product-guides.md").read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("## ") or ln.startswith("### "):
            level = 2 if ln.startswith("## ") else 3
            marker = None
            if level == 2:
                nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
                if nxt.startswith("<!-- product_category:"):
                    marker = nxt.removeprefix("<!-- product_category:").removesuffix("-->").strip()
            out.append((level, ln.lstrip("#").strip(), marker))
    return out


def test_product_guides_names_in_catalog():
    from app.tools.mock_data import _CATALOG

    catalog = {name: cat for name, cat, _ in _CATALOG}
    h2 = [(h, m) for lvl, h, m in _guide_sections() if lvl == 2]
    assert h2
    for name, marker in h2:
        assert name in catalog, name
        assert marker == catalog[name], (name, marker)
    assert {catalog[n] for n, _ in h2} == {"electronics", "apparel", "home", "beauty", "sports", "books"}
    names = [n for n, _ in h2]
    assert len(names) == len(set(names))
    # every ### is a customer question, and every guide chunk names its product
    for lvl, h, _ in _guide_sections():
        if lvl == 3:
            assert h.endswith("?"), h
    chunks = _chunks("product-guides.md")
    assert all(any(n in c.answer for n in names) for c in chunks)
    assert all("product_category" not in c.answer for c in chunks)
    assert {c.product_category for c in chunks} == {catalog[n] for n in names}


def test_product_guides_has_model_tokens():
    text = (KB / "product-guides.md").read_text(encoding="utf-8")
    for token in ["K8", "M3", "S2", "20000mAh", "7-in-1", "SPF 50", "28cm", "750ml", "6mm", "Tablet Air 10"]:
        assert token in text, token


def test_synonyms_well_formed():
    import json

    data = json.loads((KB / "synonyms.json").read_text(encoding="utf-8"))
    groups = data["groups"]
    assert len(groups) >= 20
    seen: dict[str, int] = {}
    for gi, g in enumerate(groups):
        assert isinstance(g, list) and len(g) >= 2
        assert len(set(g)) == len(g)
        for term in g:
            assert isinstance(term, str) and term == term.lower().strip() and term
            assert term not in seen, (term, seen.get(term), gi)
            seen[term] = gi
