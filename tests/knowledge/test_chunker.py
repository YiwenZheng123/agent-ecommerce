import re

import pytest

from app.knowledge.chunker import chunk_markdown

END = (".", "?", "!", "。", "？", "！")


def _sentence(n: int, length: int) -> str:
    """A sentence of exactly `length` chars ending with a period."""
    head = f"Sentence number {n} says "
    body = "x" * (length - len(head) - 1)
    return head + body + "."


def _chunk(md: str, content_type: str = "policy", **kw):
    return chunk_markdown(md, content_type, source="doc.md", **kw)


def _overlap_of(prev: str, nxt: str) -> str:
    for i in range(min(80, len(nxt)), 0, -1):
        if prev.endswith(nxt[:i]):
            return nxt[:i]
    return ""


def _long_paragraph() -> str:
    lengths = [70, 100, 65, 75, 110, 70, 90, 65, 72]
    return " ".join(_sentence(i, n) for i, n in enumerate(lengths))


def test_short_section_is_one_chunk():
    cs = _chunk("# Returns\n## Return Window\nYou can return items within 30 days.")
    assert len(cs) == 1
    c = cs[0]
    assert c.questions == "Return Window"
    assert c.category == "Returns"
    assert c.section_path == "Returns > Return Window"
    assert c.is_key_clause is True
    assert c.content_type == "policy"


def test_nested_headings_category_path():
    cs = _chunk("# A\n## B\n### C\ntext.")
    assert len(cs) == 1
    assert cs[0].category == "A > B"
    assert cs[0].section_path == "A > B > C"


def test_long_section_one_chunk_per_paragraph_no_merge():
    paras = ["P%d " % i + _sentence(i, 147) for i in range(3)]
    assert all(len(p) == 150 for p in paras)
    cs = _chunk("# Doc\n## Sec\n" + "\n\n".join(paras))
    assert len(cs) == 3
    for c, p in zip(cs, paras):
        assert c.answer.endswith(p)
        assert c.questions == "Sec"


def test_long_paragraph_split_at_sentences():
    para = _long_paragraph()
    assert len(para) > 600
    cs = _chunk("# Doc\n## Sec\n" + para)
    assert len(cs) >= 2
    for c in cs:
        assert len(c.answer) <= 400 + 80
        assert c.answer.endswith(END)


def test_overlap_is_whole_sentences():
    cs = _chunk("# Doc\n## Sec\n" + _long_paragraph())
    assert len(cs) >= 2
    overlapped = 0
    for prev, nxt in zip(cs, cs[1:]):
        ov = _overlap_of(prev.answer, nxt.answer)
        last_sentence = re.split(r"(?<=[.?!])\s+", prev.answer)[-1]
        if not ov:
            assert len(last_sentence) > 80  # nothing fits, so no half sentence is added
            continue
        overlapped += 1
        assert len(ov) <= 80
        assert prev.answer.endswith(ov)
        assert ov.endswith(END)
        before = prev.answer[: len(prev.answer) - len(ov)]
        assert before == "" or before.endswith((" ", "\n"))
        assert nxt.answer[len(ov)] in " \n"
    assert overlapped >= 1


def test_no_overlap_when_no_sentence_fits():
    s = [_sentence(0, 300), _sentence(1, 120), _sentence(2, 300)]
    cs = _chunk("# Doc\n## Sec\n" + " ".join(s))
    assert len(cs) == 3
    assert cs[1].answer == s[1] or cs[1].answer.startswith(s[1])
    # chunk 2 starts with its own sentence, not with the 120-char sentence of chunk 1
    assert cs[2].answer == s[2]


def test_decimal_not_sentence_boundary():
    # 2 sentences, forced through the sentence splitter with a tiny limit
    cs = _chunk("# D\n## S\nCosts 4.99 USD. Free over 50 USD.", max_chars=20, overlap_chars=0)
    assert [c.answer for c in cs] == ["Costs 4.99 USD.", "Free over 50 USD."]


def test_small_table_one_chunk():
    md = "# D\n## T\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    cs = _chunk(md)
    assert len(cs) == 1
    assert cs[0].answer.splitlines()[:2] == ["| a | b |", "|---|---|"]


def _big_table(n=40):
    rows = [f"| row{i:02d} | value {i:02d} |" for i in range(n)]
    return ["| name | value |", "|---|---|"] + rows, rows


def test_large_table_split_by_rows_with_header():
    lines, rows = _big_table()
    cs = _chunk("# D\n## T\n" + "\n".join(lines))
    assert len(cs) > 1
    for c in cs:
        ls = c.answer.splitlines()
        assert ls[0] == "| name | value |" and ls[1] == "|---|---|"
        assert len(c.answer) <= 400
    for r in rows:
        assert sum(c.answer.splitlines().count(r) for c in cs) == 1


def test_table_chunks_have_no_overlap():
    lines, rows = _big_table()
    cs = _chunk("# D\n## T\n" + "\n".join(lines))
    sets = [set(c.answer.splitlines()[2:]) for c in cs]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])


def test_table_not_overlapped_with_neighbouring_paragraphs():
    lines, _ = _big_table()
    intro = _sentence(0, 100) + " " + _sentence(1, 60)
    outro = _sentence(2, 100) + " " + _sentence(3, 60)
    cs = _chunk("# D\n## T\n" + intro + "\n\n" + "\n".join(lines) + "\n\n" + outro)
    assert cs[0].answer == intro
    assert cs[-1].answer == outro


def test_pipe_in_prose_is_not_a_table():
    cs = _chunk("# D\n## P\nPay by card | PayPal is also fine.")
    assert len(cs) == 1
    assert cs[0].answer == "Pay by card | PayPal is also fine."


def test_bullet_list_kept_whole_within_paragraph():
    items = [f"- item number {i} of the list" for i in range(4)]
    cs = _chunk("# D\n## L\n" + "\n".join(items))
    assert len(cs) == 1
    assert all(it in cs[0].answer for it in items)


def test_faq_multi_questions():
    md = "## Delivery\n### What are the delivery charges? | How much is postage?\nStandard delivery costs 4.99 USD."
    cs = _chunk(md, "faq")
    assert len(cs) == 1
    c = cs[0]
    assert c.questions == "What are the delivery charges?\nHow much is postage?"
    assert c.category == "Delivery"
    assert c.section_path == "Delivery > What are the delivery charges?"
    assert c.content_type == "faq"


def test_group_key_shared_within_section():
    paras = ["P%d " % i + _sentence(i, 147) for i in range(3)]
    md = "# D\n## One\n" + "\n\n".join(paras) + "\n## Two\nshort."
    cs = _chunk(md)
    one = [c for c in cs if c.section_path.endswith("One")]
    two = [c for c in cs if c.section_path.endswith("Two")]
    assert len(one) == 3 and len(two) == 1
    assert len({c.group_key for c in one}) == 1
    assert one[0].group_key == "doc.md#1:D > One"
    assert two[0].group_key != one[0].group_key


def test_preamble_and_empty_parent_sections():
    cs = _chunk("intro text.\n\n# Title\n## Sub\nbody.")
    assert [c.answer for c in cs] == ["intro text.", "body."]
    assert cs[0].questions == "Title" and cs[0].section_path == "Title"


def test_no_content_lost():
    para = _long_paragraph()
    cs = _chunk("# D\n## S\n" + para)
    # strip overlap prefixes and rebuild
    rebuilt = cs[0].answer
    for prev, nxt in zip(cs, cs[1:]):
        ov = _overlap_of(prev.answer, nxt.answer)
        rebuilt += " " + nxt.answer[len(ov):].strip()
    assert re.sub(r"\s+", " ", rebuilt) == re.sub(r"\s+", " ", para)


# ---- fix round 1 ----

def test_numbered_list_markers_are_not_sentence_ends():
    from app.knowledge.chunker import _split_sentences

    sents = _split_sentences("To return:\n1. Pack the item.\n2. Print the label.")
    assert [s.strip() for s in sents] == ["To return:", "1. Pack the item.", "2. Print the label."]


def test_long_numbered_list_splits_between_items():
    steps = [f"{i}. " + _sentence(i, 87) for i in range(1, 8)]
    assert all(len(s) == 90 for s in steps)
    para = "\n".join(steps)
    assert len(para) > 400
    cs = _chunk("# D\n## How to return\n" + para)
    assert len(cs) >= 2
    seen = []
    for c in cs:
        for line in c.answer.splitlines():
            assert re.match(r"\d+\. Sentence number \d+ says x+\.$", line), line
            seen.append(line)
    assert seen == steps


def test_abbreviations_do_not_end_sentences():
    from app.knowledge.chunker import _split_sentences

    text = "Ship with a carrier, e.g. Royal Mail, in the U.S. only. Items i.e. parcels vary. Done etc. Next one."
    sents = [s.strip() for s in _split_sentences(text)]
    assert sents == [
        "Ship with a carrier, e.g. Royal Mail, in the U.S. only.",
        "Items i.e. parcels vary.",
        "Done etc. Next one.",
    ]


def test_paragraph_with_abbreviations_splits_on_real_sentences():
    s1 = "Please use a tracked carrier, e.g. Royal Mail or DHL, when sending parcels within the U.S. or the U.K. today."
    s2 = "Approx. delivery takes 5 days vs. 3 days for express, and the no. of attempts is limited to two overall."
    s3 = "Keep the receipt for your records as proof of postage, i.e. the slip the clerk gives you at the counter."
    assert all(110 > len(x) > 90 for x in (s1, s2, s3))
    cs = _chunk("# D\n## S\n" + " ".join([s1, s2, s3]), max_chars=130, overlap_chars=0)
    assert [c.answer for c in cs] == [s1, s2, s3]
    for c in cs:
        assert not c.answer.endswith(("e.g.", "i.e.", "U.S.", "vs.", "Approx."))


def test_no_overlap_when_only_post_abbreviation_fragment_fits():
    a = _sentence(0, 100)
    b = "Always ship with a fully tracked and insured carrier service, e.g. Royal Mail, for returns."
    c = _sentence(2, 100)
    assert len(b) > 80 and len("Royal Mail, for returns.") < 80
    cs = _chunk("# D\n## S\n" + " ".join([a, b, c]), max_chars=120, overlap_chars=80)
    assert [x.answer for x in cs] == [a, b, c]


def test_group_key_differs_for_same_path_sections_and_preamble():
    md = "# R\n## Notes\nfirst body.\n# R\n## Notes\nsecond body."
    cs = _chunk(md)
    assert len(cs) == 2
    assert cs[0].section_path == cs[1].section_path == "R > Notes"
    assert cs[0].group_key != cs[1].group_key
    pre = _chunk("intro.\n\n# T\nbody of t.")
    assert pre[0].section_path == pre[1].section_path == "T"
    assert pre[0].group_key != pre[1].group_key


def test_leading_bom_is_stripped():
    cs = _chunk("\ufeff# Returns\n## Window\nWithin 30 days.")
    assert len(cs) == 1
    assert cs[0].section_path == "Returns > Window"


def test_section_category_override():
    md = (
        "# Guide\n\nIntro text.\n\n"
        "## Jeans\n<!-- product_category: apparel -->\nJeans are denim.\n\n"
        "### Sizing\n\nPick your usual size.\n\n"
        "## Phones\n\nPhones have batteries.\n\n"
        "### Cases\n<!-- product_category: general -->\n\nCases protect phones.\n"
    )
    drafts = chunk_markdown(md, "manual", source="doc.md", product_category="electronics")
    by_title = {d.section_path.split(" > ")[-1]: d.product_category for d in drafts}
    assert by_title == {
        "Guide": "electronics",
        "Jeans": "apparel",
        "Sizing": "apparel",
        "Phones": "electronics",
        "Cases": "general",
    }
    assert all("product_category" not in d.answer for d in drafts)
    jeans = next(d for d in drafts if d.section_path.endswith("Jeans"))
    assert jeans.answer == "Jeans are denim."


def test_section_category_unknown_raises():
    md = "## A\n<!-- product_category: toys -->\nText.\n"
    with pytest.raises(ValueError):
        chunk_markdown(md, "manual", source="doc.md")
