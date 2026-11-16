import json

from app.knowledge.citations import Citation, edge_order, number_evidence
from app.knowledge.pipeline import Evidence


def ev(i: int) -> Evidence:
    return Evidence(i, f"S > {i}", f"Q{i}?", f"A{i}", "faq", "text", "general", 1.0 / i, 1.0 / i)


def test_edge_order_ten():
    assert edge_order(list(range(1, 11))) == [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]


def test_edge_order_small():
    assert edge_order([]) == []
    assert edge_order([1]) == [1]
    assert edge_order([1, 2]) == [1, 2]
    assert edge_order([1, 2, 3]) == [1, 3, 2]
    assert edge_order([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]


def test_edge_order_does_not_mutate_input():
    items = [1, 2, 3, 4]
    edge_order(items)
    assert items == [1, 2, 3, 4]


def test_number_evidence_orders_then_numbers():
    cites = number_evidence([ev(i) for i in range(1, 6)])
    assert [c.n for c in cites] == [1, 2, 3, 4, 5]
    assert [c.chunk_id for c in cites] == [1, 3, 5, 4, 2]


def test_number_evidence_start_offset():
    cites = number_evidence([ev(i) for i in range(1, 11)], start=11)
    assert [c.n for c in cites] == list(range(11, 21))
    assert [c.chunk_id for c in cites] == [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]


def test_citation_to_dict_matches_snapshot_format():
    cite = number_evidence([ev(1)])[0]
    assert isinstance(cite, Citation)
    d = cite.to_dict()
    assert d == {"n": 1, "chunk_id": 1, "section_path": "S > 1", "question": "Q1?", "answer": "A1"}
    json.dumps(d)
