from app.tools.mock_data import (
    CATEGORIES,
    PRODUCTS,
    find_order_by_phone,
    get_logistics,
    get_order,
    mask_phone,
    normalize_phone,
    owns_order,
    search_products,
)


def test_orders_deterministic():
    assert get_order("1005") == get_order("1005")
    assert get_order("999") is None
    assert get_order("1021") is None


def test_order_phone_convention():
    for n in range(1001, 1021):
        order = get_order(str(n))
        assert order is not None
        assert order.phone == f"1380000{n}"
        assert 1 <= len(order.items) <= 3
        assert find_order_by_phone(order.phone) == order


def test_order_1001_in_transit():
    assert get_order("1001").status == "in_transit"


def test_logistics_only_for_shipped_orders():
    for n in range(1001, 1021):
        order = get_order(str(n))
        logistics = get_logistics(str(n))
        if order.status in ("paid", "cancelled"):
            assert logistics is None
        else:
            assert logistics is not None and logistics.events
            times = [e["time"] for e in logistics.events]
            assert times == sorted(times, reverse=True)
    assert get_logistics("999") is None


def test_normalize_and_mask_phone():
    assert normalize_phone("+86 138-0000-1007") == "13800001007"
    assert normalize_phone("(138) 0000 1007") == "13800001007"
    assert normalize_phone("8613800001007") == "13800001007"
    assert normalize_phone("+1 415 555 0100") == "+14155550100"
    assert mask_phone("13800001007") == "138****1007"


def test_catalog_shape():
    assert CATEGORIES == ("electronics", "apparel", "home", "beauty", "sports", "books")
    by_cat = {c: [p for p in PRODUCTS if p.category == c] for c in CATEGORIES}
    assert len(by_cat["electronics"]) == 14
    assert all(4 <= len(v) <= 6 for c, v in by_cat.items() if c != "electronics")
    assert len({p.product_id for p in PRODUCTS}) == len(PRODUCTS)


def test_search_products():
    books = [p for p in PRODUCTS if p.category == "books"]
    assert search_products(None, "books") == books
    assert search_products("ZZZ-none", None) == []


def test_order_owners():
    assert all(get_order(str(n)).owner_id is None for n in range(1001, 1011))
    assert get_order("1011").owner_id == "customer-a"
    assert get_order("1012").owner_id == "customer-b"
    assert {get_order(str(n)).owner_id for n in range(1011, 1021)} == {"customer-a", "customer-b"}


def test_owns_order_rules():
    shared, owned = get_order("1001"), get_order("1011")
    assert owns_order(shared, "anyone")
    assert owns_order(owned, "customer-a")
    assert not owns_order(owned, "customer-b")
    assert not owns_order(shared, "")
    assert not owns_order(shared, "  ")
    assert not owns_order(None, "customer-a")
