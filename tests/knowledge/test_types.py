from app.knowledge.types import CATEGORIES, fingerprint, is_key_clause, vector_text


def test_fingerprint_normalizes():
    assert fingerprint(" How  Much? ", "A\n b") == fingerprint("how much?", "a b")


def test_vector_text_order():
    assert vector_text("c", "q", "a") == "c\nq\na"


def test_is_key_clause():
    assert is_key_clause("Return within 30 days of delivery.")
    assert is_key_clause("Accidental damage is not covered.")
    assert is_key_clause("Standard delivery costs 4.99 USD.")
    assert not is_key_clause("We love our customers.")


def test_categories():
    assert len(CATEGORIES) == 12
    assert "gift cards" in CATEGORIES and CATEGORIES[-1] == "other"


def test_product_category_literal_is_the_whitelist_without_general():
    from typing import get_args

    from app.knowledge.types import PRODUCT_CATEGORIES, ProductCategory
    from app.tools.definitions import faq

    assert get_args(ProductCategory) == tuple(c for c in PRODUCT_CATEGORIES if c != "general")
    assert faq.ProductCategory is ProductCategory  # re-exported for the tool's schema
