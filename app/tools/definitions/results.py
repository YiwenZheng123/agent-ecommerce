"""Helpers shared by list-returning tools (query_product, query_faq)."""


def truncation_hint(max_results: int) -> str:
    return (
        f"More than {max_results} results. "
        "Ask the user to narrow down (e.g. add a category or a more specific keyword)."
    )
