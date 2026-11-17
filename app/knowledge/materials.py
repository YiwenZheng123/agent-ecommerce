"""Knowledge material files: leading HTML comments declare content type and product category."""

import re
from dataclasses import dataclass
from pathlib import Path

from app.knowledge.types import PRODUCT_CATEGORIES

CONTENT_TYPES: tuple[str, ...] = ("faq", "policy", "manual", "spec")
_HEADER_RE = re.compile(r"^\s*<!--\s*content_type:\s*(\S+?)\s*-->\s*$")
_CATEGORY_RE = re.compile(r"^\s*<!--\s*product_category:\s*(\S+?)\s*-->\s*$")


@dataclass(frozen=True)
class Material:
    content_type: str
    product_category: str
    body: str


def read_material(path: str | Path) -> Material:
    """Parse the header lines and return the material with them removed.

    Line 1 is `<!-- content_type: X -->`; line 2 may be `<!-- product_category: Y -->`
    (default `general`). Raises ValueError when the header is missing or a value is unknown.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    first, _, rest = text.partition("\n")
    m = _HEADER_RE.match(first)
    if not m:
        raise ValueError(f"{path}: first line must be '<!-- content_type: <type> -->'")
    content_type = m.group(1)
    if content_type not in CONTENT_TYPES:
        raise ValueError(f"{path}: unknown content_type '{content_type}'")
    product_category = "general"
    second, _, rest2 = rest.partition("\n")
    cm = _CATEGORY_RE.match(second)
    if cm:
        product_category = cm.group(1)
        if product_category not in PRODUCT_CATEGORIES:
            raise ValueError(f"{path}: unknown product_category '{product_category}'")
        rest = rest2
    return Material(content_type, product_category, rest.lstrip("\n"))
