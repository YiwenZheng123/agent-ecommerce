"""Knowledge material files: a first-line HTML comment declares the content type."""

import re
from pathlib import Path

CONTENT_TYPES: tuple[str, ...] = ("faq", "policy", "manual", "spec")
_HEADER_RE = re.compile(r"^\s*<!--\s*content_type:\s*(\S+?)\s*-->\s*$")


def read_material(path: str | Path) -> tuple[str, str]:
    """Return (content_type, body) with the header line removed.

    Raises ValueError when the header is missing or the type is unknown.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    first, _, rest = text.partition("\n")
    m = _HEADER_RE.match(first)
    if not m:
        raise ValueError(f"{path}: first line must be '<!-- content_type: <type> -->'")
    content_type = m.group(1)
    if content_type not in CONTENT_TYPES:
        raise ValueError(f"{path}: unknown content_type '{content_type}'")
    return content_type, rest.lstrip("\n")
