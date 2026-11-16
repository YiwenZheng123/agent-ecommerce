"""Structure-aware Markdown chunker (pure functions, no IO).

Rules (spec section 6): split by heading section first; a section whose body fits
`max_chars` is one chunk; an over-long section becomes one chunk per paragraph
(adjacent paragraphs are never merged); only a paragraph over the limit is split at
sentence boundaries; tables are atomic and split by rows with the header repeated.
Overlap is whole sentences only and never touches tables.
"""

import re
from dataclasses import dataclass

from app.knowledge.types import PRODUCT_CATEGORIES, ChunkDraft, is_key_clause

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_BOUNDARY_RE = re.compile(
    r"(?<=[.?!])\s+|(?<=[。？！])\s*|\n(?=[ \t]*(?:[-*+]\s|\d+[.)]\s))"
)
_ORDINAL_RE = re.compile(r"\s*(?:\d+|[A-Za-z])\.")
_INITIALISM_RE = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]\.")
_ABBREVIATIONS = frozenset(
    "e.g i.e etc vs approx no nos mr mrs ms dr st inc ltd co corp fig est min max tel ref".split()
)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_CATEGORY_MARKER_RE = re.compile(r"^\s*<!--\s*product_category:\s*(\S+?)\s*-->\s*$")


@dataclass
class _Unit:
    kind: str  # "para" | "table"
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class _Piece:
    own: str
    kind: str  # "text" (sentence-aligned) | "table" | "hard" (char split)


def _is_table_start(lines: list[str], i: int) -> bool:
    return (
        lines[i].lstrip().startswith("|")
        and i + 1 < len(lines)
        and lines[i + 1].lstrip().startswith("|")
        and bool(_TABLE_SEP_RE.match(lines[i + 1]))
    )


def _parse_units(body_lines: list[str]) -> list[_Unit]:
    units: list[_Unit] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            units.append(_Unit("para", para[:]))
            para.clear()

    i = 0
    while i < len(body_lines):
        line = body_lines[i]
        if not line.strip():
            flush()
            i += 1
        elif _is_table_start(body_lines, i):
            flush()
            j = i + 2
            while j < len(body_lines) and body_lines[j].lstrip().startswith("|"):
                j += 1
            units.append(_Unit("table", [ln.rstrip() for ln in body_lines[i:j]]))
            i = j
        else:
            para.append(line.rstrip())
            i += 1
    flush()
    return units


def _is_false_boundary(text: str, end_of_punct: int) -> bool:
    """True when the `.` before `end_of_punct` is a list ordinal or an abbreviation."""
    line_start = text.rfind("\n", 0, end_of_punct) + 1
    prefix = text[line_start:end_of_punct]
    if _ORDINAL_RE.fullmatch(prefix):
        return True
    word_m = re.search(r"(\S+)$", prefix)
    if not word_m:
        return False
    word = word_m.group(1).lstrip("(\"'[")
    if _INITIALISM_RE.fullmatch(word):
        return True
    return word.rstrip(".").lower() in _ABBREVIATIONS


def _split_sentences(text: str) -> list[str]:
    """Sentences with their trailing separator kept, so joining restores the text.

    Not a boundary: a list ordinal (`1.`), a known abbreviation (`e.g.`), an
    initialism (`U.S.`), a decimal point. A line break before a list item is one.
    """
    out: list[str] = []
    start = 0
    for m in _BOUNDARY_RE.finditer(text):
        if text[m.start() - 1 : m.start()] == "." and _is_false_boundary(text, m.start()):
            continue
        out.append(text[start : m.end()])
        start = m.end()
    out.append(text[start:])
    return [s for s in out if s.strip()]


def _split_paragraph(text: str, max_chars: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            pieces.append(_Piece("".join(cur).strip(), "text"))
            cur.clear()

    for sent in _split_sentences(text):
        if len(sent.strip()) > max_chars:
            flush()
            s = sent.strip()
            for k in range(0, len(s), max_chars):  # last-resort hard split
                pieces.append(_Piece(s[k : k + max_chars], "hard"))
            continue
        if cur and len("".join(cur) + sent.rstrip()) > max_chars:
            flush()
        cur.append(sent)
    flush()
    return pieces


def _split_table(lines: list[str], max_chars: int) -> list[_Piece]:
    header, rows = lines[:2], lines[2:]
    pieces: list[_Piece] = []
    cur: list[str] = []
    for row in rows:
        if cur and len("\n".join(header + cur + [row])) > max_chars:
            pieces.append(_Piece("\n".join(header + cur), "table"))
            cur = []
        cur.append(row)
    if cur:
        pieces.append(_Piece("\n".join(header + cur), "table"))
    return pieces


def _tail_sentences(text: str, overlap_chars: int) -> str:
    """Trailing whole sentences of `text` whose total length fits `overlap_chars`."""
    if overlap_chars <= 0:
        return ""
    taken: list[str] = []
    for s in reversed(_split_sentences(text)):
        candidate = "".join([s] + taken).strip()
        if len(candidate) > overlap_chars:
            break
        taken.insert(0, s)
    return "".join(taken).strip()


def _section_pieces(units: list[_Unit], max_chars: int) -> list[_Piece]:
    body = "\n\n".join(u.text for u in units)
    if len(body) <= max_chars:
        kind = "table" if all(u.kind == "table" for u in units) else "text"
        return [_Piece(body, kind)]
    pieces: list[_Piece] = []
    for u in units:
        if u.kind == "table":
            if len(u.text) <= max_chars:
                pieces.append(_Piece(u.text, "table"))
            else:
                pieces.extend(_split_table(u.lines, max_chars))
        elif len(u.text) <= max_chars:
            pieces.append(_Piece(u.text, "text"))
        else:
            pieces.extend(_split_paragraph(u.text, max_chars))
    return pieces


def _with_overlap(pieces: list[_Piece], overlap_chars: int) -> list[str]:
    answers: list[str] = []
    for idx, p in enumerate(pieces):
        prefix = ""
        if idx and p.kind == "text" and pieces[idx - 1].kind == "text":
            prefix = _tail_sentences(pieces[idx - 1].own, overlap_chars)
        answers.append(f"{prefix} {p.own}" if prefix else p.own)
    return answers


def _split_sections(text: str, source: str) -> list[tuple[int, list[str], str, list[str]]]:
    """Return (level, path_titles, raw_title, body_lines) per heading, plus a level-0 preamble."""
    sections: list[tuple[int, list[str], str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    preamble: list[str] = []
    first_title: str | None = None
    cur_body: list[str] | None = None
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            first_title = first_title or title
            stack = [s for s in stack if s[0] < level] + [(level, title)]
            cur_body = []
            sections.append((level, [t for _, t in stack], title, cur_body))
        elif cur_body is None:
            preamble.append(line)
        else:
            cur_body.append(line)

    if any(ln.strip() for ln in preamble):
        title = first_title or source
        sections.insert(0, (0, [title], title, preamble))
    return sections


def chunk_markdown(
    text: str,
    content_type: str,
    *,
    source: str,
    product_category: str = "general",
    max_chars: int = 400,
    overlap_chars: int = 80,
) -> list[ChunkDraft]:
    drafts: list[ChunkDraft] = []
    text = text.removeprefix("﻿")
    # (heading level, effective product category) of the open ancestor headings.
    cat_stack: list[tuple[int, str]] = []
    for ordinal, (level, path_titles, raw_title, body_lines) in enumerate(_split_sections(text, source)):
        cat_stack = [c for c in cat_stack if c[0] < level]
        section_cat = cat_stack[-1][1] if cat_stack else product_category
        first = next((i for i, ln in enumerate(body_lines) if ln.strip()), None)
        marker = _CATEGORY_MARKER_RE.match(body_lines[first]) if first is not None else None
        if marker:
            section_cat = marker.group(1)
            if section_cat not in PRODUCT_CATEGORIES:
                raise ValueError(f"{source}: unknown product_category '{section_cat}' in section '{raw_title}'")
            body_lines = body_lines[:first] + body_lines[first + 1 :]
        if level:  # the preamble is not an ancestor of anything
            cat_stack.append((level, section_cat))
        units = _parse_units(body_lines)
        if not units:
            continue

        if content_type == "faq":
            qs = [q.strip() for q in raw_title.split(" | ") if q.strip()] or [raw_title]
        else:
            qs = [raw_title]
        titles = path_titles[:-1] + [qs[0]]
        section_path = " > ".join(titles)
        category = " > ".join(titles[:-1]) if len(titles) > 1 else titles[0]
        questions = "\n".join(qs)
        # The ordinal keeps same-path sections (and the preamble) in separate groups.
        group_key = f"{source}#{ordinal}:{section_path}"

        pieces = _section_pieces(units, max_chars)
        for answer in _with_overlap(pieces, overlap_chars):
            drafts.append(
                ChunkDraft(
                    category=category,
                    questions=questions,
                    answer=answer,
                    section_path=section_path,
                    content_type=content_type,
                    is_key_clause=is_key_clause(answer),
                    group_key=group_key,
                    product_category=section_cat,
                )
            )
    return drafts
