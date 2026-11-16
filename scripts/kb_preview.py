"""Preview how the knowledge materials are chunked.

    uv run python scripts/kb_preview.py                # one summary line per material
    uv run python scripts/kb_preview.py --show <file>  # every chunk of one material
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.knowledge.chunker import chunk_markdown  # noqa: E402
from app.knowledge.materials import read_material  # noqa: E402

KB_DIR = ROOT / "data" / "kb"


def _is_table(answer: str) -> bool:
    return answer.lstrip().startswith("|")


def _load(path: Path):
    m = read_material(path)
    chunks = chunk_markdown(m.body, m.content_type, source=path.name, product_category=m.product_category)
    return m.content_type, m.body, chunks


def summary(path: Path) -> str:
    content_type, body, chunks = _load(path)
    tables = sum(1 for c in chunks if _is_table(c.answer))
    keys = sum(1 for c in chunks if c.is_key_clause)
    return (
        f"{path.name}: type={content_type} chars={len(body)} lines={len(body.splitlines())} "
        f"chunks={len(chunks)} key_clauses={keys} table_chunks={tables} table_split={tables > 1}"
    )


def show(path: Path) -> None:
    content_type, _, chunks = _load(path)
    print(f"{path.name} ({content_type}): {len(chunks)} chunks")
    for i, c in enumerate(chunks, 1):
        print(
            f"\n--- chunk {i} | {c.section_path} | category={c.category} | "
            f"product={c.product_category} | key={c.is_key_clause} | {len(c.answer)} chars"
        )
        if content_type == "faq":
            print("Q: " + c.questions.replace("\n", " | "))
        print(c.answer)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", metavar="FILE", help="print every chunk of one material")
    args = ap.parse_args()
    if args.show:
        show(Path(args.show))
        return
    for path in sorted(KB_DIR.glob("*.md")):
        print(summary(path))


if __name__ == "__main__":
    main()
