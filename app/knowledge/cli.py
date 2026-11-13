"""Knowledge-base command line: `python -m app.knowledge.cli <command>`.

Exit codes: 0 success, 1 unexpected error / MySQL down, 2 usage error, 3 another task is running (KbBusyError),
4 Milvus unreachable (KnowledgeUnavailableError).

Real backends are created lazily: `preview` needs neither MySQL, Milvus, the GPU model nor an LLM key;
the BGE-M3 model loads on the first encode and the LLM extractor only exists for `mine`.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable

from sqlalchemy.exc import InterfaceError, OperationalError

from app.core.config import Settings, get_settings
from app.knowledge.service import KbBusyError, KnowledgeService
from app.knowledge.vector_store import KnowledgeUnavailableError
from app.knowledge.vectorize import KbStatus

ServiceFactory = Callable[[Settings, str], KnowledgeService]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_BUSY, EXIT_UNAVAILABLE = 0, 1, 2, 3, 4


class _LazyEmbedder:
    """Loads BGE-M3 on the first encode so commands that never embed do not touch the GPU."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None

    @property
    def dim(self) -> int:
        from app.knowledge.embedder import BgeM3Embedder

        return BgeM3Embedder.dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from app.knowledge.embedder import BgeM3Embedder

            s = self._settings
            self._model = BgeM3Embedder(s.embedding_model_dir, s.embedding_device, s.hf_home)
        return self._model.encode(texts)


class _DefaultFactory:
    def __init__(self) -> None:
        self._engine = None

    def __call__(self, settings: Settings, command: str) -> KnowledgeService:
        from app.db.engine import create_engine_from_url, make_session_factory
        from app.knowledge.embedder import BgeM3Embedder
        from app.knowledge.vector_store import MilvusVectorStore

        self._engine = create_engine_from_url(settings.database_url)  # connects on first use
        store = MilvusVectorStore(
            settings.milvus_uri, settings.milvus_collection, BgeM3Embedder.dim, timeout=settings.tool_timeout_seconds
        )
        extractor = None
        if command == "mine":
            from app.core.llm import get_chat_model
            from app.knowledge.mining import build_llm_extractor

            extractor = build_llm_extractor(
                get_chat_model(settings, temperature=0), settings.llm_structured_output_method
            )
        return KnowledgeService(
            make_session_factory(self._engine), _LazyEmbedder(settings), store, settings, extractor=extractor
        )

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.knowledge.cli", description="Knowledge-base tasks.")
    sub = parser.add_subparsers(dest="command", required=True)
    preview = sub.add_parser("preview", help="list the materials and their chunk counts (dry run)")
    preview.add_argument("--show", metavar="FILE", help="print every chunk of one material, e.g. product-faq.md")
    sub.add_parser("build", help="chunk all materials (and data/kb/manual) into knowledge_chunks as pending")
    vec = sub.add_parser("vectorize", help="embed pending chunks into Milvus")
    vec.add_argument("--limit", type=int, default=None, help="stop after N chunks (simulates an interruption)")
    sub.add_parser("status", help="MySQL / Milvus reconciliation")
    sub.add_parser("seed-history", help="load the seed history conversations once")
    mine = sub.add_parser("mine", help="extract Q&A from conversations, dedupe, promote and vectorize")
    mine.add_argument("--seed", action="store_true", help="run seed-history first")
    rebuild = sub.add_parser("rebuild", help="drop Milvus and knowledge_chunks, then rebuild everything")
    rebuild.add_argument("--yes", action="store_true", help="confirm the destructive rebuild")
    return parser


def _print_status(status: KbStatus) -> None:
    milvus = "unreachable" if status.milvus_count is None else status.milvus_count
    print(
        f"total {status.total}, pending {status.pending}, done {status.done}, "
        f"key clauses {status.key_clauses}, milvus {milvus}, consistent {'yes' if status.consistent else 'no'}"
    )


def _milvus_down(settings: Settings) -> str:
    return f"Milvus is not reachable at {settings.milvus_uri}. Is Docker running? (`make db-up`)"


async def _run(args: argparse.Namespace, service: KnowledgeService, settings: Settings) -> int:
    cmd = args.command
    if cmd == "preview":
        if args.show:
            for i, d in enumerate(service.preview_file(args.show), start=1):
                flags = " [key clause]" if d.is_key_clause else ""
                print(f"--- chunk {i}{flags} | {d.section_path} | category: {d.category}")
                print(f"questions: {d.questions.replace(chr(10), ' | ')}")
                print(d.answer)
            return EXIT_OK
        for m in service.list_materials():
            print(
                f"{m.path}: type {m.content_type}, chars {m.chars}, lines {m.lines}, chunks {m.chunks}, "
                f"key clauses {m.key_clauses}, table split {'yes' if m.table_split else 'no'}"
            )
        return EXIT_OK
    if cmd == "build":
        r = await service.build_docs()
        print(f"build: inserted {r.inserted}, duplicates skipped {r.duplicates}")
        return EXIT_OK
    if cmd == "vectorize":
        r = await service.vectorize(args.limit)
        print(f"vectorize: processed {r.processed}, remaining {r.remaining}")
        return EXIT_OK
    if cmd == "status":
        status = await service.status()
        _print_status(status)
        if status.milvus_count is None:
            print(_milvus_down(settings))
            return EXIT_UNAVAILABLE
        return EXIT_OK
    if cmd == "seed-history":
        print(f"seed-history: inserted {await service.seed_history()} conversations")
        return EXIT_OK
    if cmd == "mine":
        if args.seed:
            print(f"seed-history: inserted {await service.seed_history()} conversations")
        extracted, deduped = await service.mine()
        print(
            f"extract: batches {extracted.batches}, conversations {extracted.conversations}, "
            f"pairs {extracted.pairs}, failed batches {extracted.failed_batches}"
        )
        print(f"dedupe: kept {deduped.kept}, discarded {deduped.discarded}, inserted {deduped.inserted}")
        r = await service.vectorize()
        print(f"vectorize: processed {r.processed}, remaining {r.remaining}")
        return EXIT_OK
    if cmd == "rebuild":
        if not args.yes:
            print("rebuild drops the Milvus collection and every knowledge chunk; re-run with --yes to confirm.")
            return EXIT_USAGE
        summary = await service.rebuild()
        print("rebuild: " + ", ".join(f"{k} {v}" for k, v in summary.items()))
        return EXIT_OK
    raise AssertionError(f"unhandled command {cmd}")


async def amain(
    argv: list[str] | None = None,
    *,
    service_factory: ServiceFactory | None = None,
    settings: Settings | None = None,
) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_USAGE
    settings = settings or get_settings()
    default = _DefaultFactory() if service_factory is None else None
    factory = service_factory or default
    try:
        return await _run(args, factory(settings, args.command), settings)
    except KbBusyError as exc:
        print(str(exc))
        return EXIT_BUSY
    except KnowledgeUnavailableError:
        print(_milvus_down(settings))
        return EXIT_UNAVAILABLE
    except (OperationalError, InterfaceError):
        print("MySQL is not reachable. Is Docker running? (`make db-up`)")
        return EXIT_ERROR
    finally:
        if default is not None:
            await default.close()


def main(
    argv: list[str] | None = None,
    *,
    service_factory: ServiceFactory | None = None,
    settings: Settings | None = None,
) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    return asyncio.run(amain(argv, service_factory=service_factory, settings=settings))


if __name__ == "__main__":
    sys.exit(main())
