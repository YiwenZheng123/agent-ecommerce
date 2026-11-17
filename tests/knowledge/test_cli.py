from app.core.config import Settings
from app.knowledge import cli
from app.knowledge.service import KbBusyError, KnowledgeService
from tests.knowledge.fakes import FakeEmbedder, FakeVectorStore
from tests.knowledge.test_service import write_materials


def settings_for(tmp_path) -> Settings:
    return Settings(llm_api_key="sk-test", kb_docs_dir=str(tmp_path), milvus_uri="http://127.0.0.1:19531", _env_file=None)


def factory_for(session_factory, store, settings):
    def factory(_settings: Settings, _command: str) -> KnowledgeService:
        return KnowledgeService(session_factory, FakeEmbedder(), store, settings, extractor=None)

    return factory


async def run_cli(argv, factory, settings):
    return await cli.amain(argv, service_factory=factory, settings=settings)


async def test_cli_status_exit_code_when_store_down(session_factory, tmp_path, capsys):
    settings = settings_for(tmp_path)
    store = FakeVectorStore()
    store.fail = True
    code = await run_cli(["status"], factory_for(session_factory, store, settings), settings)
    assert code == 4
    out = capsys.readouterr().out
    assert "Milvus is not reachable at http://127.0.0.1:19531. Is Docker running? (`make db-up`)" in out


async def test_cli_vectorize_exit_code_when_store_down(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    store = FakeVectorStore()
    factory = factory_for(session_factory, store, settings)
    assert await run_cli(["build"], factory, settings) == 0
    store.fail = True
    assert await run_cli(["vectorize"], factory, settings) == 4
    assert "Milvus is not reachable at http://127.0.0.1:19531" in capsys.readouterr().out


async def test_cli_build_vectorize_status_ok(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    store = FakeVectorStore()
    factory = factory_for(session_factory, store, settings)
    assert await run_cli(["build"], factory, settings) == 0
    assert await run_cli(["vectorize", "--limit", "2"], factory, settings) == 0
    assert await run_cli(["vectorize"], factory, settings) == 0
    capsys.readouterr()
    assert await run_cli(["status"], factory, settings) == 0
    out = capsys.readouterr().out
    assert "pending 0" in out and "consistent yes" in out


async def test_cli_preview_lists_materials(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    factory = factory_for(session_factory, FakeVectorStore(), settings)
    assert await run_cli(["preview"], factory, settings) == 0
    out = capsys.readouterr().out
    assert "faq.md" in out and "policy.md" in out
    assert await run_cli(["preview", "--show", "faq.md"], factory, settings) == 0
    assert "Standard delivery costs 4.99 USD." in capsys.readouterr().out


async def test_cli_rebuild_requires_yes(session_factory, tmp_path):
    settings = settings_for(tmp_path)
    factory = factory_for(session_factory, FakeVectorStore(), settings)
    assert await run_cli(["rebuild"], factory, settings) == 2


async def test_cli_busy_exit_code(session_factory, tmp_path):
    settings = settings_for(tmp_path)

    class Busy(KnowledgeService):
        async def build_docs(self):
            raise KbBusyError("another knowledge-base task is running")

    def factory(_settings, _command):
        return Busy(session_factory, FakeEmbedder(), FakeVectorStore(), settings, extractor=None)

    assert await run_cli(["build"], factory, settings) == 3


def test_cli_preview_needs_no_backends(tmp_path, capsys, monkeypatch):
    """The default factory must not load the GPU model or the LLM for `preview`."""
    write_materials(tmp_path)
    import app.knowledge.embedder as embedder_mod

    def boom(*args, **kwargs):
        raise AssertionError("embedder must not be created for preview")

    monkeypatch.setattr(embedder_mod.BgeM3Embedder, "__init__", boom)
    assert cli.main(["preview"], settings=settings_for(tmp_path)) == 0
    assert "faq.md" in capsys.readouterr().out


async def test_cli_preview_show_missing_or_invalid_file_is_a_usage_error(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    (tmp_path / "broken.md").write_text("# No header\n\nText.\n", encoding="utf-8")
    settings = settings_for(tmp_path)
    factory = factory_for(session_factory, FakeVectorStore(), settings)
    assert await run_cli(["preview", "--show", "nope.md"], factory, settings) == 2
    out = capsys.readouterr().out
    assert out.strip() == "not a knowledge material: nope.md"
    assert await run_cli(["preview", "--show", "broken.md"], factory, settings) == 2
    out = capsys.readouterr().out
    assert out.strip().splitlines() == [
        "Material broken.md is invalid: first line must be '<!-- content_type: <type> -->'"
    ]


async def test_cli_missing_tables_exit_code(session_factory, tmp_path, capsys):
    from sqlalchemy.exc import ProgrammingError

    settings = settings_for(tmp_path)

    class NoTables(KnowledgeService):
        async def status(self):
            raise ProgrammingError("SELECT", {}, Exception("(1146, \"Table 'knowledge_chunks' doesn't exist\")"))

    def factory(_settings, _command):
        return NoTables(session_factory, FakeEmbedder(), FakeVectorStore(), settings, extractor=None)

    assert await run_cli(["status"], factory, settings) == cli.EXIT_NO_TABLES == 5
    assert capsys.readouterr().out.strip() == "Knowledge tables are missing — run `make kb-init-db`."


async def test_cli_build_reports_stale_chunks(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    factory = factory_for(session_factory, FakeVectorStore(), settings)
    assert await run_cli(["build"], factory, settings) == 0
    faq = tmp_path / "faq.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("4.99 USD", "5.49 USD"), encoding="utf-8")
    capsys.readouterr()
    assert await run_cli(["build"], factory, settings) == 0
    out = capsys.readouterr().out
    assert "1 chunk(s) no longer match any material — run Rebuild everything to remove them" in out


async def test_cli_status_suggests_rebuild_when_counts_drift(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    store = FakeVectorStore()
    factory = factory_for(session_factory, store, settings)
    assert await run_cli(["build"], factory, settings) == 0
    assert await run_cli(["vectorize"], factory, settings) == 0
    store.vectors.popitem()  # done rows without a vector, nothing pending to vectorize
    capsys.readouterr()
    assert await run_cli(["status"], factory, settings) == 0
    assert "Rebuild everything" in capsys.readouterr().out


async def test_cli_outdated_schema_prints_rebuild_hint(session_factory, tmp_path, capsys):
    write_materials(tmp_path)
    settings = settings_for(tmp_path)
    store = FakeVectorStore()
    factory = factory_for(session_factory, store, settings)
    assert await run_cli(["build"], factory, settings) == 0
    store.schema_outdated = True
    for cmd in (["vectorize"], ["status"]):
        capsys.readouterr()
        assert await run_cli(cmd, factory, settings) == 4
        out = capsys.readouterr().out
        assert "make kb-rebuild" in out and "not reachable" not in out
