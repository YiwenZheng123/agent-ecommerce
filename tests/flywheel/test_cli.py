from app.flywheel import cli
from app.flywheel.service import BackfillResult


async def test_backfill_exit_code_reflects_failures(monkeypatch, capsys):
    """`make flywheel-backfill` must not report success when rows were left unmatched."""
    outcomes = iter([BackfillResult(3, 0), BackfillResult(2, 1)])

    async def fake_backfill(settings):
        return next(outcomes)

    monkeypatch.setattr(cli, "_backfill", fake_backfill)
    monkeypatch.setattr(cli, "get_settings", lambda: None)
    assert await cli.amain(["backfill"]) == cli.EXIT_OK
    assert await cli.amain(["backfill"]) == cli.EXIT_ERROR
    out = capsys.readouterr().out.splitlines()
    assert out == ["processed 3 failed 0", "processed 2 failed 1"]
