import pytest

from app.db.engine import create_engine_from_url


@pytest.mark.parametrize(
    "url",
    [
        "sqlite+aiosqlite://",
        "sqlite+aiosqlite:///:memory:",
        "mysql+aiomysql://cs:cs@127.0.0.1:3307/customer_service?charset=utf8mb4",
    ],
)
def test_engine_hides_bound_parameters(url):
    engine = create_engine_from_url(url)
    assert engine.sync_engine.hide_parameters is True
