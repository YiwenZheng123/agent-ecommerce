from app.services.chat_events import has_tool_markup


def test_has_tool_markup():
    assert has_tool_markup("<｜tool▁calls▁begin｜>")
    assert has_tool_markup("some DSML text")
    assert not has_tool_markup("Your order ships tomorrow.")
