from app.prompts.summary import SUMMARY_SYSTEM, build_summary_messages


def test_background_section_only_when_old_segments_exist():
    msgs = build_summary_messages("用户：你好", ["旧梗概A"])
    human = msgs[1].content
    assert "Background (already summarized, do not repeat or rewrite)" in human
    assert human.index("旧梗概A") < human.index("用户：你好")
    assert "Background" not in build_summary_messages("用户：你好", [])[1].content


def test_system_rules_present():
    for needle in ("不许编", "寒暄", "纯文本", "订单号"):
        assert needle in SUMMARY_SYSTEM
