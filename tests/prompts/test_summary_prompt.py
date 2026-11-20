from app.prompts.summary import SUMMARY_SYSTEM, build_summary_messages


def test_background_section_only_when_old_segments_exist():
    msgs = build_summary_messages("用户：你好", ["旧梗概A"], 500)
    human = msgs[1].content
    assert "Background (already summarized, do not repeat or rewrite)" in human
    assert human.index("旧梗概A") < human.index("用户：你好")
    assert "Background" not in build_summary_messages("用户：你好", [], 500)[1].content


def test_limit_stated_from_max_chars():
    system = build_summary_messages("用户：你好", [], 437)[0].content
    assert "不超过 437 字" in system
    assert "{max_chars}" not in system


def test_summary_prompt_has_no_eval_text():
    import json
    from pathlib import Path

    from app.prompts import summary as summary_module

    prompt = " ".join(v for k, v in vars(summary_module).items() if isinstance(v, str) and not k.startswith("__"))
    prompt = " ".join(prompt.split()).lower()
    assert "你是电商客服系统的对话摘要器" in prompt  # the constants were actually collected
    cases = Path(__file__).parents[2] / "evals" / "summary_cases.jsonl"
    for line in cases.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        for _, text in case["dialogue"]:
            assert " ".join(text.split()).lower() not in prompt, text
        for seg in case["background"]:
            assert " ".join(seg.split()).lower() not in prompt, seg
        for item in case["must_keep"]:
            for alt in item.split("|"):
                if len(alt) >= 5:  # shorter ones are generic words ("退款", "取消") the rules legitimately use
                    assert alt.lower() not in prompt, alt
        for model in case.get("models", []):
            assert model.lower() not in prompt, model


def _prompt_constants() -> str:
    from app.prompts import summary as summary_module

    return " ".join(v for k, v in vars(summary_module).items() if isinstance(v, str) and not k.startswith("__"))


def _eval_cases() -> list[dict]:
    import json
    from pathlib import Path

    path = Path(__file__).parents[2] / "evals" / "summary_cases.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_summary_prompt_has_no_eval_numbers_or_models():
    import re

    prompt = _prompt_constants().lower()
    for case in _eval_cases():
        texts = [t for _, t in case["dialogue"]] + case["background"] + case["must_keep"]
        for num in {n for t in texts for n in re.findall(r"\d{4,}", t)}:
            assert num not in prompt, num
        for model in case.get("models", []):
            assert model.lower() not in prompt, model


def test_summary_prompt_has_no_eval_cjk_ngrams():
    import re

    n = 6
    prompt_runs = re.findall(r"[一-鿿]+", _prompt_constants())
    for case in _eval_cases():
        texts = [t for _, t in case["dialogue"]] + case["background"] + [a for m in case["must_keep"] for a in m.split("|")]
        for text in texts:
            for run in re.findall(r"[一-鿿]+", text):
                for i in range(len(run) - n + 1):
                    gram = run[i : i + n]
                    assert not any(gram in p for p in prompt_runs), (case["id"], gram)


def test_system_rules_present():
    for needle in ("不许编", "寒暄", "纯文本", "订单号"):
        assert needle in SUMMARY_SYSTEM


def test_guards_cover_compress_prompt():
    from app.prompts.summary import COMPRESS_SYSTEM

    assert COMPRESS_SYSTEM in _prompt_constants()  # the anti-leak guards above scan it too


def test_compress_messages_state_limit_and_carry_draft():
    from app.prompts.summary import build_compress_messages

    system, human = build_compress_messages("草稿", 437)
    assert "不超过 437 字" in system.content and "{max_chars}" not in system.content
    assert human.content.endswith("草稿")
    for needle in ("订单号", "手机号", "型号", "金额", "诉求", "尚未解决", "不许加入"):
        assert needle in system.content


def test_compress_messages_state_draft_length_and_target():
    from app.prompts.summary import build_compress_messages

    system, human = build_compress_messages("草" * 600, 500)
    assert "600" in system.content and "500" in system.content
    assert "{" not in system.content
