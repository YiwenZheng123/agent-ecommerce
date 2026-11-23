from evals.run_flywheel_eval import fabricated_numbers, rule_problems


def test_fabricated_numbers_allows_numbers_from_raw_and_candidates():
    assert fabricated_numbers("Returns within 30 days.", "can I return after 30 days?", []) == []
    assert fabricated_numbers("Refunds take 5 days.", "refund time?", ["Is the refund 5 days?"]) == []


def test_fabricated_numbers_flags_invented_digits_and_words():
    assert fabricated_numbers("Within 30 days, fee $9.99.", "how long?", []) == ["30", "9.99"]
    assert fabricated_numbers("Thirty days.", "how long?", []) == ["30"]


def test_fabricated_numbers_ignores_placeholder():
    assert fabricated_numbers("(needs human answer)", "how long?", []) == []


def test_rule_problems_checks_question_mark_and_keywords():
    case = {"must_keep": ["refund|money back", "paypal"]}
    assert rule_problems(case, "How long does a PayPal refund take?") == []
    assert rule_problems(case, "PayPal refund time") == ["does not end with '?'"]
    assert rule_problems(case, "How long does a refund take?") == ["missing 'paypal'"]


def test_fabricated_extended_number_words():
    for word in ("eleven", "fourteen", "seventy", "eighty", "hundred", "thousand", "million"):
        assert fabricated_numbers(f"About {word} days.", "how long?", []) != [], word


def test_fabricated_compound_and_chinese_numerals():
    assert fabricated_numbers("Twenty-one days.", "how long?", []) == ["21"]
    assert fabricated_numbers("七天内可以退货", "多久?", []) == ["7"]
    assert fabricated_numbers("三十天", "多久?", []) == ["30"]
    assert fabricated_numbers("两个工作日", "多久?", []) == ["2"]
    assert "unit:week" in fabricated_numbers("一周内到账", "多久?", [])


def test_fabricated_unnumbered_durations():
    assert fabricated_numbers("Usually within a week.", "how long?", []) == ["unit:week"]
    assert fabricated_numbers("About a month.", "how long?", []) == ["unit:month"]
    assert fabricated_numbers("Valid for a year.", "how long?", []) == ["unit:year"]
    assert fabricated_numbers("It takes a fortnight.", "how long?", []) == ["unit:fortnight"]
    assert fabricated_numbers("It takes a couple of days.", "how long?", []) == ["vague:a couple of days"]
    assert fabricated_numbers("A few days.", "how long?", []) == ["vague:a few days"]


def test_fabricated_digit_word_equivalence_and_allowed_sources():
    assert fabricated_numbers("Within thirty days.", "can I return after 30 days?", []) == []
    assert fabricated_numbers("Within 30 days.", "within thirty days?", []) == []
    assert fabricated_numbers("七天", "is it 7 days?", []) == []
    assert fabricated_numbers("About a week.", "is it a week?", []) == []
    assert fabricated_numbers("About a week.", "how long?", ["Is a week enough?"]) == []
    assert fabricated_numbers("1,000 items", "I have 1000 items", []) == []
    assert fabricated_numbers("你好", "一下", []) == []  # bare 一 is not a number


def test_summarize_reports_candidate_only_dedup_and_judge_errors():
    from evals.run_flywheel_eval import MeaningVerdict, summarize

    ok = MeaningVerdict(preserved=True, reason="")

    def row(cands, dedup_ok, judge=ok):
        return {"case": {"candidates": cands}, "dedup_ok": dedup_ok, "rule_problems": [], "judge": judge, "fabricated": []}

    rows = [row([], True) for _ in range(18)] + [row([1], False), row([1], True)]
    s = summarize(rows)
    assert s["dedup_rate"] == 19 / 20 and s["cand_dedup_rate"] == 0.5 and not s["passed"]
    rows = [row([], True) for _ in range(5)] + [row([1], True)]
    assert summarize(rows)["passed"]
    assert not summarize(rows + [row([], True, judge=None)])["passed"]


def test_has_identifier():
    from evals.run_flywheel_eval import has_identifier

    assert has_identifier("Where is order 1008?")
    assert has_identifier("Where is parcel 1Z999AA10123456784?")
    assert has_identifier("Can I change the email to a.b@example.com?")
    assert has_identifier("What happened to order #12?")
    assert not has_identifier("How can I track an order?")
    assert not has_identifier("Does the X200 headphone have a warranty?")
    assert not has_identifier("Can I return an item within 30 days?")


def test_is_single_question():
    from evals.run_flywheel_eval import is_single_question

    assert is_single_question("How can I track my order?")
    assert not is_single_question("How can I track my order? When is the refund issued?")
    assert not is_single_question("How long is the return window?? Really?")
    assert not is_single_question("How can I track my order")
    assert not is_single_question("What is the return window and how long does a refund take?")
    assert not is_single_question("Can I return it or can I exchange it?")
    assert is_single_question("Can I return or exchange an item?")


def test_rule_problems_flags_identifier_and_multi_question():
    case = {"must_keep": ["order"]}
    assert "contains an identifier" in rule_problems(case, "Where is order 1008?")
    assert "not a single question" in rule_problems(case, "Where is my order? When does it ship?")


def test_has_identifier_allows_product_numbers_and_amounts():
    from evals.run_flywheel_eval import has_identifier

    for q in (
        "Does the TV support 1080p?",
        "Is the model 4500 in stock?",
        "Does it have a 5000mAh battery?",
        "Is free shipping above $100?",
        "Does the WH1000XM4 have a warranty?",
        "Is Bluetooth5 supported?",
        "Is the discount 1000%?",
    ):
        assert not has_identifier(q), q


def test_has_identifier_flags_keyword_ids_and_contacts():
    from evals.run_flywheel_eval import has_identifier

    for q in (
        "Where is order A1008?",
        "Where is order 1008?",
        "Where is parcel SF123456?",
        "Where is my package no. 998877?",
        "Why does tracking number SF1234567890 show nothing?",
        "Where is parcel 1Z999AA10123456784?",
        "Status of ticket #77?",
        "Call 555-867-5309?",
        "Is 5558675309 my number?",
    ):
        assert has_identifier(q), q
    assert not has_identifier("How can I track an order?")
    assert not has_identifier("Can I order 500 units?")
