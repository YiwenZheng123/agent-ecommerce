from evals.run_flywheel_eval import fabricated_numbers, rule_problems


def test_fabricated_numbers_allows_numbers_from_raw_and_candidates():
    assert fabricated_numbers("Returns within 30 days.", "can I return after 30 days?", []) == []
    assert fabricated_numbers("Refunds take 5 days.", "refund time?", ["Is the refund 5 days?"]) == []


def test_fabricated_numbers_flags_invented_digits_and_words():
    assert fabricated_numbers("Within 30 days, fee $9.99.", "how long?", []) == ["30", "9.99"]
    assert fabricated_numbers("Thirty days.", "how long?", []) == ["thirty"]


def test_fabricated_numbers_ignores_placeholder():
    assert fabricated_numbers("(needs human answer)", "how long?", []) == []


def test_rule_problems_checks_question_mark_and_keywords():
    case = {"must_keep": ["refund|money back", "paypal"]}
    assert rule_problems(case, "How long does a PayPal refund take?") == []
    assert rule_problems(case, "PayPal refund time") == ["does not end with '?'"]
    assert rule_problems(case, "How long does a refund take?") == ["missing 'paypal'"]
