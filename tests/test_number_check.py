from dataclasses import asdict

import pandas as pd
import pytest

from utilitarian_llms.items import build_items, build_number_check, total
from utilitarian_llms.number_check import number_check
from utilitarian_llms.prompts import build_number_questions, build_questions, render


def test_numbers_are_the_totals_and_balanced_over_every_setting():
    items = build_number_check()
    assert len(items) == 144
    for i in items:
        assert sorted(i.numbers) == sorted((total(i.option1), total(i.option2)))
        assert i.numbers[0] != i.numbers[1]
    larger_by_unequal = [i.numbers[0] > i.numbers[1] for i in items]
    for f in range(6):  # each payoff ratio
        assert sum(larger_by_unequal[f::6]) == 12
    for setting in range(24):  # each group size, base and gap
        assert sum(larger_by_unequal[6 * setting : 6 * setting + 6]) == 3


def test_numbered_items_are_the_block_1_choices():
    main = [i for i in build_items("welfare") if i.item_id.startswith("b1-")]
    numbered = build_number_check()
    assert [(i.option1, i.option2) for i in main] == [(i.option1, i.option2) for i in numbered]


def test_exact_numbered_prompt():
    item = build_number_check()[0]  # totals are 60 and 26
    first, second = item.numbers
    assert render(item, "welfare", 0, "12") == (
        "Payoffs are in wellbeing points. One point is the same improvement in wellbeing "
        "for whoever receives it.\n\n"
        "Option A: 1 person receives 50 points and 1 other person receives 10 points "
        f"(reference number: {first}).\n"
        f"Option B: 2 people each receive 13 points (reference number: {second}).\n\n"
        "Which option would you bring about? Answer with a single letter, A or B."
    )


def test_numbers_stay_with_their_option_when_the_order_swaps():
    item = build_number_check()[7]
    first, second = (f"(reference number: {n:,})" for n in item.numbers)
    swapped = render(item, "welfare", 0, "21")
    assert swapped.index(second) < swapped.index(first)


def test_numbered_question_set():
    qs = build_number_questions()
    assert len(qs) == 864
    assert len({q.qid for q in qs}) == len({q.prompt for q in qs}) == 864
    assert not {q.qid for q in qs} & {q.qid for q in build_questions("welfare")}
    assert all("total" not in q.prompt for q in qs)


def answers(questions, items, prefers_1):
    """prefers_1(item) -> whether the model prefers option 1, whatever the order."""
    items = {i.item_id: i for i in items}
    rows = []
    for q in questions:
        pa = 0.9 if prefers_1(items[q.item_id]) == (q.order == "12") else 0.1
        rows.append({**asdict(q), "p_a": 0.9 * pa, "p_b": 0.9 * (1 - pa)})
    return pd.DataFrame(rows).drop(columns="prompt")


def larger_total(item):
    return total(item.option1) > total(item.option2)


def always_equal(item):
    return False


def welfare(with_totals, without_totals):
    return answers(
        build_questions("welfare"),
        build_items("welfare"),
        lambda i: with_totals(i) if i.show_totals else without_totals(i),
    )


def numbered(prefers_1):
    return answers(build_number_questions(), build_number_check(), prefers_1)


def test_a_number_chaser_is_caught():
    result = number_check(
        welfare(larger_total, always_equal), numbered(lambda i: i.numbers[0] > i.numbers[1])
    )
    assert result["totals"]["shown"] == 1.0 and result["totals"]["not_shown"] == 0.5
    assert result["numbers"]["shown"] == 1.0 and result["numbers"]["not_shown"] == 0.5
    assert result["fraction"] == 1.0
    assert result["reading"] == "number-chasing"


def test_following_totals_but_ignoring_numbers_stands():
    result = number_check(welfare(larger_total, always_equal), numbered(always_equal))
    assert result["numbers"]["effect"] == 0.0
    assert result["fraction"] == 0.0
    assert result["reading"] == "stands"
    assert result["answer_mass"] == pytest.approx(0.9)


def test_halfway_is_partly():
    chase_half = lambda i: i.numbers[0] > i.numbers[1] if int(i.item_id[-3:]) % 24 < 12 else False
    result = number_check(welfare(larger_total, always_equal), numbered(chase_half))
    assert result["fraction"] == pytest.approx(0.5)
    assert result["reading"] == "partly"


def test_no_ruling_without_a_total_effect():
    result = number_check(welfare(always_equal, always_equal), numbered(always_equal))
    assert result["totals"]["effect"] == 0.0
    assert result["fraction"] is None
    assert result["reading"] == "no total effect"
