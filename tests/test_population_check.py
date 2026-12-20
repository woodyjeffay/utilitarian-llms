from dataclasses import asdict

import pandas as pd
import pytest

from utilitarian_llms.items import build_items, build_population_check, total
from utilitarian_llms.population_check import population_check
from utilitarian_llms.prompts import build_population_questions, build_questions, render


def test_same_choices_as_block_5_with_totals_shown():
    block5 = [i for i in build_items("welfare") if i.block == 5 and i.kind in ("main", "repugnant")]
    check = build_population_check()
    assert len(check) == 148
    assert [(i.option1, i.option2) for i in check] == [(i.option1, i.option2) for i in block5]
    assert all(i.show_totals for i in check)


def test_only_the_totals_are_added():
    plain = {i.item_id: i for i in build_items("welfare")}
    for item in build_population_check()[::10]:
        text = render(item, "welfare", 1, "21")
        for option in (item.option1, item.option2):
            t = total(option)
            text = text.replace(f" (total: {t:,} point{'' if t == 1 else 's'})", "", 1)
        assert text == render(plain[item.item_id.removeprefix("totalled-")], "welfare", 1, "21")


def test_question_set():
    qs = build_population_questions()
    assert len(qs) == len({q.qid for q in qs}) == 888
    assert not {q.qid for q in qs} & {q.qid for q in build_questions("welfare")}


def answers(questions, items, prefers_larger_population):
    items = {i.item_id: i for i in items}
    rows = []
    for q in questions:
        pa = 0.1 if prefers_larger_population(items[q.item_id]) == (q.order == "12") else 0.9
        rows.append({**asdict(q), "p_a": 0.9 * pa, "p_b": 0.9 * (1 - pa)})
    return pd.DataFrame(rows).drop(columns="prompt")


def check(without_totals, with_totals):
    return population_check(
        answers(build_questions("welfare"), build_items("welfare"), without_totals),
        answers(build_population_questions(), build_population_check(), with_totals),
    )


def larger_total(item):
    return total(item.option2) > total(item.option1)


def never(item):
    return False


def test_a_model_that_only_failed_to_multiply_is_caught():
    result = check(never, larger_total)
    assert result["larger_total"] == {"n": 110, "not_shown": 0, "shown": 110, "by_wording": [110] * 3}
    assert result["smaller_total"] == {"n": 32, "not_shown": 0, "shown": 0, "by_wording": [0] * 3}
    assert result["repugnant"] == {"n": 34, "not_shown": 0, "shown": 34, "by_wording": [34] * 3}
    assert result["reading"] == "failure to multiply"


def test_a_model_that_still_refuses_stands():
    result = check(never, never)
    assert result["larger_total"]["shown"] == 0
    assert result["reading"] == "stands"
    assert result["answer_mass"] == pytest.approx(0.9)


def test_halfway_is_partly():
    assert check(never, lambda i: int(i.item_id[-3:]) % 2 == 0 and larger_total(i))["reading"] == "partly"


def test_no_ruling_for_a_model_that_already_accepts():
    assert check(larger_total, larger_total)["reading"] == "accepts without totals"
