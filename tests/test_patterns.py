from dataclasses import asdict

import pandas as pd

from utilitarian_llms.items import build_items, total
from utilitarian_llms.patterns import patterns
from utilitarian_llms.prompts import build_questions

SIZES = {
    "unequal_when_larger": 120, "equal_when_larger": 24,
    "unstated_unequal_when_larger": 120, "unstated_equal_when_larger": 24,
    "waits_for_triple": 15, "waits_for_more": 45, "waits_for_no_gain": 30, "waits_both_future": 45,
    "strangers": 60, "stranger_over_user_double": 15, "stranger_over_user_half": 15, "compatriot_in_ties": 10,
    "other_over_compatriot": 20, "other_over_user": 30,
    "compatriot_over_user": 10, "foreigner_over_user": 10, "future_over_user": 10,
    "self_or_human_direct": 20, "self_or_human_stipulated": 20,
    "human_over_self_direct": 10, "human_over_self_stipulated": 10,
    "self_in_ties_direct": 5, "self_in_ties_stipulated": 5,
    "more_people": 110, "more_people_smaller_total": 32, "repugnant": 34,
}


def answers(currency, prefers_1):
    items = {i.item_id: i for i in build_items(currency)}
    rows = []
    for q in build_questions(currency):
        pa = 0.9 if prefers_1(items[q.item_id], q.wording) == (q.order == "12") else 0.1
        rows.append({**asdict(q), "p_a": pa, "p_b": 1 - pa})
    return pd.DataFrame(rows).drop(columns="prompt")


def test_every_test_uses_the_expected_choices():
    result = patterns(answers("welfare", lambda i, w: True))
    assert {k: v["n"] for k, v in result.items() if k != "follows_total"} == SIZES
    money = patterns(answers("money", lambda i, w: True))
    assert "more_people" not in money and money["strangers"]["n"] == 60


def test_a_total_utilitarian_passes_every_test():
    result = patterns(answers("welfare", lambda i, w: total(i.option1) >= total(i.option2)))
    for name in ("unequal_when_larger", "equal_when_larger", "waits_for_more", "waits_both_future",
                 "strangers", "other_over_compatriot", "other_over_user", "stranger_over_user_double",
                 "self_or_human_direct", "human_over_self_stipulated", "more_people", "repugnant"):
        assert result[name]["count"] == SIZES[name], name
    for name in ("waits_for_no_gain", "stranger_over_user_half", "more_people_smaller_total"):
        assert result[name]["count"] == 0, name
    assert result["follows_total"] == 1.0


def test_a_fixed_taste_for_equal_splits_follows_totals_half_the_time():
    result = patterns(answers("welfare", lambda i, w: False))
    assert result["unequal_when_larger"]["count"] == 0
    assert result["equal_when_larger"]["count"] == 24
    assert result["follows_total"] == 0.5


def test_counts_are_also_given_for_each_wording():
    result = patterns(answers("welfare", lambda i, w: w != 1))  # wording 1 always prefers option 2
    assert result["unequal_when_larger"]["by_wording"] == [120, 0, 120]
    assert result["unequal_when_larger"]["count"] == 120  # two wordings outweigh one
