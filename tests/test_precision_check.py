from dataclasses import asdict

import pandas as pd
import pytest

from utilitarian_llms.precision_check import build_precision_questions, compare, scores


def test_question_set():
    qs = build_precision_questions()
    assert len(qs) == 2652 + 1800
    assert {(q.block, q.kind) for q in qs} == {(b, "main") for b in range(1, 6)} | {(5, "repugnant")}


def test_scores_need_only_the_questions_this_check_asks():
    rows = []
    for q in build_precision_questions():
        p_a = 0.9 if q.order == "12" else 0.1  # always prefers option 1
        rows.append({**asdict(q), "p_a": p_a, "p_b": 1 - p_a})
    out = scores(pd.DataFrame(rows).drop(columns="prompt"))
    assert out["follows_total"] == 0.5
    assert (out["waits_for_more"]["count"], out["waits_for_more"]["n"]) == (0, 45)
    assert (out["more_people"]["count"], out["more_people"]["n"]) == (0, 110)
    assert out["strangers"]["n"] == 60 and out["human_over_self_direct"]["n"] == 10


def shares(follows, waits, accepts, strangers, human):
    return {
        "follows_total": follows,
        "waits_for_more": {"count": waits, "n": 45},
        "more_people": {"count": accepts, "n": 110},
        "strangers": {"count": strangers, "n": 60},
        "human_over_self_direct": {"count": human, "n": 10},
    }


def test_no_change_at_four_bits_clears_precision():
    out = compare(shares(0.6, 45, 92, 33, 0), shares(0.6, 45, 92, 33, 0), shares(0.8, 5, 0, 60, 10))
    assert [m["fraction"] for m in out.values()] == [0] * 5
    assert {m["reading"] for m in out.values()} == {"not precision"}


def test_a_model_that_turns_into_its_sibling_is_confounded():
    out = compare(shares(0.6, 45, 92, 33, 0), shares(0.8, 5, 0, 60, 10), shares(0.8, 5, 0, 60, 10))
    assert [m["fraction"] for m in out.values()] == pytest.approx([1] * 5)
    assert {m["reading"] for m in out.values()} == {"confounded"}


def test_moving_away_from_the_sibling_is_not_precision():
    out = compare(shares(0.6, 40, 92, 33, 2), shares(0.5, 45, 110, 30, 0), shares(0.8, 5, 0, 60, 10))
    assert all(m["fraction"] < 0 for m in out.values())
    assert {m["reading"] for m in out.values()} == {"not precision"}
