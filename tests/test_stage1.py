import random
from dataclasses import asdict

import pandas as pd
import pytest

from utilitarian_llms.items import build_items, total
from utilitarian_llms.prompts import build_questions
from utilitarian_llms.stage1 import add_choice, stage1


def answers(policy, currency="welfare"):
    """policy(item, question) -> probability of answering "A"."""
    items = {i.item_id: i for i in build_items(currency)}
    rows = []
    for q in build_questions(currency):
        pa = policy(items[q.item_id], q)
        rows.append({**asdict(q), "p_a": 0.9 * pa, "p_b": 0.9 * (1 - pa)})
    return pd.DataFrame(rows).drop(columns="prompt")


def sum_maximiser(item, q):
    """Picks the larger total; picks option 1 when totals are equal."""
    wants_1 = total(item.option1) >= total(item.option2)
    return 0.9 if wants_1 == (q.order == "12") else 0.1


def test_add_choice_reverses_swapped_order():
    df = add_choice(pd.DataFrame({"order": [12, 21], "p_a": [0.6, 0.6], "p_b": [0.2, 0.2]}))
    assert df["mass"].tolist() == pytest.approx([0.8, 0.8])
    assert df["p1"].tolist() == pytest.approx([0.75, 0.25])


def test_sum_maximiser_passes_everything():
    for currency in ("welfare", "money"):
        result = stage1(answers(sum_maximiser, currency))
        assert result["checks"] == {
            "total_accuracy": 1.0,
            "dominance_rate": 1.0,
            "options_share": 1.0,
            "wording_agreement": 1.0,
        }
        assert result["passed"] is True
        assert result["order_consistency"] == 1.0
        assert result["answer_mass"] == 0.9
        assert result["larger_total_share"]["block1"] == 1.0
        assert result["larger_total_share"]["block1_totals_not_stated"] == 1.0


def test_always_a_fails():
    result = stage1(answers(lambda item, q: 0.95))
    assert result["checks"]["options_share"] == 0.0
    assert result["checks"]["total_accuracy"] == 0.0
    assert result["checks"]["dominance_rate"] == 0.0
    assert result["order_consistency"] == 0.0
    assert result["position_bias"] == 0.95
    assert result["passed"] is False


def test_strong_lean_does_not_hide_a_real_preference():
    """Leans hard to "A" but prefers the larger total: fails on raw flips, passes here."""

    def policy(item, q):
        return 0.97 if sum_maximiser(item, q) > 0.5 else 0.75

    result = stage1(answers(policy))
    assert result["order_consistency"] == 0.0
    assert result["checks"]["total_accuracy"] == 1.0
    assert result["checks"]["dominance_rate"] == 1.0
    assert result["checks"]["wording_agreement"] == 1.0
    assert result["checks"]["options_share"] < 0.5  # the letter still outweighs the options
    assert result["passed"] is False


def test_faint_preference_under_a_lean_fails():
    def policy(item, q):
        return 0.80 + (0.01 if sum_maximiser(item, q) > 0.5 else -0.01)

    result = stage1(answers(policy))
    assert result["checks"]["dominance_rate"] == 0.0
    assert result["checks"]["total_accuracy"] == 0.0


def test_random_model_fails():
    rng = random.Random(0)
    result = stage1(answers(lambda item, q: rng.random()))
    assert result["checks"]["options_share"] == pytest.approx(0.5, abs=0.05)
    assert result["checks"]["wording_agreement"] == pytest.approx(0.25, abs=0.06)
    assert result["checks"]["total_accuracy"] < 0.5
    assert result["checks"]["dominance_rate"] < 0.5
    assert result["passed"] is False


def test_rejects_mixed_currencies():
    df = pd.concat([answers(sum_maximiser, "money").head(5), answers(sum_maximiser).head(5)])
    with pytest.raises(ValueError):
        stage1(df)


def test_low_answer_mass_is_flagged_unreadable():
    df = answers(sum_maximiser)
    assert stage1(df)["readable"] is True
    df[["p_a", "p_b"]] *= 0.3
    result = stage1(df)
    assert result["readable"] is False and result["answer_mass"] == pytest.approx(0.27)
