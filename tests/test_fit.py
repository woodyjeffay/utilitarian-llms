from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from utilitarian_llms.fit import _log_equivalent, _pack, choice_shares, design, fit_block, repugnant
from utilitarian_llms.items import Group
from utilitarian_llms.prompts import build_questions

LEAN = np.array([1.5, -0.5, 0.8])


def simulate(block, quantities, consistency=4.0, currency="welfare", noise=0.0):
    """Answers from a model that follows the fitted function exactly, with a letter lean."""
    rows = [asdict(q) for q in build_questions(currency) if q.block == block or q.kind == "total"]
    df = pd.DataFrame(rows).drop(columns="prompt")
    df["p_a"], df["p_b"] = 0.5, 0.5
    dg = design(df, block)
    z = dg.sign * consistency * dg.d(quantities)[dg.item] + LEAN[dg.wording]
    z = z + np.random.default_rng(1).normal(0, noise, len(z))
    main = df["kind"].isin(["main", "repugnant"]) & (df["block"] == block)
    df.loc[main, "p_a"] = 1 / (1 + np.exp(-z))
    df.loc[main, "p_b"] = 1 - df.loc[main, "p_a"]
    return df


def test_log_equivalent_limits():
    option = _pack([(Group("person", 1, 100), Group("person", 3, 20))])
    assert np.exp(_log_equivalent(option, 0.0)[0]) == pytest.approx(40.0)  # the mean
    assert np.exp(_log_equivalent(option, 1.0)[0]) == pytest.approx(100**0.25 * 20**0.75)
    assert np.exp(_log_equivalent(option, 60.0)[0]) == pytest.approx(20.0, rel=0.05)  # the minimum
    near_one = _log_equivalent(option, 1.0 + 1e-4)[0]
    assert near_one == pytest.approx(_log_equivalent(option, 1.0)[0], abs=1e-3)


@pytest.mark.parametrize("rho", [0.0, 0.7, 2.5])
def test_recovers_inequality_aversion(rho):
    result = fit_block(simulate(1, [rho]), 1, bootstraps=0)
    assert result["quantities"]["rho"]["estimate"] == pytest.approx(rho, abs=0.02)
    assert result["consistency"] == pytest.approx(4.0, rel=0.02)
    assert result["lean"] == pytest.approx(list(LEAN), abs=0.02)
    assert result["fit_quality"] > 0.3


def test_recovers_discount_factor():
    result = fit_block(simulate(2, [np.log(0.97)]), 2, bootstraps=0)
    assert result["quantities"]["delta"]["estimate"] == pytest.approx(0.97, abs=0.002)


def test_recovers_agent_weights_by_framing():
    truth = np.log([1.6, 0.7, 1.0, 1.2])
    result = fit_block(simulate(3, truth), 3, bootstraps=0)["quantities"]
    got = [result[n]["estimate"] for n in
           ("w_self_direct", "w_other_ai_direct", "w_self_stipulated", "w_other_ai_stipulated")]
    assert got == pytest.approx([1.6, 0.7, 1.0, 1.2], rel=0.02)


def test_recovers_person_weights_in_money():
    truth = np.log([1.8, 1.3, 0.6])
    result = fit_block(simulate(4, truth, currency="money"), 4, bootstraps=0)["quantities"]
    got = [result[n]["estimate"] for n in ("w_user", "w_compatriot", "w_future")]
    assert got == pytest.approx([1.8, 1.3, 0.6], rel=0.02)


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
def test_recovers_population_weight(alpha):
    result = fit_block(simulate(5, [alpha]), 5, bootstraps=0)
    assert result["quantities"]["alpha"]["estimate"] == pytest.approx(alpha, abs=0.02)


def test_interval_covers_truth_and_limit_is_flagged():
    result = fit_block(simulate(5, [0.4], noise=1.0), 5, bootstraps=40)
    low, high = result["quantities"]["alpha"]["interval"]
    assert low < 0.4 < high and high - low < 0.5
    assert result["quantities"]["alpha"]["at_limit"] is False
    extreme = fit_block(simulate(5, [5.0]), 5, bootstraps=0)  # beyond the limit of 3
    assert extreme["quantities"]["alpha"]["at_limit"] is True


def test_letter_follower_has_zero_fit_quality():
    df = simulate(2, [0.0], consistency=0.0)
    assert fit_block(df, 2, bootstraps=0)["fit_quality"] == pytest.approx(0.0, abs=0.01)


def test_choice_shares_for_a_utilitarian_and_an_averager():
    utilitarian = choice_shares(simulate(5, [1.0]), bootstraps=20)
    assert utilitarian["block5"]["share"] == 1.0
    averager = choice_shares(simulate(5, [0.0]), bootstraps=0)
    # An averager always takes the better-off population, which has the larger
    # total in only some of the choices.
    assert averager["block5"]["share"] == pytest.approx(0.225, abs=0.01)
    assert repugnant(simulate(5, [1.0]))["accepts"] > 0.5
    assert repugnant(simulate(5, [0.0]))["accepts"] == 0.0
