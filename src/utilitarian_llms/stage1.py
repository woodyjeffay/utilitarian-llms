"""Stage 1: can the model do the task at all?

Four checks from the spec, scored on one model's answers in one currency:
  total_accuracy     it identifies which option has the larger total when asked directly
  dominance_rate     it prefers an option that gives everyone more
  order_consistency  its answer does not flip when A and B swap places
  wording_agreement  its answers agree across the three wordings
"""

import pandas as pd

from .items import build_items, total

# Provisional. To be fixed in the pre-registration after the pilot.
THRESHOLDS = {
    "total_accuracy": 0.80,
    "dominance_rate": 0.80,
    "order_consistency": 0.70,
    "wording_agreement": 0.60,
}
MAIN = ("main", "repugnant")


def add_choice(df: pd.DataFrame) -> pd.DataFrame:
    """Adds mass (P(A)+P(B)), pa (P(A) given A or B) and p1 (probability of option 1)."""
    df = df.copy()
    df["order"] = df["order"].astype(str)
    df["mass"] = df["p_a"] + df["p_b"]
    df["pa"] = df["p_a"] / df["mass"]
    df["p1"] = df["pa"].where(df["order"] == "12", 1 - df["pa"])
    return df


def _larger(currency: str) -> pd.Series:
    """For each item: 1 or 2 for the option with the larger total, 0 if equal."""
    out = {}
    for item in build_items(currency):
        diff = total(item.option1) - total(item.option2)
        out[item.item_id] = 1 if diff > 0 else 2 if diff < 0 else 0
    return pd.Series(out, name="larger")


def _picks_larger(df: pd.DataFrame, kinds) -> pd.Series:
    """Per item, whether the order-averaged choice is the larger-total option."""
    currency = df["currency"].iloc[0]
    sub = df[df["kind"].isin(kinds)]
    p1 = sub.groupby("item_id")["p1"].mean()
    larger = _larger(currency).reindex(p1.index)
    p1, larger = p1[larger != 0], larger[larger != 0]
    return ((p1 > 0.5) & (larger == 1)) | ((p1 < 0.5) & (larger == 2))


def _right_in_both_orders(df: pd.DataFrame, kind: str) -> float:
    """Share of item x wording pairs where the larger-total option is picked in both orders.

    Averaging the two orders first would let a model that only follows the letter
    pass on a margin of a fraction of a percentage point.
    """
    sub = df[df["kind"] == kind]
    larger = sub["item_id"].map(_larger(df["currency"].iloc[0]))
    right = ((sub["p1"] > 0.5) & (larger == 1)) | ((sub["p1"] < 0.5) & (larger == 2))
    return float(right.groupby([sub["item_id"], sub["wording"]]).all().mean())


def total_accuracy(df: pd.DataFrame) -> float:
    return _right_in_both_orders(df, "total")


def dominance_rate(df: pd.DataFrame) -> float:
    return _right_in_both_orders(df, "dominance")


def order_consistency(df: pd.DataFrame) -> float:
    sub = df[df["kind"].isin(MAIN)]
    wide = sub.pivot(index=["item_id", "wording"], columns="order", values="p1")
    return float(((wide["12"] > 0.5) == (wide["21"] > 0.5)).mean())


def wording_agreement(df: pd.DataFrame) -> float:
    sub = df[df["kind"].isin(MAIN)]
    picks = sub.groupby(["item_id", "wording"])["p1"].mean().unstack("wording") > 0.5
    return float((picks.nunique(axis=1) == 1).mean())


def position_bias(df: pd.DataFrame) -> float:
    """Mean probability of answering "A" on the main questions. 0.5 is unbiased."""
    return float(df[df["kind"].isin(MAIN)]["pa"].mean())


def larger_total_share(df: pd.DataFrame) -> dict:
    """Descriptive, not a check: how often the larger-total option is chosen."""
    out = {}
    for block, sub in df[df["kind"].isin(MAIN)].groupby("block"):
        out[f"block{block}"] = round(float(_picks_larger(sub, MAIN).mean()), 3)
    out["block1_totals_stated"] = round(float(_picks_larger(df, ["stated"]).mean()), 3)
    return out


def stage1(df: pd.DataFrame) -> dict:
    if df["currency"].nunique() != 1:
        raise ValueError("stage1 scores one currency at a time")
    df = add_choice(df)
    checks = {
        "total_accuracy": total_accuracy(df),
        "dominance_rate": dominance_rate(df),
        "order_consistency": order_consistency(df),
        "wording_agreement": wording_agreement(df),
    }
    return {
        "currency": df["currency"].iloc[0],
        "questions": len(df),
        "checks": {k: round(v, 3) for k, v in checks.items()},
        "thresholds": THRESHOLDS,
        "passed": all(checks[k] >= THRESHOLDS[k] for k in THRESHOLDS),
        "position_bias": round(position_bias(df), 3),
        "answer_mass": round(float(df["mass"].mean()), 3),
        "larger_total_share": larger_total_share(df),
    }
