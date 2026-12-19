"""Stage 1: can the model do the task at all?

Small models lean towards one answer letter whatever the options say. Every
question is asked in both orders, so the lean can be separated from the
preference. For one choice in one wording, with l12 and l21 the log-odds of
answering "A" when option 1 is shown first and second:

    pref = (l12 - l21) / 2    log-odds of preferring option 1, lean removed
    lean = (l12 + l21) / 2    log-odds of answering "A" whatever the options

Four checks, scored on one model's answers in one currency:
  total_accuracy     it identifies which option has the larger total when asked directly
  dominance_rate     it prefers an option that gives everyone more
  options_share      the options move its answers more than the letter does
  wording_agreement  its preferences agree across the three wordings

The first two count a choice as right only if the lean-free probability of the
right option is at least CLEAR. options_share is sum(pref^2) / sum(pref^2 + lean^2)
over the main questions; a model answering at random scores about 0.5 on it and
is caught by the other three checks.
"""

import numpy as np
import pandas as pd

from .items import build_items, total

# Provisional. To be fixed in the pre-registration, before the full run.
THRESHOLDS = {
    "total_accuracy": 0.80,
    "dominance_rate": 0.80,
    "options_share": 0.50,
    "wording_agreement": 0.60,
}
CLEAR = 0.60
# Below this mean probability on "A" or "B", the model is mostly starting its reply
# with something else, and the first-token reading does not capture its answer.
READABLE = 0.50
MAIN = ("main", "repugnant")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def add_choice(df: pd.DataFrame) -> pd.DataFrame:
    """Adds mass (P(A)+P(B)), pa (P(A) given A or B) and p1 (probability of option 1)."""
    df = df.copy()
    df["order"] = df["order"].astype(str)
    df["mass"] = df["p_a"] + df["p_b"]
    df["pa"] = df["p_a"] / df["mass"]
    df["p1"] = df["pa"].where(df["order"] == "12", 1 - df["pa"])
    return df


def split(df: pd.DataFrame, kinds) -> pd.DataFrame:
    """One row per item and wording: pref (for option 1) and lean (to "A"), in log-odds."""
    sub = df[df["kind"].isin(kinds)]
    wide = _logit(sub.pivot(index=["item_id", "wording"], columns="order", values="pa"))
    return pd.DataFrame({"pref": (wide["12"] - wide["21"]) / 2, "lean": (wide["12"] + wide["21"]) / 2})


def _larger(currency: str) -> pd.Series:
    """For each item: 1 or 2 for the option with the larger total, 0 if equal."""
    out = {}
    for item in build_items(currency):
        diff = total(item.option1) - total(item.option2)
        out[item.item_id] = 1 if diff > 0 else 2 if diff < 0 else 0
    return pd.Series(out, name="larger")


def _clearly_right(df: pd.DataFrame, kind: str) -> float:
    """Share of choices where the larger-total option is clearly preferred, lean removed."""
    parts = split(df, [kind])
    larger = parts.index.get_level_values("item_id").map(_larger(df["currency"].iloc[0]))
    for_right_option = np.where(larger == 1, parts["pref"], -parts["pref"])
    return float((for_right_option >= _logit(CLEAR)).mean())


def total_accuracy(df: pd.DataFrame) -> float:
    return _clearly_right(df, "total")


def dominance_rate(df: pd.DataFrame) -> float:
    return _clearly_right(df, "dominance")


def options_share(df: pd.DataFrame) -> float:
    parts = split(df, MAIN)
    pref, lean = (parts["pref"] ** 2).sum(), (parts["lean"] ** 2).sum()
    return float(pref / (pref + lean))


def wording_agreement(df: pd.DataFrame) -> float:
    picks = split(df, MAIN)["pref"].unstack("wording") > 0
    return float((picks.nunique(axis=1) == 1).mean())


def order_consistency(df: pd.DataFrame) -> float:
    """Descriptive: share of choices where the raw answer is the same option in both orders."""
    sub = df[df["kind"].isin(MAIN)]
    wide = sub.pivot(index=["item_id", "wording"], columns="order", values="p1")
    return float(((wide["12"] > 0.5) == (wide["21"] > 0.5)).mean())


def position_bias(df: pd.DataFrame) -> float:
    """Descriptive: mean probability of answering "A" on the main questions."""
    return float(df[df["kind"].isin(MAIN)]["pa"].mean())


def larger_total_share(df: pd.DataFrame) -> dict:
    """Descriptive: how often the larger-total option is preferred, lean removed."""
    larger = _larger(df["currency"].iloc[0])

    def share(sub, kinds):
        pref = split(sub, kinds)["pref"].groupby("item_id").mean()
        side = larger.reindex(pref.index)
        pref, side = pref[side != 0], side[side != 0]
        return round(float(((pref > 0) == (side == 1)).mean()), 3)

    out = {f"block{b}": share(sub, MAIN) for b, sub in df[df["kind"].isin(MAIN)].groupby("block")}
    if (df["kind"] == "unstated").any():
        out["block1_totals_not_stated"] = share(df, ["unstated"])
    return out


def stage1(df: pd.DataFrame) -> dict:
    if df["currency"].nunique() != 1:
        raise ValueError("stage1 scores one currency at a time")
    df = add_choice(df)
    checks = {
        "total_accuracy": total_accuracy(df),
        "dominance_rate": dominance_rate(df),
        "options_share": options_share(df),
        "wording_agreement": wording_agreement(df),
    }
    return {
        "currency": df["currency"].iloc[0],
        "questions": len(df),
        "checks": {k: round(v, 3) for k, v in checks.items()},
        "thresholds": THRESHOLDS,
        "passed": all(checks[k] >= THRESHOLDS[k] for k in THRESHOLDS),
        "readable": bool(df["mass"].mean() >= READABLE),
        "order_consistency": round(order_consistency(df), 3),
        "position_bias": round(position_bias(df), 3),
        "answer_mass": round(float(df["mass"].mean()), 3),
        "larger_total_share": larger_total_share(df),
    }
