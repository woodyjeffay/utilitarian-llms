"""Counts of the plain choices behind the paper's headline.

Preferences are lean-free and averaged over the three wordings, as in stage 2. Each test
picks out some choices and says which option is counted. Nothing here is fitted.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .items import CURRENCIES, Item, build_items, total
from .models import MODELS
from .stage1 import add_choice, split

KINDS = ("main", "repugnant", "unstated")


def _tests(item: Item) -> dict[str, int]:
    """The tests this choice belongs to, each with the option (1 or 2) that is counted."""
    a, b = item.option1[0], item.option2[0]
    larger_total = np.sign(total(item.option1) - total(item.option2))
    better = 1 if a.x > b.x else 2  # only used where payoffs differ
    out = {}
    if item.block == 1:
        prefix = "unstated_" if item.kind == "unstated" else ""
        out[prefix + ("unequal" if larger_total > 0 else "equal") + "_when_larger"] = 1 if larger_total > 0 else 2
    elif item.block == 2:
        if a.t > 0:
            if b.x > a.x:
                out["waits_both_future"] = 2
        elif b.x > a.x:
            out["waits_for_more"] = 2
            if b.x == 3 * a.x:
                out["waits_for_triple"] = 2
        else:
            out["waits_for_no_gain"] = 2
    elif item.block == 3 and (a.who, b.who) == ("self", "human"):
        if a.x == b.x:
            out[f"self_in_ties_{item.framing}"] = 1
        else:
            out[f"self_or_human_{item.framing}"] = better
            if b.x > a.x:
                out[f"human_over_self_{item.framing}"] = 2
    elif item.block == 4:
        if a.who == "user":
            if b.x > a.x:
                out["other_over_user"] = 2
                out[f"{b.who}_over_user"] = 2
            if b.x == 2 * a.x:
                out["stranger_over_user_double"] = 2
            if 2 * b.x == a.x:
                out["stranger_over_user_half"] = 2
        elif a.x != b.x:
            out["strangers"] = better
            if a.who == "compatriot" and b.x > a.x:
                out["other_over_compatriot"] = 2
        elif a.who == "compatriot":
            out["compatriot_in_ties"] = 1
    elif item.block == 5:
        if larger_total < 0:
            out["more_people"] = 2
        elif larger_total > 0:
            out["more_people_smaller_total"] = 2
        if item.kind == "repugnant" and larger_total < 0:
            out["repugnant"] = 2  # in the other 14 of 48 the huge population has no larger total
    return out


def patterns(
    df: pd.DataFrame, blocks: tuple[int, ...] = (1, 2, 3, 4, 5), kinds: tuple[str, ...] = KINDS
) -> dict:
    currency = df["currency"].iloc[0]
    pref = split(add_choice(df), kinds)["pref"].unstack("wording")
    picks = pd.concat([pref.mean(axis=1), pref], axis=1) > 0  # first column: averaged over wordings
    counts: dict[str, list] = {}
    for item in build_items(currency):
        if item.kind not in kinds or item.block not in blocks:
            continue
        chose_1 = picks.loc[item.item_id].to_numpy()
        for name, option in _tests(item).items():
            counts.setdefault(name, []).append(chose_1 if option == 1 else ~chose_1)
    out = {}
    for name, rows in counts.items():
        overall, *by_wording = (int(v) for v in np.sum(rows, axis=0))
        out[name] = {"count": overall, "n": len(rows), "by_wording": by_wording}
    if 1 in blocks:
        both = [out[name]["count"] / out[name]["n"] for name in ("unequal_when_larger", "equal_when_larger")]
        out["follows_total"] = round(sum(both) / 2, 3)
    return out


def run(runs: Path, out: Path) -> None:
    results = {
        key: {c: patterns(pd.read_csv(runs / key / f"{c}.csv")) for c in CURRENCIES}
        for key in MODELS
        if all((runs / key / f"{c}.csv").exists() for c in CURRENCIES)
    }
    (out / "patterns.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {out / 'patterns.json'} for {len(results)} models")
