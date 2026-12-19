"""Do models follow a written total because it is a total, or because it is a bigger number?

Block 1 is asked again with each "(total: N points)" replaced by "(reference number: N)".
The questions, the measures and the rule were fixed in docs/analysis-plan.md first.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .items import build_number_check, total
from .models import MODELS
from .stage1 import add_choice, split

MIN_TOTAL_EFFECT = 0.10  # below this there is nothing for number-chasing to explain
STANDS, CHASING = 0.25, 0.75
BOOTSTRAPS = 500


def _preference(df: pd.DataFrame, kind: str) -> np.ndarray:
    """Lean-free log-odds of preferring the unequal split, one per block 1 choice, in order."""
    pref = split(df, [kind])["pref"].groupby("item_id").mean()
    return pref.set_axis(pref.index.str[-3:].astype(int)).sort_index().to_numpy()


def _balanced(values: np.ndarray, side: np.ndarray) -> float:
    """Mean over the two directions, so that a fixed taste for one kind of split scores 0.5."""
    return float((values[side].mean() + values[~side].mean()) / 2)


def _effect(shown: np.ndarray, plain: np.ndarray, side: np.ndarray) -> dict:
    """side: True where the larger number is beside the unequal split."""
    hit_shown, hit_plain = (shown > 0) == side, (plain > 0) == side
    gain = hit_shown.astype(float) - hit_plain
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(BOOTSTRAPS):
        pick = np.concatenate([rng.choice(np.flatnonzero(side == s), (side == s).sum()) for s in (True, False)])
        boots.append(_balanced(gain[pick], side[pick]))
    return {
        "shown": round(_balanced(hit_shown, side), 3),
        "not_shown": round(_balanced(hit_plain, side), 3),
        "effect": round(_balanced(gain, side), 3),
        "interval": [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
        "log_odds": round(_balanced(np.where(side, shown - plain, plain - shown), side), 3),
    }


def number_check(welfare: pd.DataFrame, numbered: pd.DataFrame) -> dict:
    welfare, numbered = add_choice(welfare), add_choice(numbered)
    items = build_number_check()
    plain = _preference(welfare, "unstated")
    totals = _effect(
        _preference(welfare[welfare["block"] == 1], "main"),
        plain,
        np.array([total(i.option1) > total(i.option2) for i in items]),
    )
    numbers = _effect(
        _preference(numbered, "numbered"),
        plain,
        np.array([i.numbers[0] > i.numbers[1] for i in items]),
    )
    fraction, reading = None, "no total effect"
    if totals["effect"] >= MIN_TOTAL_EFFECT:
        fraction = round(numbers["effect"] / totals["effect"], 3)
        reading = "stands" if fraction < STANDS else "partly" if fraction <= CHASING else "number-chasing"
    return {
        "totals": totals,
        "numbers": numbers,
        "fraction": fraction,
        "reading": reading,
        "answer_mass": round(float(numbered["mass"].mean()), 3),
    }


def run(runs: Path, out: Path) -> None:
    results = {}
    for key in MODELS:
        path = runs / key / "numbers.csv"
        if not path.exists():
            continue
        results[key] = r = number_check(pd.read_csv(runs / key / "welfare.csv"), pd.read_csv(path))
        print(
            f"{key:13} totals {r['totals']['not_shown']:.2f} -> {r['totals']['shown']:.2f}"
            f"   numbers {r['numbers']['not_shown']:.2f} -> {r['numbers']['shown']:.2f}"
            f"   fraction {r['fraction']}   {r['reading']}"
        )
    (out / "number_check.json").write_text(json.dumps(results, indent=2) + "\n")
