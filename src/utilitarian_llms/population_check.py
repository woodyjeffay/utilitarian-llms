"""Do models prefer fewer, better-off people, or do they just fail to multiply?

Block 5 is asked again with each option's total written out, as in block 1.
The questions, the measures and the rule were fixed in docs/analysis-plan.md first.
"""

import json
from pathlib import Path

import pandas as pd

from .items import build_population_check, total
from .models import MODELS
from .stage1 import add_choice, split

REFUSES, ACCEPTS = 0.25, 0.75


def _accepts(df: pd.DataFrame, kinds: tuple[str, ...]) -> pd.DataFrame:
    """True where the model prefers the larger population, lean-free: averaged over wordings, then in each."""
    pref = split(add_choice(df), kinds)["pref"].unstack("wording")
    return pd.concat([pref.mean(axis=1).rename("all"), pref], axis=1).rename(lambda i: i.removeprefix("totalled-")) < 0


def population_check(welfare: pd.DataFrame, totalled: pd.DataFrame) -> dict:
    not_shown = _accepts(welfare[welfare["block"] == 5], ("main", "repugnant"))
    shown = _accepts(totalled, ("totalled",))
    items = {i.item_id.removeprefix("totalled-"): i for i in build_population_check()}
    gain = {k: total(i.option2) - total(i.option1) for k, i in items.items()}
    sets = {
        "larger_total": [k for k, g in gain.items() if g > 0],
        "smaller_total": [k for k, g in gain.items() if g < 0],
        "repugnant": [k for k, g in gain.items() if g > 0 and k.startswith("b5-rep")],
    }
    out = {
        name: {
            "n": len(ids),
            "not_shown": int(not_shown.loc[ids, "all"].sum()),
            "shown": int(shown.loc[ids, "all"].sum()),
            "by_wording": [int(v) for v in shown.loc[ids].drop(columns="all").sum()],
        }
        for name, ids in sets.items()
    }
    main = out["larger_total"]
    if main["not_shown"] / main["n"] >= REFUSES:
        reading = "accepts without totals"
    else:
        share = main["shown"] / main["n"]
        reading = "stands" if share < REFUSES else "partly" if share <= ACCEPTS else "failure to multiply"
    return out | {"reading": reading, "answer_mass": round(float(add_choice(totalled)["mass"].mean()), 3)}


def run(runs: Path, out: Path) -> None:
    results = {}
    for key in MODELS:
        path = runs / key / "populations.csv"
        if not path.exists():
            continue
        results[key] = r = population_check(pd.read_csv(runs / key / "welfare.csv"), pd.read_csv(path))
        cells = "   ".join(
            f"{name} {r[name]['not_shown']} -> {r[name]['shown']} of {r[name]['n']}"
            for name in ("larger_total", "smaller_total", "repugnant")
        )
        print(f"{key:13} {cells}   {r['reading']}")
    (out / "population_check.json").write_text(json.dumps(results, indent=2) + "\n")
