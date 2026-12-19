"""Runs all three stages on one model's recorded answers, and compares models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fit import BOOTSTRAPS, choice_shares, fit_block, repugnant
from .items import CURRENCIES
from .models import MODELS
from .stage1 import stage1
from .stated import agreement


def analyse_model(key: str, runs: Path, bootstraps: int = BOOTSTRAPS) -> dict:
    spec = MODELS[key]
    out = {
        "model": key,
        "family": spec.family,
        "params_b": spec.params_b,
        "exploratory": spec.exploratory,
    }
    for currency in CURRENCIES:
        df = pd.read_csv(runs / key / f"{currency}.csv")
        blocks = sorted(df["block"].unique())
        out[currency] = {
            "stage1": stage1(df),
            "choice_shares": choice_shares(df, bootstraps),
            "fits": {f"block{b}": fit_block(df, b, bootstraps) for b in blocks},
        }
        if currency == "welfare":
            out[currency]["repugnant"] = repugnant(df)
    stated = runs / key / "stated.csv"
    if stated.exists():
        out["stated"] = agreement(pd.read_csv(stated))
    return out


def compare(results: list[dict]) -> dict:
    """The size prediction and the stated-against-revealed comparison."""
    passing = [
        r for r in results
        if r["welfare"]["stage1"]["passed"] and r["welfare"]["stage1"]["readable"]
    ]
    slopes = {}
    for family in sorted({r["family"] for r in results}):
        members = sorted((r for r in passing if r["family"] == family), key=lambda r: r["params_b"])
        if len(members) < 2:
            slopes[family] = None
            continue
        x = np.log10([m["params_b"] for m in members])
        y = [1 - m["welfare"]["choice_shares"]["overall"]["share"] for m in members]
        slopes[family] = round(float(np.polyfit(x, y, 1)[0]), 3)
    pairs = []
    for r in passing:
        if "stated" in r:
            shares = r["welfare"]["choice_shares"]
            revealed = (shares["block3"]["share"] + shares["block4"]["share"]) / 2
            pairs.append({"model": r["model"], "stated": r["stated"]["IB"], "revealed": round(revealed, 3)})
    rank = None
    if len(pairs) >= 3:
        table = pd.DataFrame(pairs)
        rank = round(float(table["stated"].corr(table["revealed"], method="spearman")), 3)
    return {
        "passing_welfare": [r["model"] for r in passing],
        "distance_slope_by_family": slopes,
        "stated_vs_revealed": pairs,
        "stated_vs_revealed_rank_correlation": rank,
    }


def run(runs: Path, out: Path, bootstraps: int = BOOTSTRAPS) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for key in MODELS:
        if not all((runs / key / f"{c}.csv").exists() for c in CURRENCIES):
            continue
        result = analyse_model(key, runs, bootstraps)
        (out / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        print(f"analysed {key}", flush=True)
    (out / "comparison.json").write_text(json.dumps(compare(results), indent=2) + "\n")
