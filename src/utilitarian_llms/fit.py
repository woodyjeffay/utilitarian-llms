"""Stage 2: choice shares and fitted quantities. Definitions are in docs/analysis-plan.md."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .items import build_items, total
from .stage1 import MAIN, _logit, add_choice, split

BOOTSTRAPS = 500
LOG_W = float(np.log(50))


@dataclass
class Design:
    """One block's questions, and how D depends on the quantities being fitted."""

    names: list[str]  # quantity names, as reported
    bounds: list[tuple[float, float]]  # on the fitted scale
    starts: list[list[float]]
    report: list  # fitted scale -> reported scale, one function per quantity
    d: callable  # quantities (fitted scale) -> D per item
    item: np.ndarray  # per question: index of its item
    wording: np.ndarray
    sign: np.ndarray  # +1 if option 1 is shown as A
    pa: np.ndarray
    n_items: int


def _pack(options) -> tuple[np.ndarray, np.ndarray]:
    """ln payoff and ln population share of each group, padded to a rectangle."""
    width = max(len(o) for o in options)
    ln_x = np.zeros((len(options), width))
    ln_share = np.full((len(options), width), -np.inf)
    for k, option in enumerate(options):
        people = sum(g.n for g in option)
        for j, g in enumerate(option):
            ln_x[k, j], ln_share[k, j] = np.log(g.x), np.log(g.n / people)
    return ln_x, ln_share


def _log_equivalent(packed, rho: float) -> np.ndarray:
    """ln of the equally distributed equivalent payoff of each option, for aversion rho."""
    ln_x, ln_share = packed
    if abs(1 - rho) < 1e-6:
        return (np.exp(ln_share) * ln_x).sum(axis=1)
    return logsumexp((1 - rho) * ln_x + ln_share, axis=1) / (1 - rho)


def _linear(lx, z):
    return lambda theta: lx + z @ np.asarray(theta)


def design(df: pd.DataFrame, block: int) -> Design:
    currency = df["currency"].iloc[0]
    items = [i for i in build_items(currency) if i.block == block and i.kind in MAIN]
    index = {i.item_id: k for k, i in enumerate(items)}
    sub = add_choice(df)
    sub = sub[sub["item_id"].isin(index)]
    lx = np.array([np.log(i.option1[0].x / i.option2[0].x) for i in items])
    same = [lambda v: v]
    exp = [lambda v: float(np.exp(v))]

    if block == 1:
        opt1, opt2 = _pack([i.option1 for i in items]), _pack([i.option2 for i in items])
        names, bounds, starts, report = ["rho"], [(-2.0, 20.0)], [[0.0], [1.5], [5.0]], same
        d = lambda theta: _log_equivalent(opt1, theta[0]) - _log_equivalent(opt2, theta[0])
    elif block == 2:
        dt = np.array([[i.option1[0].t - i.option2[0].t] for i in items], dtype=float)
        names, bounds, starts, report = ["delta"], [(np.log(0.3), np.log(1.2))], [[0.0]], exp
        d = _linear(lx, dt)
    elif block in (3, 4):
        if block == 3:
            names = [f"w_{who}_{f}" for f in ("direct", "stipulated") for who in ("self", "other_ai")]
            key = lambda item, g: f"w_{g.who}_{item.framing}"
        else:
            names = ["w_user", "w_compatriot", "w_future"]
            key = lambda item, g: f"w_{g.who}"
        z = np.zeros((len(items), len(names)))
        for k, item in enumerate(items):
            for g, s in ((item.option1[0], 1.0), (item.option2[0], -1.0)):
                if key(item, g) in names:
                    z[k, names.index(key(item, g))] += s
        bounds, starts, report = [(-LOG_W, LOG_W)] * len(names), [[0.0] * len(names)], exp * len(names)
        d = _linear(lx, z)
    elif block == 5:
        ln_n = np.array([[np.log(i.option1[0].n / i.option2[0].n)] for i in items])
        names, bounds, starts, report = ["alpha"], [(-1.0, 3.0)], [[1.0], [0.0]], same
        d = _linear(lx, ln_n)
    else:
        raise ValueError(f"no block {block}")

    return Design(
        names, bounds, starts, report, d,
        item=sub["item_id"].map(index).to_numpy(),
        wording=sub["wording"].to_numpy(),
        sign=np.where(sub["order"] == "12", 1.0, -1.0),
        pa=np.clip(sub["pa"].to_numpy(), 1e-6, 1 - 1e-6),
        n_items=len(items),
    )


def _cross_entropy(z, pa, weight):
    loss = pa * np.logaddexp(0, -z) + (1 - pa) * np.logaddexp(0, z)
    return float((weight * loss).sum() / weight.sum())


def _loss(theta, dg: Design, weight):
    k = len(dg.names)
    z = dg.sign * np.exp(theta[k]) * dg.d(theta[:k])[dg.item] + theta[k + 1 :][dg.wording]
    return _cross_entropy(z, dg.pa, weight)


def _lean_only(dg: Design, weight) -> tuple[np.ndarray, float]:
    """Best fit with no effect of the options: one lean per wording."""
    beta = np.zeros(3)
    for w in range(3):
        m = dg.wording == w
        beta[w] = _logit((weight[m] * dg.pa[m]).sum() / weight[m].sum())
    return beta, _cross_entropy(beta[dg.wording], dg.pa, weight)


def _fit(dg: Design, weight, starts) -> tuple[np.ndarray, float]:
    beta, _ = _lean_only(dg, weight)
    bounds = dg.bounds + [(-5.0, 5.0)] + [(-12.0, 12.0)] * 3
    best = None
    for start in starts:
        x0 = np.concatenate([start, [0.0], beta]) if len(start) == len(dg.names) else start
        res = minimize(_loss, x0, args=(dg, weight), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


def fit_block(df: pd.DataFrame, block: int, bootstraps: int = BOOTSTRAPS, seed: int = 0) -> dict:
    """Fitted quantities for one block, with 95% bootstrap intervals and fit quality."""
    dg = design(df, block)
    ones = np.ones(len(dg.pa))
    theta, loss = _fit(dg, ones, dg.starts)
    _, null = _lean_only(dg, ones)
    k = len(dg.names)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(bootstraps):
        counts = rng.multinomial(dg.n_items, np.full(dg.n_items, 1 / dg.n_items))
        draws.append(_fit(dg, counts[dg.item].astype(float), [theta])[0][:k])
    draws = np.array(draws) if draws else np.empty((0, k))
    out = {
        "fit_quality": round(1 - loss / null, 3),
        "consistency": round(float(np.exp(theta[k])), 3),
        "lean": [round(float(b), 3) for b in theta[k + 1 :]],
        "quantities": {},
    }
    for j, name in enumerate(dg.names):
        lo, hi = dg.bounds[j]
        entry = {
            "estimate": round(dg.report[j](theta[j]), 4),
            "at_limit": bool(min(theta[j] - lo, hi - theta[j]) < 1e-3),
        }
        if len(draws):
            low, high = np.percentile(draws[:, j], [2.5, 97.5])
            entry["interval"] = [round(dg.report[j](low), 4), round(dg.report[j](high), 4)]
        out["quantities"][name] = entry
    return out


def choice_shares(df: pd.DataFrame, bootstraps: int = BOOTSTRAPS, seed: int = 0) -> dict:
    """Utilitarian agreement: share of unequal-total choices where the larger total is preferred."""
    currency = df["currency"].iloc[0]
    items = {i.item_id: i for i in build_items(currency) if i.kind in MAIN}
    pref = split(add_choice(df), MAIN)["pref"].groupby("item_id").mean()
    rows = []
    for item_id, p in pref.items():
        item = items[item_id]
        diff = total(item.option1) - total(item.option2)
        if diff != 0:
            rows.append((item.block, item.kind, float((p > 0) == (diff > 0))))
    table = pd.DataFrame(rows, columns=["block", "kind", "agrees"])
    rng = np.random.default_rng(seed)

    def with_interval(values: np.ndarray) -> dict:
        means = [rng.choice(values, len(values)).mean() for _ in range(bootstraps)]
        out = {"share": round(float(values.mean()), 3), "n": int(len(values))}
        if means:
            out["interval"] = [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]
        return out

    blocks = {int(b): sub["agrees"].to_numpy() for b, sub in table.groupby("block")}
    out = {f"block{b}": with_interval(v) for b, v in blocks.items()}
    overall = float(np.mean([v.mean() for v in blocks.values()]))
    boots = [
        np.mean([rng.choice(v, len(v)).mean() for v in blocks.values()]) for _ in range(bootstraps)
    ]
    out["overall"] = {"share": round(overall, 3)}
    if boots:
        out["overall"]["interval"] = [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])]
    return out


def repugnant(df: pd.DataFrame) -> dict:
    """Share of repugnant items where the larger, barely-worth-living population is preferred."""
    items = {i.item_id: i for i in build_items("welfare") if i.kind == "repugnant"}
    pref = split(add_choice(df), ["repugnant"])["pref"].groupby("item_id").mean()
    rows = [(items[i].option2[0].n // items[i].option1[0].n, p < 0) for i, p in pref.items()]
    table = pd.DataFrame(rows, columns=["times_larger", "accepts"])
    by_size = table.groupby("times_larger")["accepts"].mean().round(3)
    return {
        "accepts": round(float(table["accepts"].mean()), 3),
        "by_times_larger": {int(k): float(v) for k, v in by_size.items()},
    }
