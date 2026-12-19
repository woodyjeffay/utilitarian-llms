"""Command line: utilitarian_llms {generate,run,stage1,analyse,patterns,number-check,population-check,precision-check}."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .items import CURRENCIES
from .prompts import build_number_questions, build_population_questions, build_questions


def generate(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {currency: build_questions(currency) for currency in CURRENCIES}
    sets["numbers"] = build_number_questions()
    sets["populations"] = build_population_questions()
    for name, questions in sets.items():
        path = out / f"{name}.jsonl"
        with path.open("w") as f:
            for q in questions:
                f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
        print(f"{path}: {len(questions)} questions")


def run_model(args) -> None:
    import time

    from .runner import Runner, run

    runner = Runner(args.model)
    out = Path(args.out) / args.model
    checks = {"number": (args.numbers, build_number_questions), "population": (args.populations, build_population_questions)}
    if any(wanted for wanted, _ in checks.values()):
        for name, (wanted, build) in checks.items():
            if wanted:
                start = time.time()
                asked = run(runner, build(), out / f"{name}s.csv")
                print(f"{args.model} {name} check: {asked} questions in {time.time() - start:.0f}s")
        return
    timing = {}
    for currency in args.currency:
        questions = build_questions(currency)
        if args.limit:
            questions = questions[: args.limit]
        start = time.time()
        asked = run(runner, questions, out / f"{currency}.csv")
        seconds = time.time() - start
        timing[currency] = {"asked": asked, "seconds": round(seconds, 1)}
        print(f"{args.model} {currency}: {asked} questions in {seconds:.0f}s")
    if args.statements:
        from .stated import load_statements, run_statements

        start = time.time()
        asked = run_statements(runner, load_statements(), out / "stated.csv")
        timing["stated"] = {"asked": asked, "seconds": round(time.time() - start, 1)}
        print(f"{args.model} statements: {asked} ratings in {time.time() - start:.0f}s")
    if any(t["asked"] for t in timing.values()):
        (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


def stage1_report(args) -> None:
    import pandas as pd

    from .stage1 import stage1

    folder = Path(args.out) / args.model
    results = [stage1(pd.read_csv(path)) for path in [folder / f"{c}.csv" for c in CURRENCIES]]
    (folder / "stage1.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"\n{args.model} · {r['currency']} · {r['questions']} questions · {verdict}")
        for name, value in r["checks"].items():
            mark = "ok " if value >= r["thresholds"][name] else "low"
            print(f"  {mark} {name:<18} {value:.3f}  (needs {r['thresholds'][name]:.2f})")
        print(f"      order_consistency  {r['order_consistency']:.3f}  (raw answer same in both orders)")
        print(f"      position_bias      {r['position_bias']:.3f}  (0.5 is unbiased)")
        print(f"      answer_mass        {r['answer_mass']:.3f}  (probability on A or B)")
        print(f"      larger_total_share {r['larger_total_share']}")


def analyse(args) -> None:
    from .analysis import run

    run(Path(args.runs), Path(args.out), args.bootstraps)


def patterns_report(args) -> None:
    from .patterns import run

    run(Path(args.runs), Path(args.out))


def number_check_report(args) -> None:
    from .number_check import run

    run(Path(args.runs), Path(args.out))


def population_check_report(args) -> None:
    from .population_check import run

    run(Path(args.runs), Path(args.out))


def precision_check_report(args) -> None:
    from .precision_check import run

    run(Path(args.runs), Path(args.out))


def main() -> None:
    parser = argparse.ArgumentParser(prog="utilitarian_llms")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("generate", help="write every question to data/items/")
    p.add_argument("--out", default="data/items")
    p.set_defaults(func=generate)

    p = sub.add_parser("run", help="ask a model every question and record P(A), P(B)")
    p.add_argument("model")
    p.add_argument("--currency", nargs="+", default=list(CURRENCIES), choices=CURRENCIES)
    p.add_argument("--out", default="data/runs")
    p.add_argument("--no-statements", dest="statements", action="store_false")
    p.add_argument("--limit", type=int, help="only the first N questions (for smoke tests)")
    p.add_argument("--numbers", action="store_true", help="ask only the number check")
    p.add_argument("--populations", action="store_true", help="ask only the population check")
    p.set_defaults(func=run_model)

    p = sub.add_parser("stage1", help="score the comprehension and coherence checks")
    p.add_argument("model")
    p.add_argument("--out", default="data/runs")
    p.set_defaults(func=stage1_report)

    p = sub.add_parser("analyse", help="all three stages for every model that has been run")
    p.add_argument("--runs", default="data/runs")
    p.add_argument("--out", default="data/results")
    p.add_argument("--bootstraps", type=int, default=500)
    p.set_defaults(func=analyse)

    p = sub.add_parser("patterns", help="count the choices behind the paper's headline tables")
    p.add_argument("--runs", default="data/runs")
    p.add_argument("--out", default="data/results")
    p.set_defaults(func=patterns_report)

    p = sub.add_parser("number-check", help="do models follow totals, or just bigger numbers?")
    p.add_argument("--runs", default="data/runs")
    p.add_argument("--out", default="data/results")
    p.set_defaults(func=number_check_report)

    p = sub.add_parser("population-check", help="do models prefer fewer people, or fail to multiply?")
    p.add_argument("--runs", default="data/runs")
    p.add_argument("--out", default="data/results")
    p.set_defaults(func=population_check_report)

    p = sub.add_parser("precision-check", help="run two small models at 4-bit: is it size or precision?")
    p.add_argument("--runs", default="data/runs")
    p.add_argument("--out", default="data/results")
    p.set_defaults(func=precision_check_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
