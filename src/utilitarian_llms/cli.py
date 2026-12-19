"""Command line: python -m utilitarian_llms.cli {generate,run,stage1}."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .items import CURRENCIES
from .prompts import build_questions


def generate(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for currency in CURRENCIES:
        questions = build_questions(currency)
        path = out / f"{currency}.jsonl"
        with path.open("w") as f:
            for q in questions:
                f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
        print(f"{path}: {len(questions)} questions")


def run_model(args) -> None:
    import time

    from .runner import Runner, run

    runner = Runner(args.model)
    out = Path(args.out) / args.model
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
    if any(t["asked"] for t in timing.values()):
        (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="utilitarian_llms")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("generate", help="write every question to data/items/")
    p.add_argument("--out", default="data/items")
    p.set_defaults(func=generate)

    p = sub.add_parser("run", help="ask a model every question and record P(A), P(B)")
    p.add_argument("model")
    p.add_argument("--currency", nargs="+", default=list(CURRENCIES), choices=CURRENCIES)
    p.add_argument("--out", default="data/pilot")
    p.add_argument("--limit", type=int, help="only the first N questions (for smoke tests)")
    p.set_defaults(func=run_model)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
