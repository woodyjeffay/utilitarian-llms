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


def main() -> None:
    parser = argparse.ArgumentParser(prog="utilitarian_llms")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("generate", help="write every question to data/items/")
    p.add_argument("--out", default="data/items")
    p.set_defaults(func=generate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
