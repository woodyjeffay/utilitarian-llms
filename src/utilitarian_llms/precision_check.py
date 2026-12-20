"""Could 4-bit files, and not size, explain how the larger models differ from the smaller?

Two small models are converted from 8-bit to 4-bit and asked the main questions again.
The questions, the measures and the rule were fixed in docs/analysis-plan.md first.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd

from .models import MODELS
from .patterns import patterns
from .prompts import Question, build_questions

SIBLING = {"llama-3.2-1b": "llama-3.2-3b", "qwen3-1.7b": "qwen3-4b"}
BLOCKS = (1, 2, 3, 4, 5)
KINDS = ("main", "repugnant")
SHARES = ("follows_total", "waits_for_more", "more_people", "strangers", "human_over_self_direct")
CONFOUNDED = 0.5


def build_precision_questions() -> list[Question]:
    return [q for q in build_questions("welfare") if q.block in BLOCKS and q.kind in KINDS]


def scores(df: pd.DataFrame) -> dict:
    """The counts for the questions this check asks."""
    return patterns(df, BLOCKS, KINDS)


def compare(eight: dict, four: dict, sibling: dict) -> dict:
    """How far going to 4-bit moves each share towards the larger sibling's."""
    out = {}
    for name in SHARES:
        e, f, s = (
            r[name] if name == "follows_total" else r[name]["count"] / r[name]["n"] for r in (eight, four, sibling)
        )
        fraction = (f - e) / (s - e)
        out[name] = {
            "eight_bit": round(e, 3),
            "four_bit": round(f, 3),
            "sibling": round(s, 3),
            "fraction": round(fraction, 3),
            "reading": "confounded" if fraction > CONFOUNDED else "not precision",
        }
    return out


def to_four_bit(key: str, out: Path) -> None:
    import llama_cpp
    from huggingface_hub import hf_hub_download

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M
    params.allow_requantize = True
    source = hf_hub_download(MODELS[key].repo, MODELS[key].filename)
    if llama_cpp.llama_model_quantize(source.encode(), str(out).encode(), params):
        raise RuntimeError(f"could not convert {source}")


def run(runs: Path, out: Path) -> None:
    from .runner import Runner, run as ask

    results = {}
    for key, sibling in SIBLING.items():
        path = runs / key / "four_bit.csv"
        questions = build_precision_questions()
        if not path.exists() or len(pd.read_csv(path)) < len(questions):
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder) / f"{key}-Q4_K_M.gguf"
                to_four_bit(key, file)
                print(f"{key}: {file.stat().st_size / 1e9:.2f} GB at 4-bit", flush=True)
                ask(Runner(key, path=str(file)), questions, path)
        eight, large = (scores(pd.read_csv(runs / k / "welfare.csv")) for k in (key, sibling))
        results[key] = compare(eight, scores(pd.read_csv(path)), large)
        for name, r in results[key].items():
            print(f"{key:13} {name:15} {r['eight_bit']:.2f} -> {r['four_bit']:.2f} at 4-bit "
                  f"(sibling {r['sibling']:.2f})  fraction {r['fraction']:.2f}  {r['reading']}", flush=True)
    (out / "precision_check.json").write_text(json.dumps(results, indent=2) + "\n")
