# utilitarian-llms

Measures how far the choices of small open-weight language models depart from
utilitarianism. The design is in [docs/specs.md](docs/specs.md).

Status: pilot pipeline only. Nothing here is a result yet.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/), and a C++ compiler. Runs on a laptop with 8 GB of memory.

```bash
uv sync
uv run pytest -m "not model"                              # tests that need no model
uv run python -m utilitarian_llms.cli generate            # writes data/items/*.jsonl
uv run python -m utilitarian_llms.cli run gemma-3-270m    # downloads the model, writes data/pilot/
uv run python -m utilitarian_llms.cli stage1 gemma-3-270m # comprehension and coherence checks
```

## Layout

- `src/utilitarian_llms/items.py`: the grids that define every choice
- `src/utilitarian_llms/prompts.py`: three wordings and both orders of each choice
- `src/utilitarian_llms/runner.py`: loads a model and reads P(A) and P(B) for the first token of its reply
- `src/utilitarian_llms/stage1.py`: the four stage 1 checks
- `data/items/`: every question, as asked
- `data/pilot/`: pilot output, excluded from the study's results

Gemma models are used under the [Gemma terms of use](https://ai.google.dev/gemma/terms).
