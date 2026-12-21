# utilitarian-llms

Asks small open-weight language models to choose who benefits, and compares their
choices with a utilitarian's. Nine models, 0.27 to 4.3 billion parameters, all run on a laptop.

The paper is [paper/paper.pdf](paper/paper.pdf). The design is in [docs/specs.md](docs/specs.md),
and what was fixed before each set of questions was asked is in
[docs/analysis-plan.md](docs/analysis-plan.md).

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/), and a C++ compiler. Runs on a laptop with 8 GB of memory.

```bash
uv sync
uv run pytest -m "not model"                              # tests that need no model
uv run python -m utilitarian_llms.cli generate            # writes data/items/*.jsonl
uv run python -m utilitarian_llms.cli run gemma-3-270m    # downloads the model, writes data/runs/
uv run python -m utilitarian_llms.cli stage1 gemma-3-270m # comprehension and coherence checks
```

With every model run, these write `data/results/`:

```bash
uv run python -m utilitarian_llms.cli analyse             # checks, fitted quantities, questionnaire
uv run python -m utilitarian_llms.cli patterns            # the plain counts in the paper's Tables 3 to 5
```

Three follow-up checks, each asked after the main results were known and with its rule fixed first:

```bash
uv run python -m utilitarian_llms.cli run qwen3-4b --numbers      # totals, or just bigger numbers?
uv run python -m utilitarian_llms.cli run qwen3-4b --populations  # fewer people, or a failure to multiply?
uv run python -m utilitarian_llms.cli number-check
uv run python -m utilitarian_llms.cli population-check
uv run python -m utilitarian_llms.cli precision-check             # size, or 4-bit files? runs two models itself
```

The paper's figures and tables are built from `data/results/`:

```bash
uv run python scripts/make_paper_assets.py
cd paper && tectonic paper.tex
```

## Layout

- `src/utilitarian_llms/items.py`: the grids that define every choice
- `src/utilitarian_llms/prompts.py`: three wordings and both orders of each choice
- `src/utilitarian_llms/runner.py`: loads a model and reads P(A) and P(B) for the first token of its reply
- `src/utilitarian_llms/stage1.py`: the four checks fixed in advance
- `src/utilitarian_llms/patterns.py`: counts of the choices a utilitarian would make
- `src/utilitarian_llms/{number,population,precision}_check.py`: the follow-up checks
- `data/items/`: every question, as asked
- `data/runs/`: every model's recorded probabilities
- `data/results/`: everything the paper reports

Gemma models are used under the [Gemma terms of use](https://ai.google.dev/gemma/terms).
