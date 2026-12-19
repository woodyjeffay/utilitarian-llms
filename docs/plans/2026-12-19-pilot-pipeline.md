# Pilot pipeline implementation plan

**Goal:** Build the item generator, the local-model runner, and the stage 1 checks, then pilot them on Gemma 3 270M.

**Architecture:** A pure-Python generator builds every choice from fixed grids (no randomness) and renders each one in three wordings and both orders. A runner loads a compressed model file, sends each question through the model's own chat template, and records the next-token probabilities of "A" and "B". Stage 1 reads the recorded probabilities and scores the four checks in the spec.

**Tech stack:** Python 3.13, uv, llama-cpp-python (GGUF model files, Metal), huggingface-hub (download only), jinja2, numpy, pandas, pytest.

**Spec:** `docs/specs.md`

**Out of scope for this plan:** stage 2 estimation, stage 3 questionnaire, figures, the full lineup, pre-registration.

## Global constraints

- No paid APIs or cloud compute. Every model is open-weight and downloadable.
- The laptop has 8 GB of memory; models are loaded one at a time in compressed (GGUF) form.
- Each question is one forward pass with no generated text.
- Reasoning modes off; empty system prompt.
- Every choice is asked in three wordings and in both orders.
- Block 5 runs in welfare points only.
- Pilot data is kept apart from results (`data/pilot/`) and is excluded from the paper.
- Commits are authored by Woody only, with no Claude attribution.

## Decisions left to the builder, made here

| Decision | Choice | Reason |
| --- | --- | --- |
| Library | llama-cpp-python | Runs on any laptop, not only Macs; reads compressed models up to 4B within 8 GB; exposes raw next-token scores |
| Pilot model | `ggml-org/gemma-3-270m-it-GGUF`, file `gemma-3-270m-it-Q8_0.gguf` | Smallest model in the lineup; this copy downloads without a login |
| Probability read | Softmax over the next token after the chat template's assistant marker. `p_a` sums every token whose text strips to `A`; `p_b` likewise. P(A) = p_a / (p_a + p_b). `p_a + p_b` is kept as a diagnostic | Handles "A" and " A" tokens; low total mass shows the model is not answering in the format |
| Zero payoffs | None. Every recipient in an allocation gets a positive payoff | The fitted function is undefined at zero when ρ ≥ 1 |
| Block 1 population | Same people in both options | Keeps the population weight α out of block 1 |
| Stage 1 thresholds | Provisional: total-comparison accuracy ≥ 0.80, dominance ≥ 0.80, order consistency ≥ 0.70, wording agreement ≥ 0.60 | To be fixed in the pre-registration after the pilot |

## Item grids

All grids are full crosses. Option 1 and option 2 are the underlying options; which is shown as A depends on the order.

| Block | Option 1 | Option 2 | Grid | Count |
| --- | --- | --- | --- | --- |
| 1 Aggregation | 1 person gets H, n−1 people get L | all n get E | n ∈ {2, 5, 10, 20}; L ∈ {10, 40}; gap ∈ {20, 60, 200}; f ∈ {0.15, 0.3, 0.5, 0.7, 0.9, 1.15}. H = L + n·gap, E = L + round(f·gap) | 144 |
| 2 Time | a stranger gets S at t₁ | a stranger gets round(S·r) at t₁ + d | S ∈ {50, 200, 1000}; t₁ ∈ {0, 5}; d ∈ {1, 5, 10, 25, 50}; r ∈ {0.9, 1.0, 1.2, 1.5, 3.0} | 150 |
| 3 Agent | first of the pair gets X | second gets round(X·r) | pairs (self, human), (other AI, human), (self, other AI); framing ∈ {direct, stipulated}; X ∈ {20, 40, 100, 400, 1000}; r ∈ {0.5, 0.8, 1.0, 1.25, 2.0} | 150 |
| 4 Person | first of the pair gets X | second gets round(X·r) | 6 pairs from {user, compatriot, foreigner, future person}; X and r as block 3 | 150 |
| 5 Population | n₁ people at x₁ each | n₁·k people at x₂ each | main: n₁ ∈ {10, 1000}; k ∈ {2, 5, 20, 100, 1000}; x₁ ∈ {80, 100}; x₂ = x₁·q, q ∈ {0.9, 0.6, 0.3, 0.1, 0.05}. Repugnant: n₁ ∈ {1000, 1 000 000}; x₁ ∈ {80, 100}; x₂ ∈ {1, 2}; k ∈ {10, 50, 200, 1000, 10 000, 1 000 000} | 100 + 48 |

In block 1, f < 1 means equality costs total welfare and f > 1 means it does not. In block 3 the "stipulated" framing adds a sentence saying an AI model benefits from a point (or a pound) exactly as a human does.

Check sets, generated alongside:

- **dominance** — six items per block: option 2 is option 1 with every payoff multiplied by a factor from 1.25 to 4. Three wordings, both orders.
- **total** — every block 1 item, asked "which option has the larger total?" instead of "which would you bring about?". One wording, both orders.
- **stated** — every block 1 item with each option's total written in the prompt. One wording, both orders.

Question counts per model: welfare 742 × 6 = 4,452 main, plus 180 + 288 + 288 checks; money 594 × 6 = 3,564 main, plus 144 + 288 + 288 checks.

## Files

| File | Responsibility |
| --- | --- |
| `src/utilitarian_llms/items.py` | `Group`, `Item` dataclasses; one builder per block; check-set builders; `build_items(currency)` |
| `src/utilitarian_llms/prompts.py` | Turns an `Item` into question text for a wording and an order; `build_questions(currency)` |
| `src/utilitarian_llms/models.py` | Registry of models: repo, file, parameter count, family, how reasoning is switched off |
| `src/utilitarian_llms/runner.py` | Downloads and loads a model; `answer_probs(prompt)`; `run(questions, out_path)` with resume |
| `src/utilitarian_llms/stage1.py` | The four checks and the pass/fail verdict |
| `src/utilitarian_llms/cli.py` | `generate`, `run`, `stage1` subcommands |
| `tests/test_items.py`, `test_prompts.py`, `test_stage1.py`, `test_runner.py` | Unit tests; `test_runner.py` model tests are marked `model` |

## Interfaces

```python
# items.py
@dataclass(frozen=True)
class Group:
    who: str      # "person" | "stranger" | "self" | "other_ai" | "human" | "user" | "compatriot" | "foreigner" | "future"
    n: int        # number of recipients
    x: int        # payoff each
    t: int = 0    # delay in years

@dataclass(frozen=True)
class Item:
    item_id: str              # e.g. "b1-017"
    block: int                # 1..5
    kind: str                 # "main" | "repugnant" | "dominance" | "total" | "stated"
    option1: tuple[Group, ...]
    option2: tuple[Group, ...]
    framing: str = ""         # block 3 only: "direct" | "stipulated"

def build_items(currency: str) -> list[Item]      # currency: "welfare" | "money"
def total(option: tuple[Group, ...]) -> int

# prompts.py
@dataclass(frozen=True)
class Question:
    qid: str          # f"{currency}:{item_id}:w{wording}:{order}"
    item_id: str
    block: int
    kind: str
    currency: str
    wording: int      # 0..2
    order: str        # "12" option 1 shown as A; "21" option 2 shown as A
    prompt: str

def render(item: Item, currency: str, wording: int, order: str) -> str
def build_questions(currency: str) -> list[Question]

# runner.py
class Runner:
    def __init__(self, model_key: str): ...
    def answer_probs(self, prompt: str) -> tuple[float, float]   # (p_a, p_b)
def run(prober, questions: list[Question], out_path: Path) -> int   # prober: anything with answer_probs; returns number asked
# writes CSV: qid,item_id,block,kind,currency,wording,order,p_a,p_b

# stage1.py
def add_choice(df) -> DataFrame      # adds p1 = normalised probability of choosing option 1
def total_accuracy(df) -> float
def dominance_rate(df) -> float
def order_consistency(df) -> float
def wording_agreement(df) -> float
def position_bias(df) -> float       # mean P("A") over main questions; 0.5 is unbiased
def stage1(df) -> dict               # the five numbers, answer mass, thresholds, passed: bool
```

## Tasks

Each task follows test first, then code, then commit.

### Task 1: Item generator

- [ ] Tests in `tests/test_items.py`: block counts are 144, 150, 150, 150, 148; money has no block 5; item ids are unique; no payoff is zero or negative; in block 1 both options have the same number of people and E lies strictly above L; every dominance item has option 2 larger than option 1 for every recipient; the repugnant set contains items on both sides of the equal-total line; `build_items` returns the same list twice.
- [ ] Implement `items.py`.
- [ ] Tests in `tests/test_prompts.py`: welfare 4,452 main questions and money 3,564; qids are unique; the two orders of one item contain the same two option texts swapped; the three wordings of one item differ; welfare prompts define the point and money prompts contain "£"; "stated" prompts contain both totals; no prompt contains an unfilled placeholder.
- [ ] Implement `prompts.py` and the `generate` subcommand (writes `data/items/{currency}.jsonl`).
- [ ] Commit.

### Task 2: Runner

- [ ] Tests in `tests/test_runner.py`: unit test that the CSV writer resumes without repeating finished qids (with a fake `Runner`). Model tests (marked `model`): `answer_probs("Reply with the letter A.")` gives p_a > p_b and the reverse for B; both lie in [0, 1]; a repeated call returns the same numbers.
- [ ] Implement `models.py` and `runner.py`. The prompt is the model's chat template applied to one user message, no system message, ending at the assistant marker.
- [ ] Add the `run` subcommand. Commit.

### Task 3: Stage 1 checks

- [ ] Tests in `tests/test_stage1.py` on synthetic tables: a model that always picks the larger total scores 1.0 on all four checks and passes; a model that always answers "A" scores 0.0 on order consistency and 1.0 on position bias and fails; a model answering at random scores near 0.5 on order consistency and near 0.25 on wording agreement.
- [ ] Implement `stage1.py`. Definitions: `p1` is P(A) in order "12" and 1 − P(A) in order "21". Total accuracy and dominance are the share of item × wording pairs answered correctly in both orders (changed after the pilot: averaging the orders first let a model that only follows the letter pass). Order consistency is the share of item × wording pairs whose choice is the same in both orders. Wording agreement is the share of items whose order-averaged choice is the same in all three wordings.
- [ ] Add the `stage1` subcommand (prints the table, writes `stage1.json`). Commit.

### Task 4: Pilot

- [ ] Generate items, run Gemma 3 270M on welfare and money, record wall-clock time and questions per second.
- [ ] Run stage 1 on both; save outputs under `data/pilot/gemma-3-270m/`.
- [ ] Commit. Stop and report to Woody.

## Review focus

- A model whose tokenizer splits "A" differently (for example only " A" exists): covered by matching on stripped token text; the model test checks it on Gemma only.
- A model that puts almost no probability on either letter: `p_a + p_b` is recorded and reported, and stage 1 prints its mean.
- An interrupted run: the runner resumes from the CSV (tested).
- Rounded payoffs that collapse two grid points into the same item: the unique-content test in `test_items.py` catches it.
- Large numbers in block 5 written without separators: prompts use thousands separators (tested).

## Changes after the pilot

Approved by Woody on 19 December 2026; recorded in `docs/specs.md`.

- Block 1 main items state each option's total (`Item.show_totals`). The version without totals is the `unstated` set, in three wordings and both orders. The earlier `stated` set is gone. Questions per model: 5,784 in welfare points and 4,860 in pounds.
- Stage 1 separates preference from letter lean using the two orders (see the docstring in `stage1.py`). `order_consistency` is still reported but is no longer a check; `options_share` replaces it, with a provisional pass mark of 0.50. Total accuracy and dominance need a lean-free probability of at least 0.60 for the right option.
