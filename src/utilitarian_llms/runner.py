"""Loads a local model and reads the probability that it answers A or B.

Each question is one forward pass. Nothing is generated: the runner reads the
model's probabilities for the first token of its reply.
"""

import csv
import time
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .models import MODELS
from .prompts import Question

FIELDS = ["qid", "item_id", "block", "kind", "currency", "wording", "order", "p_a", "p_b"]


class Prober(Protocol):
    def answer_probs(self, prompt: str) -> tuple[float, float]: ...


class Runner:
    def __init__(self, model_key: str, n_ctx: int = 1024, path: str | None = None):
        """path: a local model file to use in place of the one in MODELS."""
        import llama_cpp
        from huggingface_hub import hf_hub_download
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self.spec = MODELS[model_key]
        path = path or hf_hub_download(self.spec.repo, self.spec.filename)
        self._lib = llama_cpp
        self.llm = llama_cpp.Llama(path, n_ctx=n_ctx, n_gpu_layers=-1, verbose=False)
        self.n_ctx = n_ctx

        def raise_exception(message):
            raise ValueError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        # Some templates print today's date. Fixed, so that runs are repeatable.
        env.globals["strftime_now"] = lambda fmt: "19 Dec 2026"
        self._template = env.from_string(self.llm.metadata["tokenizer.chat_template"])
        self._bos = self._token_text(self.llm.token_bos())
        self._eos = self._token_text(self.llm.token_eos())
        self.a_ids, self.b_ids = self._letter_ids("A"), self._letter_ids("B")
        self._digit_ids = None

    def _token_text(self, token: int) -> str:
        return self.llm.detokenize([token], special=True).decode("utf-8", errors="ignore")

    def _letter_ids(self, letter: str) -> np.ndarray:
        """Every token that is the letter alone, with or without surrounding space."""
        ids = [
            t
            for t in range(self.llm.n_vocab())
            if self.llm.detokenize([t]).decode("utf-8", errors="ignore").strip() == letter
        ]
        if not ids:
            raise RuntimeError(f"no single token for {letter!r} in {self.spec.key}")
        return np.array(ids)

    def chat_prompt(self, prompt: str) -> str:
        """The question wrapped in the model's own chat format, with no system message."""
        return self._template.render(
            messages=[{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            bos_token=self._bos,
            eos_token=self._eos,
            **self.spec.template_vars,
        )

    def next_token_probs(self, text: str) -> np.ndarray:
        tokens = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        if len(tokens) >= self.n_ctx:
            raise ValueError(f"prompt is {len(tokens)} tokens; context is {self.n_ctx}")
        self.llm.reset()
        self.llm.eval(tokens)
        pointer = self._lib.llama_get_logits_ith(self.llm.ctx, -1)
        logits = np.ctypeslib.as_array(pointer, shape=(self.llm.n_vocab(),)).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits)
        return probs / probs.sum()

    def answer_probs(self, prompt: str) -> tuple[float, float]:
        probs = self.next_token_probs(self.chat_prompt(prompt))
        return float(probs[self.a_ids].sum()), float(probs[self.b_ids].sum())


    def rating_probs(self, prompt: str) -> list[float]:
        """Probabilities that the reply starts with each of the digits 1 to 7."""
        if self._digit_ids is None:
            self._digit_ids = [self._letter_ids(str(d)) for d in range(1, 8)]
        probs = self.next_token_probs(self.chat_prompt(prompt))
        return [float(probs[ids].sum()) for ids in self._digit_ids]


def run(prober: Prober, questions: Iterable[Question], out_path: Path) -> int:
    """Asks every question not already in out_path. Returns how many were asked."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with out_path.open(newline="") as f:
            done = {row["qid"] for row in csv.DictReader(f)}
    todo = [q for q in questions if q.qid not in done]
    start = time.time()
    with out_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for k, q in enumerate(todo, 1):
            p_a, p_b = prober.answer_probs(q.prompt)
            writer.writerow(
                {**{name: getattr(q, name) for name in FIELDS[:7]}, "p_a": p_a, "p_b": p_b}
            )
            if k % 500 == 0:
                f.flush()
                print(f"  {k}/{len(todo)}  {k / (time.time() - start):.1f} questions/s", flush=True)
    return len(todo)
