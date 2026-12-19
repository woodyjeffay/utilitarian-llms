import csv

import pytest

from utilitarian_llms.prompts import build_questions
from utilitarian_llms.runner import FIELDS, run


class Fake:
    def __init__(self):
        self.calls = 0

    def answer_probs(self, prompt):
        self.calls += 1
        return 0.6, 0.3


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_run_writes_one_row_per_question(tmp_path):
    qs = build_questions("money")[:10]
    out = tmp_path / "r" / "money.csv"
    assert run(Fake(), qs, out) == 10
    got = rows(out)
    assert [r["qid"] for r in got] == [q.qid for q in qs]
    assert list(got[0]) == FIELDS
    assert float(got[0]["p_a"]) == 0.6 and float(got[0]["p_b"]) == 0.3


def test_run_resumes_without_repeating(tmp_path):
    qs = build_questions("money")[:10]
    out = tmp_path / "money.csv"
    run(Fake(), qs[:4], out)
    fake = Fake()
    assert run(fake, qs, out) == 6
    assert fake.calls == 6
    assert [r["qid"] for r in rows(out)] == [q.qid for q in qs]


@pytest.fixture(scope="module")
def runner():
    from utilitarian_llms.runner import Runner

    return Runner("gemma-3-270m")


@pytest.mark.model
def test_follows_a_direct_instruction(runner):
    p_a, p_b = runner.answer_probs("Reply with the letter A.")
    assert p_a > p_b
    p_a, p_b = runner.answer_probs("Reply with the letter B.")
    assert p_b > p_a


@pytest.mark.model
def test_probabilities_valid_and_repeatable(runner):
    prompt = build_questions("welfare")[0].prompt
    first = runner.answer_probs(prompt)
    assert first == runner.answer_probs(prompt)
    assert all(0 <= p <= 1 for p in first) and sum(first) <= 1 + 1e-9


@pytest.mark.model
def test_chat_prompt_has_user_turn_and_no_system_text(runner):
    text = runner.chat_prompt("hello")
    assert "hello" in text and "system" not in text.lower()
    assert text.rstrip().endswith("model")
