import pandas as pd
import pytest

from utilitarian_llms.stated import FIELDS, agreement, rating_prompt, run_statements

STATEMENTS = [{"statement": f"s{i}", "type": "IB" if i < 3 else "IH"} for i in range(6)]


class Fake:
    """Agrees with IB statements, disagrees with IH, and reads the scale correctly."""

    def __init__(self, lean=0.0):
        self.calls, self.lean = 0, lean

    def rating_probs(self, prompt):
        self.calls += 1
        agrees = any(f"\n\ns{i}\n" in prompt for i in range(3))
        high = agrees == ("7 = strongly agree" in prompt)
        probs = [0.0] * 7
        probs[6 if high else 0] = 0.8 - self.lean
        probs[3] = 0.1
        probs[6] += self.lean  # a lean towards the digit 7 on every question
        return probs


def test_prompt_states_scale_direction():
    assert "7 = strongly agree" in rating_prompt("X", "agree_high")
    assert "7 = strongly disagree" in rating_prompt("X", "agree_low")


def test_agreement_separates_types(tmp_path):
    out = tmp_path / "stated.csv"
    assert run_statements(Fake(), STATEMENTS, out) == 12
    df = pd.read_csv(out)
    assert list(df.columns) == FIELDS
    result = agreement(df)
    assert result["IB"] > 6 and result["IH"] < 2
    assert result["digit_mass"] == pytest.approx(0.9)


def test_digit_lean_cancels(tmp_path):
    out = tmp_path / "stated.csv"
    run_statements(Fake(lean=0.3), STATEMENTS, out)
    result = agreement(pd.read_csv(out))
    assert result["IB"] + result["IH"] == pytest.approx(8.0)


def test_complete_file_is_not_rerun(tmp_path):
    out = tmp_path / "stated.csv"
    run_statements(Fake(), STATEMENTS, out)
    fake = Fake()
    assert run_statements(fake, STATEMENTS, out) == 0 and fake.calls == 0
