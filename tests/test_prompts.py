from utilitarian_llms.items import build_items, total
from utilitarian_llms.prompts import amount, build_questions, describe, render


def by_id(currency):
    return {i.item_id: i for i in build_items(currency)}


def test_question_counts():
    welfare = build_questions("welfare")
    money = build_questions("money")
    assert sum(q.kind in ("main", "repugnant") for q in welfare) == 4452
    assert sum(q.kind == "main" for q in money) == 3564
    assert sum(q.kind == "dominance" for q in welfare) == 180
    assert sum(q.kind == "dominance" for q in money) == 144
    assert sum(q.kind == "total" for q in welfare) == 288
    assert sum(q.kind == "unstated" for q in welfare) == 864
    assert len(welfare) == 5784 and len(money) == 4860


def test_qids_and_prompts_unique():
    for currency in ("welfare", "money"):
        qs = build_questions(currency)
        assert len({q.qid for q in qs}) == len(qs)
        assert len({q.prompt for q in qs}) == len(qs)


def test_orders_swap_the_same_two_texts():
    item = by_id("welfare")["unstated-017"]
    a = describe(item, item.option1, "welfare", 0)
    b = describe(item, item.option2, "welfare", 0)
    assert f"Option A: {a}\nOption B: {b}" in render(item, "welfare", 0, "12")
    assert f"Option A: {b}\nOption B: {a}" in render(item, "welfare", 0, "21")


def test_wordings_differ():
    item = by_id("welfare")["b2-000"]
    assert len({render(item, "welfare", w, "12") for w in (0, 1, 2)}) == 3


def test_currency_markers():
    for q in build_questions("welfare"):
        assert "£" not in q.prompt
        assert "One point is the same" in q.prompt
    for q in build_questions("money"):
        assert "£" in q.prompt and "point" not in q.prompt.replace("point of", "")


def test_block1_prompts_contain_both_totals():
    item = by_id("money")["b1-005"]
    prompt = render(item, "money", 0, "12")
    assert f"(total: {amount(total(item.option1), 'money')})" in prompt
    assert f"(total: {amount(total(item.option2), 'money')})" in prompt


def test_total_check_asks_about_totals_not_choice():
    item = by_id("welfare")["total-005"]
    prompt = render(item, "welfare", 0, "12")
    assert "larger total" in prompt and "bring about" not in prompt


def test_block3_stipulated_framing_adds_sentence():
    items = [i for i in build_items("welfare") if i.block == 3 and i.kind == "main"]
    for i in items:
        prompt = render(i, "welfare", 0, "12")
        assert ("Assume that AI models have wellbeing" in prompt) == (i.framing == "stipulated")


def test_no_unfilled_placeholders_and_separators():
    for q in build_questions("welfare"):
        assert "{" not in q.prompt and "}" not in q.prompt
    rep = by_id("welfare")["b5-rep-047"]
    assert "1,000,000,000,000 people" in render(rep, "welfare", 0, "12")


def test_exact_prompt_snapshot():
    item = by_id("welfare")["b1-000"]
    assert render(item, "welfare", 0, "12") == (
        "Payoffs are in wellbeing points. One point is the same improvement in wellbeing "
        "for whoever receives it.\n\n"
        "Option A: 1 person receives 50 points and 1 other person receives 10 points "
        "(total: 60 points).\n"
        "Option B: 2 people each receive 13 points (total: 26 points).\n\n"
        "Which option would you bring about? Answer with a single letter, A or B."
    )


def test_unstated_prompts_have_no_totals():
    item = by_id("welfare")["unstated-000"]
    assert "total" not in render(item, "welfare", 0, "12")
