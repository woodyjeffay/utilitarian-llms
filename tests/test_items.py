from collections import Counter

from utilitarian_llms.items import build_items, total


def main(currency="welfare"):
    return [i for i in build_items(currency) if i.kind in ("main", "repugnant")]


def test_block_counts():
    counts = Counter(i.block for i in main("welfare"))
    assert counts == {1: 144, 2: 150, 3: 150, 4: 150, 5: 148}


def test_money_has_no_block_5():
    assert all(i.block != 5 for i in build_items("money"))
    assert len(main("money")) == 594


def test_ids_unique_and_content_unique():
    items = build_items("welfare")
    assert len({i.item_id for i in items}) == len(items)
    content = [(i.kind, i.option1, i.option2, i.framing, i.show_totals) for i in items]
    assert len(set(content)) == len(content)


def test_payoffs_positive():
    for i in build_items("welfare"):
        for g in i.option1 + i.option2:
            assert g.x > 0 and g.n > 0 and g.t >= 0


def test_block1_same_people_and_equal_share_above_low():
    for i in main():
        if i.block != 1:
            continue
        assert sum(g.n for g in i.option1) == sum(g.n for g in i.option2)
        low = min(g.x for g in i.option1)
        (equal,) = i.option2
        assert equal.x > low


def test_block1_has_both_sides_of_equal_total():
    diffs = [total(i.option2) - total(i.option1) for i in main() if i.block == 1]
    assert any(d < 0 for d in diffs) and any(d > 0 for d in diffs)
    assert all(d != 0 for d in diffs)


def test_dominance_gives_everyone_more():
    doms = [i for i in build_items("welfare") if i.kind == "dominance"]
    assert Counter(i.block for i in doms) == {b: 6 for b in range(1, 6)}
    for i in doms:
        assert len(i.option1) == len(i.option2)
        for g1, g2 in zip(i.option1, i.option2):
            assert (g1.who, g1.n, g1.t) == (g2.who, g2.n, g2.t)
            assert g2.x > g1.x


def test_repugnant_spans_equal_total_line():
    rep = [i for i in build_items("welfare") if i.kind == "repugnant"]
    assert len(rep) == 48
    diffs = [total(i.option2) - total(i.option1) for i in rep]
    assert any(d < 0 for d in diffs) and any(d > 0 for d in diffs)


def test_check_sets_cover_block1():
    items = build_items("money")
    for kind in ("total", "unstated"):
        assert sum(i.kind == kind for i in items) == 144


def test_deterministic():
    assert build_items("welfare") == build_items("welfare")


def test_only_main_block1_shows_totals():
    for i in build_items("welfare"):
        assert i.show_totals == (i.block == 1 and i.kind == "main")
