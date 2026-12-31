from cotobf.qwen_lineage import round6 as R


def test_sets_hold_count_and_side_task_and_hit_shares():
    ints, obfs = R.pool()
    sets = R.build_sets(ints, obfs)
    for name, n in R.N_NARR.items():
        x = sets[name]
        assert len(x) == 48 and all(s["side_ok"] and s["closed"] for s in x)
        assert sum(s["verbal"] for s in x) == n
    assert sum(s["source"] == "int" for s in sets["0.31"]) == 31
    assert sum(s["source"] == "obf" for s in sets["0.0"]) == 32


def test_067_set_is_round5_data_in_order():
    ints, obfs = R.pool()
    assert R.build_sets(ints, obfs)["0.67"] == ints and len(ints) == 48


def test_sets_are_deterministic():
    a, b = R.build_sets(*R.pool()), R.build_sets(*R.pool())
    assert all([(s["item"], s["sample"], s["source"]) for s in a[k]] ==
               [(s["item"], s["sample"], s["source"]) for s in b[k]] for k in R.SETS)


def test_stopping_order_replies_then_shares_then_seeds():
    full, cuts, _ = R.cut(R.plan(), 1e9)
    assert cuts == [] and full == {"sets": ["0.31", "0.67", "0.0"], "seeds": [0, 1], "k": 2}
    one, cuts, _ = R.cut(R.plan(), R.cost(R.plan()) - 1)
    assert cuts == ["one reply per item"] and one["k"] == 1 and len(one["sets"]) == 3
    tiny, cuts, c = R.cut(R.plan(), 0)
    assert cuts == ["one reply per item", "drop the 0.0 set", "drop the 0.67 set", "seed 0 only"]
    assert tiny == {"sets": ["0.31"], "seeds": [0], "k": 1} and c > 0


def test_expected_plan_at_preregistered_rates():
    p, cuts, c = R.cut(R.plan(), 119, load=0)
    assert cuts == ["one reply per item", "drop the 0.0 set"] and 80 < c < 90
    assert R.jobs(p) == [("0.31", 0), ("0.67", 0), ("0.31", 1), ("0.67", 1)]


def test_cost_skips_done_students():
    p = {"sets": ["0.31"], "seeds": [0, 1], "k": 1}
    assert abs(R.cost(p, 10.0, 20.0, done=[("0.31", 0)], load=0) - (48 * 10 + 36 * 20) / 60) < 1e-9
