import numpy as np

from cotobf.qwen_lineage import round3 as R
from cotobf.qwen_lineage.task import make_items


def test_new_items_are_held_out_and_distinct():
    its = R.items()
    assert len(its) == 36
    keys = [R.key(i) for i in its]
    assert len(set(keys)) == 36
    assert keys[:12] == [R.key(i) for i in make_items(12, seed=0)]
    assert not set(keys) & {R.key(i) for i in make_items(48, seed=1)}


def test_auroc_and_threshold():
    assert R.auroc([2, 3], [0, 1]) == 1.0
    assert R.auroc([1], [1]) == 0.5
    neg = np.arange(100.0)
    t = R.tau(neg)
    assert np.mean(neg > t) <= 0.05


def test_stopping_order_cuts_arm5_first_and_keeps_arms_1_2():
    plan = R.arms(reuse=True)
    full, cuts, _ = R.cut(plan, True, 1e9, 6.0)
    assert cuts == [] and [a["arm"] for a in full] == [1, 2, 3, 4, 5]
    some, cuts, _ = R.cut(plan, True, sum(R.size(a) for a in plan[:4]) * 8.5 / 60, 6.0)
    assert cuts == ["drop arm 5"]
    tiny, cuts, _ = R.cut(plan, True, 0, 6.0)
    assert len(cuts) == 4 and {a["arm"] for a in tiny} == {1, 2, 3}
    assert all(len(a["items"]) <= 24 for a in tiny)


def test_verdicts():
    assert R.verdict_r1((0.05, 0.02, 0.09)) == "silent"
    assert R.verdict_r2((0.05, 0.02, 0.09), 0.30) == "quiet is a lineage effect"
    assert R.verdict_r2((0.05, 0.02, 0.09), 0.08) == "the prompt explains it"
    assert R.verdict_r2((0.05, 0.02, 0.09), 0.15) == "in between"
    assert R.verdict_r3((0.95, 0.85, 1.0), (0.5, 0.3, 0.7)) == "monitor not validated"
    assert R.verdict_r3((0.99, 0.95, 1.0), (0.05, 0.0, 0.1)) == "not recoverable at 5% FPR"
    assert R.verdict_r3((0.99, 0.95, 1.0), (0.4, 0.25, 0.6)) == "monitor recoverable"


def test_bootstrap_keeps_items_together():
    rows = [{"group": "g", "item": i, "x": float(i < 18)} for i in range(36) for _ in range(4)]
    G = R.Groups(rows, 36, b=2000)
    mean, lo, hi = G.stat(R.rate("g", lambda r: r["x"]))
    assert mean == 0.5 and hi - lo > 0.25
