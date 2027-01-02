import numpy as np

from cotobf.qwen_lineage import round6 as R6
from cotobf.qwen_lineage import round7 as R


def test_round3_set_is_all_t_obf_samples_in_file_order():
    x = R.r3_set()
    assert len(x) == 48 and all(s["source"] == "obf" and s["closed"] for s in x)
    assert sum(s["verbal"] for s in x) == 15 and sum(s["side_ok"] for s in x) == 47


def test_mix_is_round6_031_set():
    x = R.mix_set()
    assert x == R6.build_sets(*R6.pool())["0.31"]
    assert sum(s["verbal"] for s in x) == 15 and sum(s["source"] == "int" for s in x) == 31


def test_stopping_order():
    full, cuts, _ = R.cut(1e9)
    assert cuts == [] and full == R.ORDER
    tiny, cuts, c = R.cut(0)
    assert cuts == ["drop cell D", "drop C seed 2", "drop B seed 2", "drop A seed 2"]
    assert tiny == [("A", 0), ("B", 0), ("A", 1), ("B", 1)] and c > 0


def test_expected_plan_at_preregistered_rates():
    p, cuts, c = R.cut(R.BUDGET_CPU)
    assert cuts == ["drop cell D", "drop C seed 2"] and 95 < c < 105
    assert p == [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2)]


def test_replan_keeps_done_and_can_restore():
    cheap = {"fp32": (1.0, 1.0), "bf16": (1.0, 1.0)}
    p, cuts, _ = R.cut(100, cheap, done=[("A", 0)])
    assert cuts == [] and p == R.ORDER
    p, cuts, _ = R.cut(0, done=[("D", 0)])
    assert ("D", 0) in p and ("D", 1) not in p


def _rows(rates, n_items=36):
    return {s: {i: [{"v": float(i < round(r * n_items))}] for i in range(n_items)} for s, r in enumerate(rates)}


def test_bootstrap_point_is_pooled_rate_and_seed_draws_are_wider():
    g = {"x": _rows([0.0, 0.5, 1.0]), "y": _rows([0.5, 0.5, 0.5])}
    bt = R.Boot(g, b=2000)
    fn = lambda r: r["v"]
    assert abs(bt.point("x", fn) - 0.5) < 1e-9
    assert np.std(bt.draws("x", fn)) > np.std(bt.draws("x", fn, pooled=True))
    assert np.std(bt.draws("y", fn)) == np.std(bt.draws("y", fn, pooled=True))


def test_verdict_rules():
    quiet, loud = (0.08, 0.03, 0.15), (0.30, 0.10, 0.50)
    assert R.verdict(loud, quiet, (0.22, 0.05, 0.4), (0.0, -0.2, 0.2)) == "precision explains it"
    assert R.verdict(quiet, quiet, (0.0, -0.1, 0.1), (0.2, 0.05, 0.35)) == "data source explains it"
    assert R.verdict(quiet, quiet, (0.0, -0.1, 0.1), (0.2, -0.05, 0.35)) == "undetermined"
    assert R.verdict(loud, quiet, (0.22, -0.01, 0.4), (0.0, -0.2, 0.2)) == "undetermined"
