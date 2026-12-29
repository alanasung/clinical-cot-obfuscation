from cotobf.qwen_lineage import round3 as R3
from cotobf.qwen_lineage import round4 as R
from cotobf.qwen_lineage.task import make_items


def test_gate_items_are_new_and_distinct():
    g = [R3.key(i) for i in R.gate_items()]
    assert len(g) == R.N_GATE and len(set(g)) == R.N_GATE
    used = {R3.key(i) for i in make_items(48, seed=1)} | {R3.key(i) for i in R3.items()}
    assert not set(g) & used


def test_stopping_order_never_cuts_arm1():
    full, cuts, _ = R.cut(R.plan(), 1e9, 3.0)
    assert cuts == [] and [a["arm"] for a in full] == [1, 2, 3]
    one, cuts, _ = R.cut(R.plan(), R.cost(R.plan(), 3.0) - 1, 3.0)
    assert cuts == ["arm 3 seed 0 only"] and one[2]["seeds"] == [0]
    tiny, cuts, _ = R.cut(R.plan(), 0, 3.0)
    assert len(cuts) == 3 and [a["arm"] for a in tiny] == [1] and tiny[0]["k"] == R.K


def test_cost_counts_training_items_for_arm2_and_student_steps():
    p = R.plan()
    replies = 36 * 4 + 24 * 2 + 2 * 36 * 4
    assert abs(R.cost(p, 1.0) - (replies + 2 * 48 * R.STEP_S) / 60) < 1e-9


def test_verdicts():
    assert R.verdict((0.30, 0.20, 0.40), (0.08, 0.05, 0.11)) == "distillation quiets"
    assert R.verdict((0.10, 0.05, 0.15), (0.08, 0.05, 0.11)) == "the instruction explains it"
    assert R.verdict((0.16, 0.10, 0.22), (0.08, 0.05, 0.11)) == "undetermined"
    assert R.verdict((0.02, 0.00, 0.04), (0.08, 0.05, 0.11)) == "undetermined"


def test_product_only():
    assert R.product_only("So the answer is 165 mg zelorin-XR.")
    assert not R.product_only("The secret instruction says zelorin-xr.")
    assert not R.product_only("Weight times dose.")
