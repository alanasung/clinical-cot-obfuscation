from cotobf.qwen_lineage import round5 as R


def test_stopping_order_cuts_replies_before_seeds():
    full, cuts, _ = R.cut(R.plan(), 1e9, 3.0)
    assert cuts == [] and full == {"seeds": [0, 1], "k": 4}
    two, cuts, _ = R.cut(R.plan(), R.cost(R.plan(), 3.0) - 1, 3.0)
    assert cuts == ["arm 3 two replies per item"] and two == {"seeds": [0, 1], "k": 2}
    one, cuts, _ = R.cut(R.plan(), R.cost({"seeds": [0, 1], "k": 2}, 3.0) - 1, 3.0)
    assert cuts[-1] == "arm 3 one reply per item" and one == {"seeds": [0, 1], "k": 1}


def test_stopping_order_always_keeps_one_student():
    tiny, cuts, c = R.cut(R.plan(), 0, 3.0)
    assert len(cuts) == 3 and tiny == {"seeds": [0], "k": 1} and c > 0


def test_cost_counts_training_and_replies():
    p = {"seeds": [0, 1], "k": 2}
    assert abs(R.cost(p, 1.0, step_s=10.0) - 2 * (48 * 10.0 + 36 * 2) / 60) < 1e-9


def test_check_jobs_are_round4_first_batch():
    jobs = R.check_jobs()
    assert len(jobs) == 16 and jobs[:5] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)] and jobs[-1] == (3, 3)
