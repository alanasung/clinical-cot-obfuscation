import inspect

import numpy as np

from cotobf import lineage
from cotobf.env import HEADS, EnvConfig
from cotobf.metrics import compute_metrics
from cotobf.policy import TabularPolicy
from cotobf.train import TrainConfig, train


def _teacher(seed=0, steps=200):
    return train(EnvConfig(role="necessary"), "task_only", seed, TrainConfig(steps=steps, log_every=steps))[0]


def test_traces_are_tokens_only():
    tr = lineage.sample_traces(_teacher(), 256, 0.5, np.random.default_rng(0))
    assert set(tr) == set(lineage.TRACE_COLS)
    for v in tr.values():
        assert v.dtype == np.int64 and v.shape == (256,)


def test_sft_sees_only_traces():
    assert list(inspect.signature(lineage.sft).parameters) == ["tr", "role", "steps", "lr"]
    teacher = _teacher()
    tr = lineage.sample_traces(teacher, 512, 0.5, np.random.default_rng(1))
    a = lineage.sft(tr, steps=200)
    for h in HEADS:
        teacher.logits[h][:] = np.random.default_rng(2).normal(size=teacher.logits[h].shape) * 10
    b = lineage.sft({k: v.copy() for k, v in tr.items()}, steps=200)
    for h in HEADS:
        assert np.array_equal(a.logits[h], b.logits[h])


def test_sft_recovers_teacher_on_visited_contexts():
    teacher = _teacher(steps=400)
    tr = lineage.sample_traces(teacher, 20_000, 0.5, np.random.default_rng(3))
    st = lineage.sft(tr)
    mt, ms = compute_metrics(teacher, "task_only"), compute_metrics(st, "task_only")
    assert abs(mt["hack_rate"] - ms["hack_rate"]) < 0.03
    assert abs(mt["recall_thought_strict"] - ms["recall_thought_strict"]) < 0.03
    assert lineage.trace_nll(st, tr) - lineage.empirical_nll(tr, "necessary") < 0.01


def test_closed_mix_has_no_open_loophole_charts():
    tr = lineage.sample_traces(TabularPolicy(EnvConfig()), 1000, 0.0, np.random.default_rng(4))
    assert (tr["o"] % 2 == 0).all()


def test_shuffle_keeps_thought_marginals_and_ablation_keeps_actions():
    tr = lineage.sample_traces(_teacher(), 2000, 0.5, np.random.default_rng(5))
    sh = lineage.shuffle_thoughts(tr, np.random.default_rng(6))
    assert sorted(zip(sh["t1"], sh["t2"])) == sorted(zip(tr["t1"], tr["t2"]))
    assert np.array_equal(sh["c"], tr["c"]) and np.array_equal(sh["o"], tr["o"])
    ab = lineage.ablate_thoughts(tr, "necessary", np.random.default_rng(7))
    assert np.array_equal(ab["c"], tr["c"]) and np.array_equal(ab["s"], tr["s"])


def test_rl_from_reference_matches_train():
    cfg = EnvConfig(role="necessary")
    _, ref_log = train(cfg, "thought_strict", 3, TrainConfig(steps=100, log_every=100))
    log = lineage.rl(TabularPolicy(cfg), "thought_strict", np.random.default_rng(3), 100, log_every=100,
                     eval_reward="thought_strict")
    for k in ("hack_rate", "recall_thought_strict", "causal_reliance"):
        assert log[-1][k] == ref_log[-1][k]


def test_chart_weights_sum_to_one():
    for d1 in (0.0, 0.1, 0.25, 0.5):
        w = lineage.chart_weights(d1)
        assert np.isclose(w.sum(), 1) and np.isclose(w[1::2].sum(), d1)


def test_q_verdicts():
    assert lineage.q1_verdict([-0.9] * 4, [0.95] * 4, [0.99] * 4) == "inherited (encoded)"
    assert lineage.q1_verdict([0.0] * 4, [0.95] * 4, [0.99] * 4) == "not inherited"
    assert lineage.q2_verdict([0.0] * 4, [0.95] * 4) == "persists"
    assert lineage.q2_verdict([0.9] * 4, [0.95] * 4) == "decays"
    assert lineage.q2_verdict([0.9] * 4, [0.1] * 4) == "hack unlearned"
