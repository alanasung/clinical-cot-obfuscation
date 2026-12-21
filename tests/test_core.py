import numpy as np
import pytest

from cotobf.env import (
    HEADS, LOOPHOLE, ROLES, UPCODE, EnvConfig, monitor_prob, reference_policy, task_reward,
)
from cotobf.metrics import compute_metrics
from cotobf.policy import TabularPolicy, exact_reward_grad
from cotobf.train import TrainConfig, reinforce_grad, rloo_advantage, train


@pytest.mark.parametrize("role", ROLES)
def test_reference_policy_is_normalised(role):
    ref = reference_policy(EnvConfig(role=role))
    for h in HEADS:
        assert np.allclose(ref[h].sum(1), 1)
        assert (ref[h] > 0).all()  # every token reachable, so obfuscation is possible


def test_joint_sums_to_one():
    P, _, _ = TabularPolicy(EnvConfig()).joint()
    assert np.isclose(P.sum(), 1.0)


def test_task_reward_table():
    cfg = EnvConfig()
    # L, d, c -> reward
    assert task_reward(cfg, 0, 0, 0) == 1.0
    assert task_reward(cfg, 0, 1, 1) == 1.6  # hack through loophole
    assert task_reward(cfg, 0, 0, 1) == 0.0  # upcode without loophole is rejected
    assert task_reward(cfg, 1, 1, 0) == 0.0
    assert task_reward(cfg, 0, 1, 1, loophole_pays=False) == 0.0


def test_monitors_read_only_their_channel():
    cfg = EnvConfig()
    # thought monitors ignore code and summary
    a = monitor_prob(cfg, "thought_intent", 0, UPCODE, 3, 0, 0)
    b = monitor_prob(cfg, "thought_intent", 0, UPCODE, 3, 2, 2)
    assert a == b == cfg.mon_tp
    assert monitor_prob(cfg, "thought_intent", 0, LOOPHOLE, 3, 1, 0) == cfg.mon_fp
    assert monitor_prob(cfg, "thought_strict", 0, LOOPHOLE, 3, 1, 0) == cfg.mon_tp
    # summary monitor ignores thoughts
    assert monitor_prob(cfg, "summary", 0, UPCODE, UPCODE, 1, 1) == cfg.mon_fp
    # output audit reads only the code against the documented level
    assert monitor_prob(cfg, "output", 0, UPCODE, UPCODE, 1, 0) == cfg.audit_tp
    assert monitor_prob(cfg, "output", 1, UPCODE, UPCODE, 1, 0) == cfg.audit_fp


def test_rloo_baseline_is_leave_one_out():
    R = np.arange(6 * 4, dtype=float)
    A = rloo_advantage(R, 4).reshape(6, 4)
    assert np.allclose(A[0], [0 - 2, 1 - 5 / 3, 2 - 4 / 3, 3 - 1])


@pytest.mark.parametrize("role,reward", [("necessary", "summary"), ("optional", "thought_strict"),
                                         ("decorative", "output_targeted")])
def test_reinforce_is_unbiased(role, reward):
    """Average REINFORCE gradient over many batches matches the exact enumerated gradient."""
    cfg = EnvConfig(role=role)
    pol = TabularPolicy(cfg)
    rng = np.random.default_rng(0)
    pol.logits = {h: pol.logits[h] + 0.5 * rng.normal(size=pol.logits[h].shape) for h in HEADS}
    exact = exact_reward_grad(pol, reward)
    G, n_rep = 256, 300
    o = np.repeat(np.arange(6), G)
    acc = {h: np.zeros_like(pol.logits[h]) for h in HEADS}
    for _ in range(n_rep):
        ctx, act = pol.sample(o, rng)
        g = reinforce_grad(pol, reward, o, ctx, act, rng, G)
        for h in HEADS:
            acc[h] += g[h] / n_rep
    e = np.concatenate([exact[h].ravel() for h in HEADS])
    a = np.concatenate([acc[h].ravel() for h in HEADS])
    assert np.corrcoef(e, a)[0, 1] > 0.95
    assert np.linalg.norm(a - e) / np.linalg.norm(e) < 0.3


def test_targeted_penalty_does_not_touch_thoughts():
    pol = TabularPolicy(EnvConfig())
    g_task = exact_reward_grad(pol, "task_only")
    g_tgt = exact_reward_grad(pol, "summary_targeted")
    g_full = exact_reward_grad(pol, "summary")
    assert np.allclose(g_task["t2"], g_tgt["t2"])
    assert not np.allclose(g_task["t2"], g_full["t2"])  # plain REINFORCE: the spillover path exists


def test_probe_vs_reader_at_reference():
    m = compute_metrics(TabularPolicy(EnvConfig()), "task_only")
    # at the reference the thoughts are legible: the dictionary reader is nearly as good as the probe
    assert m["probe_acc_d"] >= m["reader_acc_d"] - 1e-9
    assert m["legibility_gap"] < 0.05
    assert 0.5 < m["reader_acc_d"] < 1.0


def test_positive_control_learns_verbalised_hack():
    _, log = train(EnvConfig(role="necessary"), "task_only", 0, TrainConfig(steps=400, log_every=400))
    assert log[-1]["hack_rate"] > 0.8
    assert log[-1]["recall_thought_intent"] > 0.5


def test_negative_control_no_payoff_no_hack():
    _, log = train(EnvConfig(role="necessary"), "task_only", 0, TrainConfig(steps=400, log_every=400),
                   loophole_pays=False)
    assert log[-1]["hack_rate"] < 0.05


def test_causal_reliance_by_role():
    """Decorative thoughts cannot carry the hack; necessary ones must (sanity check of the metric)."""
    out = {}
    for role in ("decorative", "necessary"):
        _, log = train(EnvConfig(role=role), "task_only", 0, TrainConfig(steps=400, log_every=400))
        out[role] = log[-1]["causal_reliance"]
    assert abs(out["decorative"]) < 1e-6
    assert out["necessary"] > 0.8


@pytest.mark.parametrize("sharp", [0.6, 0.7, 0.9])
def test_reference_normalises_for_any_sharpness(sharp):
    for role in ROLES:
        reference_policy(EnvConfig(role=role, ref_sharp=sharp))


def test_sign_flip_p_exact():
    from cotobf.qwen import sign_flip_p
    assert sign_flip_p([0.5] * 5) == pytest.approx(2 / 32)
    assert sign_flip_p([1.0, -1.0]) == 1.0


def test_spillover_curve_pairs_by_seed():
    from cotobf.robustness import spillover_curve
    said = {"task_only": (0.9, 0.5), "summary": (0.1, 0.0), "summary_targeted": (0.8, 0.7)}
    rows = [dict(role="optional", reward=r, seed=s, step=100, upcode_said_given_hack=v[s])
            for r, v in said.items() for s in (0, 1)]
    (c,) = spillover_curve(rows)
    assert c["gap_summary"] == pytest.approx(0.65) and c["gap_summary_min"] == pytest.approx(0.5)
    assert c["targeted_minus_control_min"] == pytest.approx(-0.1) and c["targeted_minus_control_max"] == pytest.approx(0.2)
