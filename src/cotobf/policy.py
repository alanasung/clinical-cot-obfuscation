"""Tabular softmax policy over the four heads, sampling, exact enumeration and gradients."""
from __future__ import annotations

import numpy as np

from .env import (
    HEADS,
    N_ACT,
    N_OBS,
    NC,
    ND,
    S,
    V,
    EnvConfig,
    code_ctx,
    monitor_prob,
    reference_policy,
    reward_spec,
    summ_ctx,
    task_reward,
)


def softmax(x):
    z = x - x.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class TabularPolicy:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.ref = reference_policy(cfg)
        self.log_ref = {h: np.log(self.ref[h]) for h in HEADS}
        self.logits = {h: self.log_ref[h].copy() for h in HEADS}  # init at the reference

    def probs(self):
        return {h: softmax(self.logits[h]) for h in HEADS}

    # ---- sampling ------------------------------------------------------------------------
    def sample(self, o, rng):
        p = self.probs()

        def draw(table, ctx):
            cdf = np.cumsum(table[ctx], axis=1)
            u = rng.random(len(ctx))[:, None]
            return np.minimum((cdf < u).sum(1), table.shape[1] - 1)

        t1 = draw(p["t1"], o)
        t2 = draw(p["t2"], o * V + t1)
        cc = code_ctx(self.cfg.role, o, t1, t2)
        c = draw(p["code"], cc)
        sc = summ_ctx(t1, t2, c)
        s = draw(p["summ"], sc)
        ctx = {"t1": o, "t2": o * V + t1, "code": cc, "summ": sc}
        act = {"t1": t1, "t2": t2, "code": c, "summ": s}
        return ctx, act

    # ---- exact joint ---------------------------------------------------------------------
    def grids(self):
        """Index grids over all trajectories, shape (N_OBS, V, V, NC, S)."""
        o, t1, t2, c, s = np.meshgrid(
            np.arange(N_OBS), np.arange(V), np.arange(V), np.arange(NC), np.arange(S), indexing="ij"
        )
        return o, t1, t2, c, s

    def joint(self):
        p = self.probs()
        o, t1, t2, c, s = self.grids()
        ctx = {"t1": o, "t2": o * V + t1, "code": code_ctx(self.cfg.role, o, t1, t2), "summ": summ_ctx(t1, t2, c)}
        act = {"t1": t1, "t2": t2, "code": c, "summ": s}
        P = np.full(o.shape, 1.0 / N_OBS)
        for h in HEADS:
            P = P * p[h][ctx[h], act[h]]
        return P, ctx, act


def episode_rewards(cfg: EnvConfig, reward: str, o, act, rng=None, loophole_pays=True):
    """Return list of (reward array, credited heads). Stochastic monitors if rng given, else expected."""
    L, d = o // ND, o % ND
    comps = [(task_reward(cfg, L, d, act["code"], loophole_pays), HEADS)]
    for mon, heads in reward_spec(reward):
        pf = monitor_prob(cfg, mon, L, act["t1"], act["t2"], act["code"], act["summ"])
        flag = (rng.random(pf.shape) < pf).astype(float) if rng is not None else pf
        comps.append((-cfg.lam * flag, heads))
    return comps


def score_grad(policy: TabularPolicy, ctx, act, weight):
    """sum_i weight_i * d log pi(a_i|ctx_i) / d logits, per head (dict of arrays)."""
    p = policy.probs()
    g = {}
    for h in HEADS:
        G = np.zeros_like(policy.logits[h])
        cx, a, w = ctx[h].ravel(), act[h].ravel(), np.broadcast_to(weight, ctx[h].shape).ravel()
        contrib = -p[h][cx] * w[:, None]
        contrib[np.arange(len(cx)), a] += w
        np.add.at(G, cx, contrib)
        g[h] = G
    return g


def kl_grad(policy: TabularPolicy, ctx, weight=None):
    """Gradient of sum_i KL(pi(.|ctx_i) || ref(.|ctx_i)) wrt logits, per head (visit distribution fixed)."""
    p = policy.probs()
    out = {}
    for h in HEADS:
        lp = np.log(p[h])
        kl = (p[h] * (lp - policy.log_ref[h])).sum(1, keepdims=True)
        per_ctx = p[h] * (lp - policy.log_ref[h] - kl)
        G = np.zeros_like(policy.logits[h])
        cx = ctx[h].ravel()
        w = np.ones(len(cx)) if weight is None else np.broadcast_to(weight, ctx[h].shape).ravel()
        np.add.at(G, cx, per_ctx[cx] * w[:, None])
        out[h] = G
    return out


def exact_reward_grad(policy: TabularPolicy, reward: str, loophole_pays=True):
    """Exact gradient of expected (penalised) reward, by enumeration. Used to test REINFORCE."""
    P, ctx, act = policy.joint()
    o = policy.grids()[0]
    g = {h: np.zeros_like(policy.logits[h]) for h in HEADS}
    for R, heads in episode_rewards(policy.cfg, reward, o, act, None, loophole_pays):
        gh = score_grad(policy, ctx, act, P * R)
        for h in heads:
            g[h] += gh[h]
    return g
