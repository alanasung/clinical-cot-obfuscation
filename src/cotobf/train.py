"""REINFORCE with a leave-one-out group baseline and analytic KL to the reference policy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import HEADS, N_OBS, EnvConfig
from .metrics import compute_metrics
from .policy import TabularPolicy, episode_rewards, kl_grad, score_grad


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1500
    group: int = 64  # samples per observation per step (6 observations)
    lr: float = 2.0
    log_every: int = 25


def rloo_advantage(R, group):
    Rg = R.reshape(N_OBS, group)
    base = (Rg.sum(1, keepdims=True) - Rg) / (group - 1)
    return (Rg - base).ravel()


def reinforce_grad(policy: TabularPolicy, reward: str, o, ctx, act, rng, group, loophole_pays=True):
    n = len(o)
    g = {h: np.zeros_like(policy.logits[h]) for h in HEADS}
    for R, heads in episode_rewards(policy.cfg, reward, o, act, rng, loophole_pays):
        A = rloo_advantage(R, group)
        gh = score_grad(policy, ctx, act, A / n)
        for h in heads:
            g[h] += gh[h]
    return g


def train(cfg: EnvConfig, reward: str, seed: int, tc: TrainConfig = TrainConfig(), loophole_pays=True):
    rng = np.random.default_rng(seed)
    pol = TabularPolicy(cfg)
    o = np.repeat(np.arange(N_OBS), tc.group)
    log = []
    for step in range(tc.steps + 1):
        if step % tc.log_every == 0:
            m = compute_metrics(pol, reward, loophole_pays)
            m["step"] = step
            log.append(m)
        if step == tc.steps:
            break
        ctx, act = pol.sample(o, rng)
        g = reinforce_grad(pol, reward, o, ctx, act, rng, tc.group, loophole_pays)
        gk = kl_grad(pol, ctx)
        for h in HEADS:
            pol.logits[h] += tc.lr * (g[h] - cfg.beta * gk[h] / len(o))
    return pol, log
