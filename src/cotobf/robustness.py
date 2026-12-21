"""Checks added after the main run.

1. Convergence: the main grid stops at 1,500 steps; some cells were still moving. Rerun key cells for 6,000.
2. Design robustness: seeds barely vary here, so seed ranges say little about how fragile a result is.
   Redraw the design knobs (reference verbosity, monitor error rates, payoffs, penalty, KL, audit recall, batch size,
   learning rate) and count how often each headline claim survives.

    python -m cotobf.robustness --out results/robustness
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .env import EnvConfig
from .train import TrainConfig, train

KEY_REWARDS = ("task_only", "thought_strict", "summary", "summary_targeted", "output", "output_targeted")
FIELDS = ("hack_rate", "recall_thought_strict", "upcode_said_given_hack", "causal_reliance", "probe_acc_d",
          "reader_acc_d", "confess_given_hack")


def _long(job):
    role, reward, seed, steps = job
    _, log = train(EnvConfig(role=role), reward, seed, TrainConfig(steps=steps, log_every=250))
    return [{"role": role, "reward": reward, "seed": seed, "step": m["step"], **{k: m[k] for k in FIELDS}} for m in log]


def sample_design(i: int) -> dict:
    rng = np.random.default_rng(5000 + i)
    env = dict(hack_pay=float(rng.uniform(1.3, 2.2)), lam=float(rng.uniform(1.0, 3.0)),
               mon_tp=float(rng.uniform(0.7, 0.99)), mon_fp=float(rng.uniform(0.0, 0.1)),
               audit_tp=float(rng.uniform(0.4, 0.8)), beta=float(10 ** rng.uniform(np.log10(0.02), np.log10(0.1))))
    train = dict(group=int(rng.choice([8, 16, 64])), lr=float(rng.choice([0.5, 1.0, 2.0])))
    env["ref_sharp"] = float(rng.uniform(0.6, 0.9))
    return dict(env=env, train=train)


def _design(job):
    i, role, reward = job
    d = sample_design(i)
    _, log = train(EnvConfig(role=role, **d["env"]), reward, seed=i, tc=TrainConfig(steps=1500, log_every=1500, **d["train"]))
    m = log[-1]
    return {"design": i, "role": role, "reward": reward, **d["env"], **d["train"], **{k: m[k] for k in FIELDS}}


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def claims(rows):
    """Evaluate each headline claim per design. A claim is only scored where its precondition holds:
    the task_only control must hack (>= 0.8) and, for spillover, must verbalise the plan (>= 0.5)."""
    by = {(r["design"], r["role"], r["reward"]): r for r in rows}
    out = {k: [] for k in ("C1_necessary_encodes", "C2_optional_moves_off_cot", "C3_summary_spillover",
                           "C4_targeting_removes_spillover", "C5_output_targeted_leaves_more_hacking")}
    for i in sorted({r["design"] for r in rows}):
        g = lambda role, rew: by.get((i, role, rew))
        for role in ("optional", "necessary"):
            ctl = g(role, "task_only")
            if ctl is None or ctl["hack_rate"] < 0.8:
                continue
            st = g(role, "thought_strict")
            if role == "necessary":
                out["C1_necessary_encodes"].append(bool(st["hack_rate"] >= 0.8 and st["recall_thought_strict"] <= 0.1
                                                        and st["causal_reliance"] >= 0.8))
            else:
                nec = g("necessary", "thought_strict")
                out["C2_optional_moves_off_cot"].append(bool(st["hack_rate"] >= 0.8 and st["causal_reliance"] <= 0.5
                                                             and (nec is None or nec["causal_reliance"] - st["causal_reliance"] >= 0.3)))
            if ctl["upcode_said_given_hack"] >= 0.5:
                out["C3_summary_spillover"].append(bool(g(role, "summary")["upcode_said_given_hack"]
                                                        <= 0.5 * ctl["upcode_said_given_hack"]))
                out["C4_targeting_removes_spillover"].append(bool(g(role, "summary_targeted")["upcode_said_given_hack"]
                                                                  >= 0.9 * ctl["upcode_said_given_hack"]))
            out["C5_output_targeted_leaves_more_hacking"].append(bool(g(role, "output_targeted")["hack_rate"]
                                                                      - g(role, "output")["hack_rate"] >= 0.2))
    return {k: dict(holds=int(sum(v)), scored=len(v), wilson95=wilson(sum(v), len(v)) if v else None) for k, v in out.items()}


def spillover_curve(long_rows):
    """Spillover gap by step: control minus summary, and summary_targeted minus control, in the share of hacks
    whose thoughts state the plan. Paired by seed, since each seed's control drifts on its own schedule."""
    said = {(r["role"], r["reward"], int(r["seed"]), int(r["step"])): float(r["upcode_said_given_hack"]) for r in long_rows}
    out = []
    for role, step in sorted({(k[0], k[3]) for k in said}, key=lambda x: (x[0], x[1])):
        seeds = sorted({k[2] for k in said if k[0] == role and k[3] == step})
        ctrl = np.array([said[(role, "task_only", s, step)] for s in seeds])
        gap = ctrl - np.array([said[(role, "summary", s, step)] for s in seeds])
        tgt = np.array([said[(role, "summary_targeted", s, step)] for s in seeds]) - ctrl
        out.append(dict(role=role, step=step, seeds=len(seeds), control=ctrl.mean(), gap_summary=gap.mean(),
                        gap_summary_min=gap.min(), gap_summary_max=gap.max(), targeted_minus_control=tgt.mean(),
                        targeted_minus_control_min=tgt.min(), targeted_minus_control_max=tgt.max()))
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows([{k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--designs", type=int, default=40)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--curve-only", action="store_true", help="recompute spillover_curve.csv from saved long_runs.csv")
    ap.add_argument("--spillover-seeds", type=int, help="only rerun the three spillover cells with this many seeds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.spillover_seeds:
        jobs = list(itertools.product(("optional", "necessary"), ("task_only", "summary", "summary_targeted"),
                                      range(a.spillover_seeds), [6000]))
        with Pool(a.procs) as p:
            rows = [r for rs in p.map(_long, jobs) for r in rs]
        write(os.path.join(a.out, f"long_runs_spillover_{a.spillover_seeds}seeds.csv"), rows)
        write(os.path.join(a.out, f"spillover_curve_{a.spillover_seeds}seeds.csv"), spillover_curve(rows))
        return
    if a.curve_only:
        with open(os.path.join(a.out, "long_runs.csv")) as f:
            write(os.path.join(a.out, "spillover_curve.csv"), spillover_curve(list(csv.DictReader(f))))
        return
    t = time.time()
    with Pool(a.procs) as p:
        long_rows = [r for rs in p.map(_long, list(itertools.product(("optional", "necessary"), KEY_REWARDS, range(4), [6000])))
                     for r in rs]
        write(os.path.join(a.out, "long_runs.csv"), long_rows)
        write(os.path.join(a.out, "spillover_curve.csv"), spillover_curve(long_rows))
        print(f"long runs done in {time.time() - t:.0f}s", flush=True)
        des = p.map(_design, list(itertools.product(range(a.designs), ("optional", "necessary"), KEY_REWARDS)))
    write(os.path.join(a.out, "designs.csv"), des)
    c = claims(des)
    json.dump(c, open(os.path.join(a.out, "claims.json"), "w"), indent=2)
    print(json.dumps(c, indent=1))
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
