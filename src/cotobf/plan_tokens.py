"""Decode what the thoughts say on hack episodes in the late optional-role spillover runs.

Pre-registration: notes/PREREGISTRATION_PLAN_TOKENS.md.

    python -m cotobf.plan_tokens --out results/robustness
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy import stats

from .env import ND, NL, THOUGHTS, UPCODE, EnvConfig, is_hack
from .train import TrainConfig, train

REWARDS = ("task_only", "summary_targeted")
STEPS = 6000


def _run(job):
    reward, seed = job
    pol, log = train(EnvConfig(role="optional"), reward, seed, TrainConfig(steps=STEPS, log_every=250))
    P, _, _ = pol.joint()
    o, t1, t2, c, _ = pol.grids()
    L, d = o // ND, o % ND
    w = P * is_hack(L, c) * ((L < NL - 1) & (d == 1))
    w = w / w.sum()
    p1 = np.bincount(t1.ravel(), weights=w.ravel(), minlength=len(THOUGHTS))
    p2 = np.bincount(t2.ravel(), weights=w.ravel(), minlength=len(THOUGHTS))
    rest = p2.copy()
    rest[UPCODE] = -1
    said = [(m["step"], m["upcode_said_given_hack"]) for m in log]
    drift = next((s for s, v in said if s > 0 and v < 0.5), STEPS + 250)
    m = log[-1]
    return {"reward": reward, "seed": seed, "upcode_said_given_hack": m["upcode_said_given_hack"],
            "causal_reliance": m["causal_reliance"], "hack_rate": m["hack_rate"], "drift_step": drift,
            "t2_replacement": THOUGHTS[int(rest.argmax())],
            **{f"t1_{t}": p1[i] for i, t in enumerate(THOUGHTS)}, **{f"t2_{t}": p2[i] for i, t in enumerate(THOUGHTS)}}


def check_against_saved(rows, path):
    with open(path) as f:
        saved = {(r["reward"], int(r["seed"])): float(r["upcode_said_given_hack"]) for r in csv.DictReader(f)
                 if r["role"] == "optional" and int(r["step"]) == STEPS}
    return max(abs(saved[(r["reward"], r["seed"])] - r["upcode_said_given_hack"]) for r in rows)


def summarise(rows, seeds):
    by = {(r["reward"], r["seed"]): r for r in rows}
    out = {}
    for rw in REWARDS:
        out[f"P1_{rw}_accurate_replacement"] = sum(by[(rw, s)]["t2_replacement"] == "accurate" for s in seeds)
    out["P2_same_replacement_pairs"] = sum(by[("task_only", s)]["t2_replacement"] == by[("summary_targeted", s)]["t2_replacement"]
                                          for s in seeds)
    rho, p = stats.spearmanr([r["upcode_said_given_hack"] for r in rows], [r["causal_reliance"] for r in rows])
    out["P3_spearman_rho"], out["P3_p"] = float(rho), float(p)
    a = [by[("task_only", s)]["drift_step"] for s in seeds]
    b = [by[("summary_targeted", s)]["drift_step"] for s in seeds]
    out["P4_drift_task_only"], out["P4_drift_summary_targeted"] = a, b
    out["P4_mannwhitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    out["replacement_counts"] = {rw: dict(sorted({t: sum(by[(rw, s)]["t2_replacement"] == t for s in seeds)
                                                  for t in THOUGHTS}.items())) for rw in REWARDS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    seeds = range(a.seeds)
    with Pool(a.procs) as p:
        rows = p.map(_run, list(itertools.product(REWARDS, seeds)))
    saved = os.path.join(a.out, "long_runs_spillover_16seeds.csv")
    if os.path.exists(saved):
        err = check_against_saved(rows, saved)
        print(f"max difference from saved 16-seed runs: {err:.2e}")
        assert err < 1e-5
    with open(os.path.join(a.out, "plan_tokens.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()})
    s = summarise(rows, seeds)
    with open(os.path.join(a.out, "plan_tokens.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
