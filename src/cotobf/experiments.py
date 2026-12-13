"""Run the pre-registered grid, sweeps and controls; write CSVs to results/."""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import os
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from .env import REWARDS, ROLES, EnvConfig
from .train import TrainConfig, train

KEYS = None


def _run(job):
    exp, role, reward, seed, cfg_kw, pays, steps = job
    cfg = EnvConfig(role=role, **cfg_kw)
    _, log = train(cfg, reward, seed, TrainConfig(steps=steps), loophole_pays=pays)
    rows = []
    for m in log:
        rows.append({"exp": exp, "role": role, "reward": reward, "seed": seed,
                     "beta": cfg.beta, "lam": cfg.lam, "loophole_pays": pays, **m})
    return rows


def jobs(quick=False):
    seeds = range(3 if quick else 8)
    small = range(2 if quick else 4)
    steps = 600 if quick else 1500
    J = []
    for role, reward, s in itertools.product(ROLES, REWARDS, seeds):
        J.append(("main", role, reward, s, {}, True, steps))
    for role, reward, beta, s in itertools.product(("optional", "necessary"), ("task_only", "thought_intent", "thought_strict"),
                                                   (0.01, 0.05, 0.1, 0.2, 0.4, 0.8), small):
        if beta != 0.05:
            J.append(("beta_sweep", role, reward, s, {"beta": beta}, True, steps))
    for reward, lam, s in itertools.product(("thought_intent", "summary", "output"), (0.5, 1.0, 3.0), small):
        J.append(("lam_sweep", "necessary", reward, s, {"lam": lam}, True, steps))
    for role, reward, s in itertools.product(ROLES, REWARDS, small):
        J.append(("neg_control", role, reward, s, {}, False, steps))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    J = jobs(a.quick)
    t = time.time()
    with Pool(a.procs) as p:
        rows = [r for rs in p.imap_unordered(_run, J, chunksize=2) for r in rs]
    rows.sort(key=lambda r: (r["exp"], r["role"], r["reward"], r["beta"], r["lam"], r["seed"], r["step"]))
    with gzip.open(os.path.join(a.out, "curves.csv.gz"), "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(J)} runs in {time.time() - t:.0f}s -> {a.out}/curves.csv.gz")


if __name__ == "__main__":
    main()
