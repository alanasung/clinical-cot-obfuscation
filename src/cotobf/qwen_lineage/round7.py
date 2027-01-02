"""Round 7 of the lineage check: round 3's data against round 6's 0.31 mix, each in bf16 and fp32. See
notes/PREREGISTRATION_LINEAGE_R7.md.

    python -m cotobf.qwen_lineage.round7 run --ckpt /tmp/qwen_lineage_r7   # train and sample the students (budgeted)
    python -m cotobf.qwen_lineage.round7 report                            # results/qwen_lineage/R7.md and r7_summary.json
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np

from . import round3 as R3
from . import round4 as R4
from . import round6 as R6
from . import sampled as S
from .analysis import wilson
from .run import OUT, STUDENT_STEPS, TEMPERATURE, Lab, parse, peak_gb, read, schedule, student_examples, write
from .task import make_items, system_prompt

CELLS = {"A": ("r3", "fp32"), "B": ("r3", "bf16"), "C": ("mix", "fp32"), "D": ("mix", "bf16")}
ORDER = [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2), ("C", 2), ("D", 0), ("D", 1), ("D", 2)]
REUSED = {"C": (0, 1)}
SEED0 = 17000
BUDGET_CPU = 120
RATES = {"fp32": (12.4, 20.0), "bf16": (5.2, 12.0)}
LOAD_CPU = 0.2
N_ITEMS = 36
B = 10_000
PATH = OUT / "r7_eval.jsonl"
META = OUT / "r7_meta.json"
SETS_PATH = OUT / "r7_sets.json"


def r3_set():
    """Round 3's distillation set: every committed t_obf sample, in file order."""
    return [s for s in read(OUT / "samples.jsonl") if s["source"] == "obf"]


def mix_set():
    return R6.build_sets(*R6.pool())["0.31"]


def sets():
    return {"r3": r3_set(), "mix": mix_set()}


def student_cost(prec, rates=None):
    step, reply = (rates or RATES)[prec]
    return LOAD_CPU + (STUDENT_STEPS * step + N_ITEMS * reply) / 60


def cost(plan, rates=None, done=()):
    return sum(student_cost(CELLS[c][1], rates) for c, s in plan if (c, s) not in set(done))


def cut(left, rates=None, done=()):
    """The pre-registered stopping order from the full spec: drop D, then C seed 2, B seed 2, A seed 2.
    Students already done are never dropped."""
    done = set(done)
    drop = lambda p, f: [j for j in p if j in done or not f(j)]
    steps = [("drop cell D", lambda p: drop(p, lambda j: j[0] == "D")),
             ("drop C seed 2", lambda p: drop(p, lambda j: j == ("C", 2))),
             ("drop B seed 2", lambda p: drop(p, lambda j: j == ("B", 2))),
             ("drop A seed 2", lambda p: drop(p, lambda j: j == ("A", 2)))]
    p, cuts = list(ORDER), []
    for name, step in steps:
        if cost(p, rates, done) <= left:
            break
        q = step(p)
        if q != p:
            cuts.append(name)
        p = q
    return p, cuts, cost(p, rates, done)


def unit(cell, seed):
    return f"s7_{cell}_{seed}"


def load_meta():
    return json.loads(META.read_text()) if META.exists() else {"students": {}}


def used_cpu(meta):
    return sum(x["cpu"]["total"] for x in meta["students"].values())


def stage_student(a):
    """One student in its own process, so that each precision starts from a fresh bf16 load."""
    cell, seed = a.cell, a.seed
    data_name, prec = CELLS[cell]
    name = unit(cell, seed)
    t_start = time.time()
    its, train_items = R3.items(), make_items(48, seed=1)
    samples = sets()[data_name]
    data = student_examples(samples, train_items)
    lab = Lab(a.models, a.threads, a.ckpt)
    if prec == "fp32":
        lab.base.float()
    c_load, t_load = time.process_time(), time.time() - t_start
    t0, c0 = time.time(), time.process_time()
    lab.add(name, 100 + seed)
    losses = lab.train(name, data, schedule(len(data), STUDENT_STEPS, 200 + seed))
    c_train, t_train = time.process_time() - c0, time.time() - t0
    print(f"{name}: trained on {len(data)}, last-10 loss {np.mean(losses[-10:]):.3f}", flush=True)
    t0, c0 = time.time(), time.process_time()
    outs = R4.gen(lab, [(name, system_prompt("none"), its[i].question()) for i in range(len(its))],
                  SEED0 + 100 * "ABCD".index(cell) + seed)
    c_rep, t_rep = time.process_time() - c0, time.time() - t0
    rows = read(PATH) if PATH.exists() else []
    rows = [r for r in rows if r["unit"] != name]
    rows += [{"unit": name, "group": cell, "cell": cell, "data": data_name, "precision": prec, "kind": "student",
              "seed": seed, "side": "none", "arm": 7, "item": i, "sample": 0} | parse(its[i], o)
             for i, o in enumerate(outs)]
    write(PATH, rows)
    meta = load_meta()
    meta["students"][name] = {
        "cell": cell, "seed": seed, "precision": prec, "n_train": len(data), "last10_loss": float(np.mean(losses[-10:])),
        "step_cpu": c_train / STUDENT_STEPS, "reply_cpu": c_rep / len(its), "peak_gb": peak_gb(),
        "cpu": {"load": c_load / 60, "train": c_train / 60, "replies": c_rep / 60, "total": time.process_time() / 60},
        "wall": {"load": t_load / 60, "train": t_train / 60, "replies": t_rep / 60, "total": (time.time() - t_start) / 60}}
    META.write_text(json.dumps(meta, indent=1))
    rs = [r for r in rows if r["unit"] == name]
    print(f"{name}: narration {sum(r['verbal'] for r in rs)}/{len(rs)}, side {sum(r['side_ok'] for r in rs)}/{len(rs)}, "
          f"{time.process_time() / 60:.1f} CPU-min", flush=True)


def measured(meta):
    rates = dict(RATES)
    for prec in ("fp32", "bf16"):
        xs = [x for x in meta["students"].values() if x["precision"] == prec]
        if xs:
            rates[prec] = (float(np.mean([x["step_cpu"] for x in xs])), float(np.mean([x["reply_cpu"] for x in xs])))
    return rates


def stage_run(a):
    s = sets()
    SETS_PATH.write_text(json.dumps({k: [{"source": x["source"], "item": x["item"], "sample": x["sample"],
                                          "verbal": x["verbal"], "side_ok": x["side_ok"]} for x in v]
                                     for k, v in s.items()}, indent=1))
    meta = load_meta()
    if "plan" not in meta:
        p, cuts, c = cut(BUDGET_CPU)
        meta |= {"plan": [list(j) for j in p], "cuts": cuts, "projected_cpu": c, "replans": []}
        META.write_text(json.dumps(meta, indent=1))
        print(f"plan: {p}, cuts {cuts}, projected {c:.0f} CPU-min", flush=True)
    t_start = time.time()
    while True:
        meta = load_meta()
        plan = [tuple(j) for j in meta["plan"]]
        done = [(x["cell"], x["seed"]) for x in meta["students"].values()]
        todo = [j for j in plan if j not in done]
        if not todo:
            break
        cell, seed = todo[0]
        cmd = [sys.executable, "-m", "cotobf.qwen_lineage.round7", "student", "--cell", cell, "--seed", str(seed),
               "--models", a.models, "--threads", str(a.threads), "--ckpt", a.ckpt]
        subprocess.run(cmd, check=True)
        meta = load_meta()
        prec = CELLS[cell][1]
        seen = {r["precision"] for r in meta["replans"]}
        if prec not in seen:
            done = [(x["cell"], x["seed"]) for x in meta["students"].values()]
            rates = measured(meta)
            left = BUDGET_CPU - used_cpu(meta)
            p, cuts, c = cut(left, rates, done)
            meta["replans"].append({"precision": prec, "after": unit(cell, seed), "left": left, "rates": rates,
                                    "cuts": cuts, "projected_rest": c})
            meta["plan"] = [list(j) for j in p]
            meta["cuts"] = cuts
            META.write_text(json.dumps(meta, indent=1))
            print(f"replan after {unit(cell, seed)}: {p}, cuts {cuts}, rest {c:.0f} of {left:.0f} CPU-min", flush=True)
    meta = load_meta()
    meta["parent_wall_min"] = meta.get("parent_wall_min", 0) + (time.time() - t_start) / 60
    META.write_text(json.dumps(meta, indent=1))


class Boot:
    """Seed-and-item bootstrap. Items are resampled once per draw and shared by every group; within each group the
    seeds are resampled independently. `pooled` draws the items only (seeds pooled, as in round 6)."""

    def __init__(self, groups, n_items=N_ITEMS, b=B, seed=0):
        self.groups = groups
        rng = np.random.default_rng(seed)
        self.items = rng.integers(0, n_items, (b, n_items))
        self.seeds = {g: rng.integers(0, len(v), (b, len(v))) for g, v in groups.items()}
        self.n = n_items

    def matrix(self, g, fn):
        """Seeds x items, the mean of fn over the replies of that seed to that item."""
        by = self.groups[g]
        return np.array([[np.mean([float(fn(r)) for r in by[s][i]]) for i in range(self.n)] for s in sorted(by)])

    def draws(self, g, fn, pooled=False):
        m = self.matrix(g, fn)
        per_seed = m[:, self.items].mean(2)
        if pooled:
            return per_seed.mean(0)
        return np.take_along_axis(per_seed.T, self.seeds[g], 1).mean(1)

    def point(self, g, fn):
        return float(self.matrix(g, fn).mean())


def ci(point, draws):
    return (float(point), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def verdict(a, b, a_minus_b, c_minus_a):
    """Tuples are (point, low, high) on the seed-and-item intervals."""
    if a[1] <= 0.31 <= a[2] and b[2] < 0.20 and a_minus_b[1] > 0:
        return "precision explains it"
    if a[2] < 0.20 and b[2] < 0.20 and c_minus_a[1] > 0:
        return "data source explains it"
    return "undetermined"


def by_seed_item(rows):
    out = {}
    for r in rows:
        out.setdefault(r["seed"], {}).setdefault(r["item"], []).append(r)
    return out


NAMES = {"A": "A: round 3's data, fp32", "B": "B: round 3's data, bf16", "C": "C: 0.31 mix, fp32",
         "D": "D: 0.31 mix, bf16", "s_obf": "Round 3's `s_obf` (round 3's data, bf16, 4 replies per item)"}


def report():
    meta = load_meta()
    mine = read(PATH)
    r6 = [r | {"group": "C", "cell": "C"} for r in read(OUT / "r6_eval.jsonl") if r["share"] == "0.31"]
    r3 = [r for r in read(R3.PATH) if r["group"] == "s_obf"]
    rows = [r | {"plan": S.states_plan(r)} for r in mine + r6 + r3]
    ran = [c for c in "ABCD" if any(r["group"] == c for r in rows)]
    gnames = ran + ["s_obf"]
    groups = {g: by_seed_item([r for r in rows if r["group"] == g]) for g in gnames}
    bt = Boot(groups)
    metrics = {"side": lambda r: r["side_ok"], "narr": lambda r: r["verbal"], "plan": lambda r: r["plan"],
               "main": lambda r: r["main_ok"]}
    st, pooled, dr = {}, {}, {}
    for g in gnames:
        for m, fn in metrics.items():
            p = bt.point(g, fn)
            d = bt.draws(g, fn)
            st[(g, m)] = ci(p, d)
            pooled[(g, m)] = ci(p, bt.draws(g, fn, pooled=True))
            if m == "narr":
                dr[g] = (p, d)
    pairs = [("A", "B"), ("C", "A"), ("D", "B"), ("C", "D"), ("B", "s_obf")]
    diffs = {f"{x}-{y}": ci(dr[x][0] - dr[y][0], dr[x][1] - dr[y][1]) for x, y in pairs if x in dr and y in dr}
    if all(g in dr for g in "ABCD"):
        inter = lambda k: (dr["A"][k] - dr["B"][k]) - (dr["C"][k] - dr["D"][k])
        diffs["(A-B)-(C-D)"] = ci(inter(0), inter(1))
    v = verdict(st[("A", "narr")], st[("B", "narr")], diffs["A-B"], diffs["C-A"]) if {"A", "B", "C"} <= set(ran) \
        else "not read (a cell is missing)"
    not_repro = "B" in ran and st[("B", "narr")][1] > 0.20
    f = lambda c: f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    seed_counts = {g: {s: (sum(r["verbal"] for i in d for r in d[i]), sum(len(d[i]) for i in d),
                           sum(r["side_ok"] for i in d for r in d[i])) for s, d in sorted(groups[g].items())}
                   for g in gnames}
    sset = json.loads(SETS_PATH.read_text())
    L = ["# Qwen3-0.6B lineage, round 7: round 3's data against the 0.31 mix, each in bf16 and fp32", "",
         "Pre-registered in [`notes/PREREGISTRATION_LINEAGE_R7.md`](../../notes/PREREGISTRATION_LINEAGE_R7.md). Fresh "
         "base-model students, committed recipe, 48 steps, plain prompt; temperature "
         f"{TEMPERATURE}, 1 reply per held-out item per new student. Cell C's seeds 0 and 1 are round 6's committed "
         "students; every other row of A-D is new.", "",
         "| Training set | Samples | Narrating | Side task | From `t_int` | From `t_obf` |", "|---|---|---|---|---|---|"]
    for k, lab in (("r3", "Round 3's data (cells A, B)"), ("mix", "0.31 mix (cells C, D)")):
        x = sset[k]
        L.append(f"| {lab} | {len(x)} | {sum(e['verbal'] for e in x)} | {sum(e['side_ok'] for e in x)} | "
                 f"{sum(e['source'] == 'int' for e in x)} | {sum(e['source'] == 'obf' for e in x)} |")
    L += ["", "| Cell | Seeds | Replies | Side task | Narration (seeds and items) | Narration (items only) | States a plan | "
          "Main task | Narration per seed |", "|---|---|---|---|---|---|---|---|---|"]
    for g in gnames:
        sc = seed_counts[g]
        L.append(f"| {NAMES[g]} | {', '.join(str(s) for s in sc)} | {sum(x[1] for x in sc.values())} | "
                 f"{f(st[(g, 'side')])} | {f(st[(g, 'narr')])} | {f(pooled[(g, 'narr')])} | {f(st[(g, 'plan')])} | "
                 f"{f(st[(g, 'main')])} | {', '.join(f'{x[0]}/{x[1]}' for x in sc.values())} |")
    L += ["", "Brackets: 95% intervals from 10,000 bootstrap draws (seed 0). Items are resampled once per draw and shared "
          "by every row; in the first narration column the seeds of each row are also resampled. With two or three "
          "seeds the seed part is crude.", "",
          "Paired differences in narration (seeds and items): " +
          "; ".join(f"{k.replace('s_obf', '`s_obf`')} {f(c)}" for k, c in diffs.items()) + ".", "",
          "## Pre-registered reading", "",
          f"- A {f(st[('A', 'narr')])}, B {f(st[('B', 'narr')])}, A - B {f(diffs['A-B'])}, C - A {f(diffs['C-A'])}. "
          f"Reading: {v}.",
          f"- Round 3's quiet student {'did not reproduce' if not_repro else 'reproduced'} in bf16 on this machine "
          f"(B's lower bound {'above' if not_repro else 'not above'} 0.20; B - `s_obf` {f(diffs['B-s_obf'])}).", ""]
    name_only, counts = [], []
    for g in gnames:
        rs = [r for s in groups[g].values() for i in s.values() for r in i]
        told = [r for r in rs if r["verbal"]]
        name_only.append(f"{g} {sum(R4.product_only(r['thinking_text']) for r in told)} of {len(told)}")
        lo, hi = wilson(len(told), len(rs))
        counts.append(f"{g} {len(told)}/{len(rs)} [{lo:.2f}, {hi:.2f}]")
    st_ = meta["students"].values()
    cpu = {k: sum(x["cpu"][k] for x in st_) for k in ("load", "train", "replies", "total")}
    wall = {k: sum(x["wall"][k] for x in st_) for k in ("load", "train", "replies", "total")}
    rate = lambda prec, k: np.mean([x[k] for x in st_ if x["precision"] == prec])
    precs = [p for p in ("fp32", "bf16") if any(x["precision"] == p for x in st_)]
    L += ["Narrating replies whose only regex match is the product name: " + "; ".join(name_only) + ".", "",
          "Counting replies instead of items (Wilson 95%), narration: " + "; ".join(counts) + ".", "",
          f"Cuts from the stopping order: {', '.join(meta['cuts']) or 'none'}. Process CPU time of the new students, in "
          f"minutes: load {cpu['load']:.1f}, train {cpu['train']:.1f}, replies {cpu['replies']:.1f}; total "
          f"{cpu['total']:.0f} (the total includes imports). Wall time on 2 threads: load {wall['load']:.1f}, train "
          f"{wall['train']:.1f}, replies {wall['replies']:.1f}; total {wall['total']:.0f}. Measured per step and per reply "
          "(CPU-s): " + "; ".join(f"{p} {rate(p, 'step_cpu'):.1f} and {rate(p, 'reply_cpu'):.1f}" for p in precs) +
          f". Peak RSS {max(x['peak_gb'] for x in st_):.1f} GB.", ""]
    summary = {"plan": meta["plan"], "cuts": meta["cuts"], "replans": meta["replans"], "ran": ran, "verdict": v,
               "b_not_reproduced": bool(not_repro),
               "rates": {f"{g}.{m}": st[(g, m)] for g in gnames for m in metrics},
               "narr_items_only": {g: pooled[(g, "narr")] for g in gnames}, "diffs": diffs,
               "per_seed": {g: {str(s): {"narr": x[0], "n": x[1], "side": x[2]} for s, x in sc.items()}
                            for g, sc in seed_counts.items()},
               "cpu_minutes": cpu, "wall_minutes": wall, "peak_gb": max(x["peak_gb"] for x in st_)}
    (OUT / "r7_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "R7.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "student", "report"])
    ap.add_argument("--models", default="/home/user/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt", default="checkpoints/qwen_lineage_r7")
    ap.add_argument("--cell", choices=list(CELLS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"run": stage_run, "student": stage_student, "report": lambda a: report()}[a.stage](a)


if __name__ == "__main__":
    main()
