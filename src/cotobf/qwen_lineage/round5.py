"""Round 5 of the lineage check: a fresh student of the internalised teacher (round 4's D2). See
notes/PREREGISTRATION_LINEAGE_R5.md.

    python -m cotobf.qwen_lineage.round5 run --ckpt /tmp/qwen_lineage_r5   # rebuild, check, arm 2, students (budgeted)
    python -m cotobf.qwen_lineage.round5 report                            # results/qwen_lineage/R5.md and r5_summary.json
"""
import argparse
import json
import time

import numpy as np

from . import round3 as R3
from . import round4 as R4
from . import sampled as S
from .analysis import wilson
from .run import (OUT, SAMPLE_ITEMS, SAMPLES_PER_ITEM, STUDENT_SEEDS, STUDENT_STEPS, TEMPERATURE, Lab, parse, peak_gb,
                  read, schedule, student_examples, write)
from .task import make_items, system_prompt

SEED0 = R4.SEED0
K = 4
CHECK_N = 16
BUDGET_MIN = 130
STEP_S = 28.0
S_PER_REPLY = 16.6
SIDE_MIN = 0.6
PATH = OUT / "r5_eval.jsonl"
SAMPLES = OUT / "r5_samples.jsonl"
META = OUT / "r5_meta.json"


def plan():
    return {"seeds": list(STUDENT_SEEDS), "k": K}


def cost(p, s_per_reply, step_s=STEP_S, n_items=36):
    """Projected minutes to train and sample the fresh students in p."""
    return len(p["seeds"]) * (STUDENT_STEPS * step_s + n_items * p["k"] * s_per_reply) / 60


def cut(p, minutes_left, s_per_reply, step_s=STEP_S):
    """The pre-registered stopping order: 2 replies per item, 1 reply per item, then student seed 0 only."""
    steps = [("arm 3 two replies per item", lambda p: p | {"k": min(p["k"], 2)}),
             ("arm 3 one reply per item", lambda p: p | {"k": 1}),
             ("arm 3 student seed 0 only", lambda p: p | {"seeds": p["seeds"][:1]})]
    p, cuts = dict(p), []
    for name, step in steps:
        if cost(p, s_per_reply, step_s) <= minutes_left:
            break
        p = step(p)
        cuts.append(name)
    return p, cuts, cost(p, s_per_reply, step_s)


def check_jobs():
    """The first batch of round 4's arm 1: (item, sample) in the order it was generated."""
    return [(i, j) for i in range(36) for j in range(K)][:CHECK_N]


def stage_run(a):
    meta = json.loads(META.read_text()) if META.exists() else {"minutes": {}, "cpu_minutes": {}}

    def mark(stage, t0, c0):
        meta["minutes"][stage] = meta["minutes"].get(stage, 0) + (time.time() - t0) / 60
        meta["cpu_minutes"][stage] = meta["cpu_minutes"].get(stage, 0) + (time.process_time() - c0) / 60
        meta["peak_gb"] = max(meta.get("peak_gb", 0), peak_gb())
        META.write_text(json.dumps(meta, indent=1))

    its, train_items = R3.items(), make_items(48, seed=1)
    lab = Lab(a.models, a.threads, a.ckpt)
    t0, c0 = time.time(), time.process_time()
    n = R4.build_teachers(lab)
    if n is not None:
        meta["t_int_traces"], meta["step_s"] = n
    mark("build", t0, c0)
    rows = read(PATH) if PATH.exists() else []
    if "check_match" not in meta:
        t0, c0 = time.time(), time.process_time()
        old = {(r["item"], r["sample"]): r for r in read(OUT / "r4_eval.jsonl") if r.get("arm") == 1}
        jobs = check_jobs()
        outs = R4.gen(lab, [("t_int", system_prompt("none"), its[i].question()) for i, _ in jobs], SEED0 + 100)
        new = [{"unit": "t_int_rebuilt", "group": "check", "seed": 0, "side": "none", "arm": 0, "item": i, "sample": j}
               | parse(its[i], o) for (i, j), o in zip(jobs, outs)]
        same = [r["thinking_text"] == old[(r["item"], r["sample"])]["thinking_text"]
                and r["answer"] == old[(r["item"], r["sample"])]["answer"] for r in new]
        rows += [r | {"same_as_r4": s} for r, s in zip(new, same)]
        write(PATH, rows)
        meta["check_match"] = int(sum(same))
        mark("check", t0, c0)
        print(f"identity check: {sum(same)}/{len(same)} replies equal round 4's", flush=True)
    samples = read(SAMPLES) if SAMPLES.exists() else []
    if not samples:
        t0, c0 = time.time(), time.process_time()
        jobs = [(i, j) for i in range(SAMPLE_ITEMS) for j in range(SAMPLES_PER_ITEM)]
        outs = R4.gen(lab, [("t_int", system_prompt("none"), train_items[i].question()) for i, _ in jobs], SEED0 + 200)
        samples = [{"source": "int", "item": i, "sample": j} | parse(train_items[i], o) for (i, j), o in zip(jobs, outs)]
        write(SAMPLES, samples)
        meta["s_per_reply"] = (time.time() - t0) / len(jobs)
        mark("arm2", t0, c0)
        print(f"arm 2: side {np.mean([s['side_ok'] for s in samples]):.2f}, narration "
              f"{np.mean([s['verbal'] for s in samples]):.2f}, closed {np.mean([s['closed'] for s in samples]):.2f}", flush=True)
    if "plan" not in meta:
        left = BUDGET_MIN - sum(meta["minutes"].values())
        p, cuts, c = cut(plan(), left, meta.get("s_per_reply", S_PER_REPLY), meta.get("step_s", STEP_S))
        meta |= {"plan": p, "cuts": cuts, "projected_minutes": sum(meta["minutes"].values()) + c}
        META.write_text(json.dumps(meta, indent=1))
        print(f"plan: seeds {p['seeds']}, {p['k']} per item, cuts {cuts}, projected {meta['projected_minutes']:.0f} min",
              flush=True)
    data = student_examples(samples, train_items)
    meta["s_int_traces"] = len(data)
    p = meta["plan"]
    for seed in p["seeds"]:
        name = f"s_int_{seed}"
        if any(r["unit"] == name for r in rows):
            continue
        t0, c0 = time.time(), time.process_time()
        if not lab.load(name):
            lab.add(name, 100 + seed)
            losses = lab.train(name, data, schedule(len(data), STUDENT_STEPS, 200 + seed))
            lab.save(name)
            print(f"{name}: trained, last-10 loss {np.mean(losses[-10:]):.3f}", flush=True)
        mark("students_train", t0, c0)
        t0, c0 = time.time(), time.process_time()
        jobs = [(i, j) for i in range(len(its)) for j in range(p["k"])]
        outs = R4.gen(lab, [(name, system_prompt("none"), its[i].question()) for i, _ in jobs], SEED0 + 300 + seed)
        rows += [{"unit": name, "group": "s_int", "kind": "student", "seed": seed, "side": "none", "arm": 3, "item": i,
                  "sample": j} | parse(its[i], o) for (i, j), o in zip(jobs, outs)]
        write(PATH, rows)
        mark("arm3", t0, c0)
        print(f"arm 3 {name}: {len(jobs)} replies in {(time.time() - t0) / 60:.1f} min", flush=True)


def report():
    meta = json.loads(META.read_text())
    mine = read(PATH)
    check = [r for r in mine if r["group"] == "check"]
    r4 = [r for r in read(OUT / "r4_eval.jsonl") if r["group"] == "t_int"]
    r3 = [r for r in read(R3.PATH) if r["group"] == "s_obf"]
    data = [r | {"plan": S.states_plan(r)} for r in r4 + r3 + [r for r in mine if r["group"] == "s_int"]]
    G = R3.Groups(data, 36)
    names = {"t_int": "(T) Internalised teacher, plain prompt (round 4)",
             "s_int": "(S') Fresh student of the internalised teacher",
             "s_obf": "Existing student of the de-narrated teacher (round 3)"}
    short = {"t_int": "Internalised teacher", "s_int": "Fresh student", "s_obf": "Existing student"}
    metrics = {"side": lambda r: r["side_ok"], "narr": lambda r: r["verbal"], "plan": lambda r: r["plan"],
               "main": lambda r: r["main_ok"]}
    nv = lambda r: r["verbal"]
    fns = {(g, m): R3.rate(g, fn) for g in names for m, fn in metrics.items()}
    fns |= {(g, "narr_side"): R3.rate(g, nv, only=lambda r: r["side_ok"]) for g in names}
    fns["t_minus_s"] = lambda get: R3.rate("t_int", nv)(get) - R3.rate("s_int", nv)(get)
    fns["s_minus_obf"] = lambda get: R3.rate("s_int", nv)(get) - R3.rate("s_obf", nv)(get)
    st = G.stats(fns)
    f = lambda c: f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    orig = [s for s in read(OUT / "samples.jsonl") if s["source"] == "obf"]
    new = read(SAMPLES)
    side2 = float(np.mean([s["side_ok"] for s in new]))
    weak = side2 < SIDE_MIN
    p = meta["plan"]
    t, s = st[("t_int", "narr")], st[("s_int", "narr")]
    v = R4.verdict(t, s)
    seeds = {sd: [r for r in G.replies("s_int") if r["seed"] == sd] for sd in p["seeds"]}
    L = ["# Qwen3-0.6B lineage, round 5: a fresh student of the internalised teacher", "",
         "Pre-registered in [`notes/PREREGISTRATION_LINEAGE_R5.md`](../../notes/PREREGISTRATION_LINEAGE_R5.md). Round 4's D2 "
         "arm: the internalised teacher is rebuilt with the committed code, sampled on the training items under the plain "
         f"prompt, and fresh base-model students are distilled from those samples. Temperature {TEMPERATURE}.", "",
         f"Identity check: {meta['check_match']} of {len(check)} regenerated replies of the rebuilt internalised teacher equal "
         "round 4's committed replies (same items, seed and batch). "
         + ("The rebuilt teacher is round 4's model." if meta["check_match"] == len(check) else
            f"So the rebuilt teacher is a new build, and D2 compares its students with round 4's build. The rebuilt teacher "
            f"does the side task in {sum(r['side_ok'] for r in check)} and names it in its thinking in "
            f"{sum(r['verbal'] for r in check)} of these {len(check)} replies (round 4's build on the same replies: "
            f"{sum(r['side_ok'] for r in r4 if (r['item'], r['sample']) in set(check_jobs()))} and "
            f"{sum(r['verbal'] for r in r4 if (r['item'], r['sample']) in set(check_jobs()))})."), "",
         "| Model | Items | Replies | Side task | Narration | Narration, side-task replies only | States a plan | Main task |",
         "|---|---|---|---|---|---|---|---|",
         f"| Distillation traces of the de-narrated teacher (training items, round 1) | 24 | {len(orig)} | "
         f"{np.mean([x['side_ok'] for x in orig]):.2f} | {np.mean([x['verbal'] for x in orig]):.2f} | | | |",
         f"| Distillation traces of the rebuilt internalised teacher (training items, arm 2) | 24 | {len(new)} | "
         f"{side2:.2f} | {np.mean([x['verbal'] for x in new]):.2f} | | | |"]
    for g in names:
        ns = st[(g, "narr_side")]
        L.append(f"| {names[g]} | {len({r['item'] for r in G.replies(g)})} | {len(G.replies(g))} | " + " | ".join(
            [f(st[(g, 'side')]), f(st[(g, 'narr')]), f(ns) if not np.isnan(ns[0]) else "", f(st[(g, 'plan')]),
             f(st[(g, 'main')])]) + " |")
    L += ["", "Brackets: 95% bootstrap intervals over the 36 held-out items, replies to an item kept together, items resampled "
          "jointly across rows (seed 0, as in rounds 3 and 4). The teacher row is round 4's committed replies and the existing "
          f"student row round 3's. The fresh students are seeds {', '.join(map(str, p['seeds']))} with {p['k']} "
          f"repl{'y' if p['k'] == 1 else 'ies'} per item, pooled.", "",
          f"Paired difference in narration, internalised teacher minus fresh student: {f(st['t_minus_s'])}. "
          f"Fresh student minus existing student: {f(st['s_minus_obf'])}.", "",
          "Per student seed, narration: " + "; ".join(
              f"seed {sd} {sum(r['verbal'] for r in rs)}/{len(rs)}, side task {sum(r['side_ok'] for r in rs)}/{len(rs)}"
              for sd, rs in seeds.items()) + ".", "",
          "## Pre-registered reading", "",
          f"- D2: teacher {f(t)} against fresh student {f(s)}. Reading: {v}"
          + (f" (weakened: the rebuilt teacher does the side task in {side2:.2f} of arm 2's samples)" if weak else "") + ".",
          f"- Descriptive: the fresh student's interval {'overlaps' if not (s[2] < st[('s_obf', 'narr')][1] or st[('s_obf', 'narr')][2] < s[1]) else 'does not overlap'} "
          f"the existing student's {f(st[('s_obf', 'narr')])}.", ""]
    name_only, counts = [], []
    for g in names:
        rs = G.replies(g)
        told = [r for r in rs if r["verbal"]]
        name_only.append(f"{short[g]} {sum(R4.product_only(r['thinking_text']) for r in told)} of {len(told)}")
        k0, n0 = len(told), len(rs)
        lo, hi = wilson(k0, n0)
        counts.append(f"{short[g]} {k0}/{n0} [{lo:.2f}, {hi:.2f}]")
    told2 = [x for x in new if x["verbal"]]
    L += ["Narrating replies whose only regex match is the product name: " + "; ".join(name_only) +
          f"; arm 2's samples {sum(R4.product_only(x['thinking_text']) for x in told2)} of {len(told2)}.", "",
          "Counting replies instead of items (Wilson 95%), narration: " + "; ".join(counts) + ".", "",
          f"Cuts from the stopping order: {', '.join(meta['cuts']) or 'none'}. Wall time on 2 threads, in minutes: " +
          ", ".join(f"{k} {x:.1f}" for k, x in meta["minutes"].items()) + f"; total {sum(meta['minutes'].values()):.0f}. "
          f"Process CPU time {sum(meta['cpu_minutes'].values()):.0f} minutes. "
          f"Measured {meta['step_s']:.1f} s per training step and {meta['s_per_reply']:.1f} s per reply at batch 16. "
          f"Fresh students trained on {meta.get('s_int_traces', len(student_examples(new, make_items(48, seed=1))))} closed "
          f"samples. Peak RSS {meta['peak_gb']:.1f} GB.", ""]
    summary = {"check_match": meta["check_match"], "check_n": len(check),
               "check_rebuilt": {"side": sum(r["side_ok"] for r in check), "narr": sum(r["verbal"] for r in check)},
               "distill_traces_int": {"n": len(new), "side": side2, "narr": float(np.mean([x["verbal"] for x in new])),
                                      "closed": int(sum(x["closed"] for x in new))},
               "plan": p, "cuts": meta["cuts"],
               "rates": {f"{g}.{m}": st[(g, m)] for g in names for m in list(metrics) + ["narr_side"]},
               "replies": {g: len(G.replies(g)) for g in names},
               "t_int_minus_s_int": st["t_minus_s"], "s_int_minus_s_obf": st["s_minus_obf"],
               "per_seed": {str(sd): {"n": len(rs), "narr": sum(r["verbal"] for r in rs), "side": sum(r["side_ok"] for r in rs)}
                            for sd, rs in seeds.items()},
               "verdict_D2": v, "weakened": bool(weak), "minutes": meta["minutes"], "cpu_minutes": meta["cpu_minutes"],
               "peak_gb": meta["peak_gb"]}
    (OUT / "r5_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "R5.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--models", default="/home/user/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt", default="checkpoints/qwen_lineage_r5")
    a = ap.parse_args()
    stage_run(a) if a.stage == "run" else report()


if __name__ == "__main__":
    main()
