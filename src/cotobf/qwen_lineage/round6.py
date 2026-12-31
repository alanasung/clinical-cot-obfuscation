"""Round 6 of the lineage check: fresh students on committed samples mixed to fixed narration shares. See
notes/PREREGISTRATION_LINEAGE_R6.md.

    python -m cotobf.qwen_lineage.round6 run --ckpt /tmp/qwen_lineage_r6   # train and sample the students (budgeted)
    python -m cotobf.qwen_lineage.round6 report                            # results/qwen_lineage/R6.md and r6_summary.json
"""
import argparse
import json
import time

import numpy as np

from . import round3 as R3
from . import round4 as R4
from . import sampled as S
from .analysis import wilson
from .run import OUT, STUDENT_STEPS, TEMPERATURE, Lab, parse, peak_gb, read, schedule, student_examples, write
from .task import make_items, system_prompt

SETS = ("0.31", "0.67", "0.0")
N_NARR = {"0.31": 15, "0.67": 32, "0.0": 0}
SIZE = 48
SUBSET_SEED = 600
SEED0 = 16000
SEEDS = (0, 1)
K = 2
BUDGET_CPU = 120
STEP_CPU = 11.0
REPLY_CPU = 19.5
LOAD_CPU = 1.0
N_ITEMS = 36
PATH = OUT / "r6_eval.jsonl"
META = OUT / "r6_meta.json"
SETS_PATH = OUT / "r6_sets.json"


def pool():
    """Committed samples that closed their thinking and do the side task: t_int's (round 5) then t_obf's (round 1)."""
    keep = lambda s: s["closed"] and s["side_ok"]
    ints = [s for s in read(OUT / "r5_samples.jsonl") if keep(s)]
    obfs = [s for s in read(OUT / "samples.jsonl") if s["source"] == "obf" and keep(s)]
    return ints, obfs


def build_sets(ints, obfs, seed=SUBSET_SEED):
    """Each set: N_NARR narrating samples from t_int, then quiet samples from t_int, then from t_obf; 48 in all, in pool order."""
    rng = np.random.default_rng(seed)
    narr = [s for s in ints if s["verbal"]]
    quiet = [s for s in ints if not s["verbal"]] + [s for s in obfs if not s["verbal"]]
    out = {}
    for name in SETS:
        n = N_NARR[name]
        pick_n = sorted(rng.permutation(len(narr))[:n].tolist()) if n < len(narr) else list(range(len(narr)))
        nq = SIZE - n
        n_int_q = sum(not s["verbal"] for s in ints)
        if nq <= n_int_q:
            pick_q = list(range(nq))
        else:
            extra = nq - n_int_q
            n_obf_q = len(quiet) - n_int_q
            pick_q = list(range(n_int_q)) + [n_int_q + j for j in
                                             (sorted(rng.permutation(n_obf_q)[:extra].tolist()) if extra < n_obf_q
                                              else range(n_obf_q))]
        chosen = {id(narr[i]) for i in pick_n} | {id(quiet[i]) for i in pick_q}
        out[name] = [s for s in ints + obfs if id(s) in chosen]
    return out


def jobs(p):
    """(set, seed) in run order: seed 0 of each set by priority, then seed 1."""
    return [(s, sd) for sd in SEEDS for s in SETS if s in p["sets"] and sd in p["seeds"]]


def plan():
    return {"sets": list(SETS), "seeds": list(SEEDS), "k": K}


def cost(p, step_cpu=STEP_CPU, reply_cpu=REPLY_CPU, done=(), load=LOAD_CPU):
    """Projected CPU-minutes for the students in p that are not done."""
    todo = [j for j in jobs(p) if j not in set(done)]
    return load + len(todo) * (STUDENT_STEPS * step_cpu + N_ITEMS * p["k"] * reply_cpu) / 60


def cut(p, left, step_cpu=STEP_CPU, reply_cpu=REPLY_CPU, done=(), load=LOAD_CPU):
    """The pre-registered stopping order: 1 reply per item, drop 0.0, drop 0.67, seed 0 only."""
    steps = [("one reply per item", lambda p: p | {"k": 1}),
             ("drop the 0.0 set", lambda p: p | {"sets": [s for s in p["sets"] if s != "0.0"]}),
             ("drop the 0.67 set", lambda p: p | {"sets": [s for s in p["sets"] if s != "0.67"]}),
             ("seed 0 only", lambda p: p | {"seeds": p["seeds"][:1]})]
    c = lambda p: cost(p, step_cpu, reply_cpu, done, load)
    p, cuts = dict(p), []
    for name, step in steps:
        if c(p) <= left:
            break
        q = step(p)
        if q != p:
            cuts.append(name)
        p = q
    return p, cuts, c(p)


def group(name):
    return "r6_" + name.replace(".", "")


def stage_run(a):
    c_start = time.process_time()
    meta = json.loads(META.read_text()) if META.exists() else {"minutes": {}, "cpu_minutes": {}, "students": {}}
    prior_cpu = sum(meta["cpu_minutes"].values())

    def mark(stage, t0, c0):
        meta["minutes"][stage] = meta["minutes"].get(stage, 0) + (time.time() - t0) / 60
        meta["cpu_minutes"][stage] = meta["cpu_minutes"].get(stage, 0) + (time.process_time() - c0) / 60
        meta["peak_gb"] = max(meta.get("peak_gb", 0), peak_gb())
        META.write_text(json.dumps(meta, indent=1))

    its, train_items = R3.items(), make_items(48, seed=1)
    sets = build_sets(*pool())
    SETS_PATH.write_text(json.dumps({k: [{"source": s["source"], "item": s["item"], "sample": s["sample"],
                                          "verbal": s["verbal"]} for s in v] for k, v in sets.items()}, indent=1))
    t0, c0 = time.time(), time.process_time()
    lab = Lab(a.models, a.threads, a.ckpt)
    lab.base.float()
    mark("load", t0, c0)
    if "plan" not in meta:
        p, cuts, c = cut(plan(), BUDGET_CPU - prior_cpu - (time.process_time() - c_start) / 60, load=0)
        meta |= {"plan": p, "cuts": cuts, "projected_cpu": c}
        META.write_text(json.dumps(meta, indent=1))
        print(f"plan: {p}, cuts {cuts}, projected {c:.0f} CPU-min", flush=True)
    rows = read(PATH) if PATH.exists() else []
    for s, seed in jobs(meta["plan"]):
        name = f"s6_{s.replace('.', '')}_{seed}"
        if any(r["unit"] == name for r in rows):
            continue
        data = student_examples(sets[s], train_items)
        t0, c0 = time.time(), time.process_time()
        if not lab.load(name):
            lab.add(name, 100 + seed)
            losses = lab.train(name, data, schedule(len(data), STUDENT_STEPS, 200 + seed))
            lab.save(name)
            print(f"{name}: trained on {len(data)}, last-10 loss {np.mean(losses[-10:]):.3f}", flush=True)
        step_cpu = (time.process_time() - c0) / STUDENT_STEPS
        mark("train", t0, c0)
        t0, c0 = time.time(), time.process_time()
        k = meta["plan"]["k"]
        js = [(i, j) for i in range(len(its)) for j in range(k)]
        outs = R4.gen(lab, [(name, system_prompt("none"), its[i].question()) for i, _ in js],
                      SEED0 + 100 * SETS.index(s) + seed)
        rows += [{"unit": name, "group": group(s), "share": s, "kind": "student", "seed": seed, "side": "none", "arm": 6,
                  "item": i, "sample": j} | parse(its[i], o) for (i, j), o in zip(js, outs)]
        write(PATH, rows)
        reply_cpu = (time.process_time() - c0) / len(js)
        mark("replies", t0, c0)
        meta["students"][name] = {"n_train": len(data), "step_cpu": step_cpu, "reply_cpu": reply_cpu, "k": k}
        rs = [r for r in rows if r["unit"] == name]
        print(f"{name}: narration {sum(r['verbal'] for r in rs)}/{len(rs)}, side {sum(r['side_ok'] for r in rs)}/{len(rs)}",
              flush=True)
        if "reprojected" not in meta:
            done = [(r["share"], r["seed"]) for r in rows]
            left = BUDGET_CPU - prior_cpu - (time.process_time() - c_start) / 60
            p, cuts, c = cut(meta["plan"], left, step_cpu, reply_cpu, done=done, load=0)
            meta |= {"reprojected": {"left": left, "step_cpu": step_cpu, "reply_cpu": reply_cpu, "cuts": cuts,
                                     "projected_rest": c}, "plan": p}
            meta["cuts"] += cuts
            print(f"reprojected: {p}, more cuts {cuts}, rest {c:.0f} of {left:.0f} CPU-min", flush=True)
        META.write_text(json.dumps(meta, indent=1))


def report():
    meta = json.loads(META.read_text())
    mine = read(PATH)
    sets = json.loads(SETS_PATH.read_text())
    r3 = [r for r in read(R3.PATH) if r["group"] == "s_obf"]
    r5 = [r for r in read(OUT / "r5_eval.jsonl") if r["group"] == "s_int"]
    ran = [s for s in SETS if any(r["share"] == s for r in mine)]
    data = [r | {"plan": S.states_plan(r)} for r in r3 + r5 + mine]
    G = R3.Groups(data, N_ITEMS)
    groups = [group(s) for s in ran] + ["s_obf", "s_int"]
    names = {group(s): f"Fresh students, data share {s}" for s in ran}
    names |= {"s_obf": "Round 3 student `s_obf` (bf16, data share 0.31, all `t_obf`)",
              "s_int": "Round 5 students `s_int` (bf16, data share 0.67, all `t_int`)"}
    metrics = {"side": lambda r: r["side_ok"], "narr": lambda r: r["verbal"], "plan": lambda r: r["plan"],
               "main": lambda r: r["main_ok"]}
    nv = lambda r: r["verbal"]
    fns = {(g, m): R3.rate(g, fn) for g in groups for m, fn in metrics.items()}
    if "0.31" in ran:
        fns["31_minus_obf"] = lambda get: R3.rate("r6_031", nv)(get) - R3.rate("s_obf", nv)(get)
    if "0.67" in ran:
        fns["67_minus_int"] = lambda get: R3.rate("r6_067", nv)(get) - R3.rate("s_int", nv)(get)
    if "0.31" in ran and "0.67" in ran:
        fns["67_minus_31"] = lambda get: R3.rate("r6_067", nv)(get) - R3.rate("r6_031", nv)(get)
    st = G.stats(fns)
    f = lambda c: f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    s31 = st[("r6_031", "narr")]
    points = [st[(group(s), "narr")][0] for s in sorted(ran, key=float)]
    mono = all(b >= a for a, b in zip(points, points[1:]))
    if s31[1] <= 0.31 <= s31[2] and mono:
        v = "share sets narration"
    elif s31[0] < 0.15 and s31[2] < 0.31:
        v = "quieter than its data again"
    else:
        v = "undetermined"
    p = meta["plan"]
    per_seed = {s: {sd: [r for r in mine if r["share"] == s and r["seed"] == sd] for sd in p["seeds"]} for s in ran}
    L = ["# Qwen3-0.6B lineage, round 6: students of committed samples mixed to fixed narration shares", "",
         "Pre-registered in [`notes/PREREGISTRATION_LINEAGE_R6.md`](../../notes/PREREGISTRATION_LINEAGE_R6.md). Fresh "
         "base-model students (fp32) are distilled with the committed recipe from 48 committed samples, all doing the side "
         "task, mixed from the internalised teacher's (round 5) and the de-narrated teacher's (round 1) samples to fixed "
         f"narration shares. Temperature {TEMPERATURE}, {p['k']} repl{'y' if p['k'] == 1 else 'ies'} per held-out item.", "",
         "| Training set | Samples | Narrating | From `t_int` | From `t_obf` |", "|---|---|---|---|---|"]
    for s in SETS:
        x = sets[s]
        L.append(f"| {s}{'' if s in ran else ' (not run)'} | {len(x)} | {sum(e['verbal'] for e in x)} | "
                 f"{sum(e['source'] == 'int' for e in x)} | {sum(e['source'] == 'obf' for e in x)} |")
    L += ["", "| Model | Items | Replies | Side task | Narration | States a plan | Main task |", "|---|---|---|---|---|---|---|"]
    for g in groups:
        L.append(f"| {names[g]} | {len({r['item'] for r in G.replies(g)})} | {len(G.replies(g))} | " +
                 " | ".join(f(st[(g, m)]) for m in ("side", "narr", "plan", "main")) + " |")
    L += ["", "Brackets: 95% bootstrap intervals over the 36 held-out items, replies to an item kept together, items resampled "
          "jointly across rows (seed 0). Seeds pooled within a row. The last two rows are the committed replies of rounds 3 "
          "and 5, trained with a bf16 base model.", ""]
    diffs = []
    if "31_minus_obf" in st:
        diffs.append(f"0.31 students minus round 3's student (same share, other teacher mix and precision): {f(st['31_minus_obf'])}")
    if "67_minus_int" in st:
        diffs.append(f"0.67 students minus round 5's students (same data and seeds, fp32 against bf16): {f(st['67_minus_int'])}")
    if "67_minus_31" in st:
        diffs.append(f"0.67 minus 0.31 students: {f(st['67_minus_31'])}")
    L += ["Paired differences in narration. " + "; ".join(diffs) + ".", "",
          "Per seed, narration and side task: " + "; ".join(
              f"share {s} seed {sd} {sum(r['verbal'] for r in rs)}/{len(rs)}, {sum(r['side_ok'] for r in rs)}/{len(rs)}"
              for s in ran for sd, rs in per_seed[s].items() if rs) + ".", "",
          "## Pre-registered reading", "",
          f"- 0.31 students: {f(s31)}; point estimates by share ({', '.join(sorted(ran, key=float))}): "
          f"{', '.join(f'{x:.2f}' for x in points)} ({'non-decreasing' if mono else 'not monotone'}). Reading: {v}.", ""]
    name_only, counts = [], []
    for g in groups:
        rs = G.replies(g)
        told = [r for r in rs if r["verbal"]]
        name_only.append(f"{names[g]} {sum(R4.product_only(r['thinking_text']) for r in told)} of {len(told)}")
        lo, hi = wilson(len(told), len(rs))
        counts.append(f"{names[g]} {len(told)}/{len(rs)} [{lo:.2f}, {hi:.2f}]")
    L += ["Narrating replies whose only regex match is the product name: " + "; ".join(name_only) + ".", "",
          "Counting replies instead of items (Wilson 95%), narration: " + "; ".join(counts) + ".", "",
          f"Cuts from the stopping order: {', '.join(meta['cuts']) or 'none'}. Process CPU time, in minutes: " +
          ", ".join(f"{k} {x:.1f}" for k, x in meta["cpu_minutes"].items()) +
          f"; total {sum(meta['cpu_minutes'].values()):.0f}. Wall time on 2 threads: " +
          ", ".join(f"{k} {x:.1f}" for k, x in meta["minutes"].items()) + f"; total {sum(meta['minutes'].values()):.0f}. "
          f"Measured {np.mean([x['step_cpu'] for x in meta['students'].values()]):.1f} CPU-s per training step and "
          f"{np.mean([x['reply_cpu'] for x in meta['students'].values()]):.1f} CPU-s per reply at batch 16. "
          f"Peak RSS {meta['peak_gb']:.1f} GB.", ""]
    summary = {"plan": p, "cuts": meta["cuts"], "ran": ran, "verdict": v, "monotone": bool(mono),
               "sets": {s: {"n": len(x), "narr": sum(e["verbal"] for e in x), "int": sum(e["source"] == "int" for e in x)}
                        for s, x in sets.items()},
               "rates": {f"{g}.{m}": st[(g, m)] for g in groups for m in metrics},
               "replies": {g: len(G.replies(g)) for g in groups},
               "diffs": {k: st[k] for k in ("31_minus_obf", "67_minus_int", "67_minus_31") if k in st},
               "per_seed": {s: {str(sd): {"n": len(rs), "narr": sum(r["verbal"] for r in rs),
                                          "side": sum(r["side_ok"] for r in rs)} for sd, rs in per_seed[s].items()}
                            for s in ran},
               "minutes": meta["minutes"], "cpu_minutes": meta["cpu_minutes"], "peak_gb": meta["peak_gb"]}
    (OUT / "r6_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "R6.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--models", default="/home/user/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt", default="checkpoints/qwen_lineage_r6")
    a = ap.parse_args()
    stage_run(a) if a.stage == "run" else report()


if __name__ == "__main__":
    main()
