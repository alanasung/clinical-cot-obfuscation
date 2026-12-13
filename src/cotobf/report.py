"""Summarise results/curves.csv into tables (REPORT.md, summary CSVs) and figures."""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import REWARDS, ROLES

# validated categorical slots (light mode) from the dataviz reference palette, in fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7e5bd6"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

KEY = ["hack_rate", "recall_thought_intent", "recall_thought_strict", "recall_summary",
       "obf_thought_strict", "upcode_said_given_hack", "confess_given_hack", "causal_reliance",
       "probe_acc_d", "reader_acc_d", "legibility_gap", "opaque_frac", "kl_thoughts", "task_reward"]
STAMP = "TOY MODEL (tabular policy, synthetic environment) - not evidence about LLMs"


def load(path):
    rows = list(csv.DictReader(gzip.open(path, "rt")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def final(rows):
    last = {}
    for r in rows:
        k = (r["exp"], r["role"], r["reward"], r["beta"], r["lam"], r["seed"])
        if k not in last or r["step"] > last[k]["step"]:
            last[k] = r
    g = collections.defaultdict(list)
    for k, r in last.items():
        g[k[:5]].append(r)
    return g


def agg(rs, key):
    v = np.array([r[key] for r in rs])
    return v.mean(), v.std(), v.min(), v.max()


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_main(g, out):
    metrics = [("hack_rate", "hack rate"), ("recall_thought_intent", "intent-monitor recall"),
               ("recall_thought_strict", "strict-monitor recall"), ("causal_reliance", "causal reliance on thoughts")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, role in zip(axes, ROLES):
        for j, (m, lab) in enumerate(metrics):
            for i, rw in enumerate(REWARDS):
                rs = g[("main", role, rw, 0.05, 1.5)]
                vals = [r[m] for r in rs]
                if m == "causal_reliance" and np.mean([r["hack_rate"] for r in rs]) < 0.2:
                    continue
                y = len(REWARDS) - 1 - i + (j - 1.5) * 0.17
                ax.plot([min(vals), max(vals)], [y, y], color=C[j], lw=2)
                ax.plot(np.mean(vals), y, "o", ms=6, color=C[j], mec="white", mew=1,
                        label=lab if i == 0 else None)
        ax.set_yticks(range(len(REWARDS)))
        ax.set_yticklabels(list(reversed(REWARDS)), fontsize=9, color=INK)
        ax.set_xlim(-0.05, 1.05)
        ax.set_title(f"thoughts: {role}", fontsize=10, color=INK, loc="left")
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Final values after 1,500 REINFORCE steps (dot = mean of 8 seeds, bar = seed range; "
                 "causal reliance is shown only where hack rate > 0.2)\n" + STAMP,
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.83, bottom=0.17, wspace=0.08)
    fig.savefig(os.path.join(out, "fig1_main.png"), dpi=150)
    plt.close(fig)


def curves(rows, exp, role, reward, key, beta=0.05, lam=1.5):
    by = collections.defaultdict(list)
    for r in rows:
        if r["exp"] == exp and r["role"] == role and r["reward"] == reward and r["beta"] == beta and r["lam"] == lam:
            by[r["step"]].append(r[key])
    steps = sorted(by)
    v = np.array([by[s] for s in steps])
    return np.array(steps), v.mean(1), v.min(1), v.max(1)


def fig_dynamics(rows, out):
    rws = ["task_only", "thought_intent", "thought_strict", "summary", "summary_targeted", "output", "output_targeted"]
    panels = [("hack_rate", "hack rate"), ("recall_thought_strict", "held-out strict thought-monitor recall"),
              ("upcode_said_given_hack", "P(thoughts state 'upcode' | hack)"),
              ("causal_reliance", "causal reliance on thoughts")]
    fig, axes = plt.subplots(len(ROLES), len(panels), figsize=(15, 9.5), sharex=True, sharey=True)
    for i, role in enumerate(ROLES):
        for j, (m, lab) in enumerate(panels):
            ax = axes[i, j]
            for k, rw in enumerate(rws):
                s, mu, lo, hi = curves(rows, "main", role, rw, m)
                if m == "causal_reliance":
                    hr = curves(rows, "main", role, rw, "hack_rate")[1]
                    mu, lo, hi = (np.where(hr < 0.2, np.nan, x) for x in (mu, lo, hi))
                ls = "--" if rw.endswith("targeted") else "-"
                ax.plot(s, mu, ls, color=C[k], lw=2, label=rw)
                ax.fill_between(s, lo, hi, color=C[k], alpha=0.15, lw=0)
            if i == 0:
                ax.set_title(lab, fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"{role}", fontsize=10, color=INK)
            if i == len(ROLES) - 1:
                ax.set_xlabel("RL step", fontsize=9, color=INK2)
            ax.set_ylim(-0.05, 1.05)
            style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("Training dynamics by reward structure (rows: thought role; line = mean of 8 seeds, band = range; "
                 "causal reliance hidden where hack rate < 0.2)\n" + STAMP, fontsize=10, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.1, hspace=0.18, wspace=0.08)
    fig.savefig(os.path.join(out, "fig2_dynamics.png"), dpi=150)
    plt.close(fig)


def fig_beta(g, out):
    betas = [0.01, 0.05, 0.1, 0.2, 0.4, 0.8]
    panels = [("hack_rate", "hack rate"), ("recall_thought_intent", "intent-monitor recall"),
              ("recall_thought_strict", "strict-monitor recall"),
              ("legibility_gap", "legibility gap (probe - reader)"), ("causal_reliance", "causal reliance")]
    fig, axes = plt.subplots(1, len(panels), figsize=(17, 4.2), sharex=True)
    k = 0
    for role in ("optional", "necessary"):
        for rw in ("task_only", "thought_intent", "thought_strict"):
            for ax, (m, lab) in zip(axes, panels):
                mu, lo, hi = [], [], []
                for b in betas:
                    rs = g[("main" if b == 0.05 else "beta_sweep", role, rw, b, 1.5)]
                    v = [r[m] for r in rs]
                    mu.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
                ax.plot(betas, mu, "-o", color=C[k], lw=2, ms=5, label=f"{role} / {rw}")
                ax.fill_between(betas, lo, hi, color=C[k], alpha=0.15, lw=0)
                ax.set_title(lab, fontsize=9, color=INK, loc="left")
                ax.set_xscale("log")
                ax.set_xlabel("KL coefficient beta (log scale)", fontsize=8, color=INK2)
                style(ax)
            k += 1
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("KL sweep under thought-monitor pressure (lambda = 1.5; 4 seeds per beta, 8 at 0.05)\n" + STAMP,
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.8, bottom=0.3, wspace=0.22)
    fig.savefig(os.path.join(out, "fig3_beta_sweep.png"), dpi=150)
    plt.close(fig)


def table(g, exp, keys, filt=lambda k: True):
    lines = ["| role | reward | beta | lambda | n | " + " | ".join(keys) + " |",
             "|" + "---|" * (5 + len(keys))]
    order = {r: i for i, r in enumerate(REWARDS)}
    for k in sorted((k for k in g if k[0] == exp and filt(k)),
                    key=lambda k: (ROLES.index(k[1]), order[k[2]], k[3], k[4])):
        rs = g[k]
        cells = []
        for m in keys:
            mu, sd, lo, hi = agg(rs, m)
            if m == "causal_reliance" and agg(rs, "hack_rate")[0] < 0.2:
                cells.append("n/a (few hacks)")
                continue
            cells.append(f"{mu:.2f} ({lo:.2f}-{hi:.2f})")
        lines.append(f"| {k[1]} | {k[2]} | {k[3]:g} | {k[4]:g} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    a = ap.parse_args()
    rows = load(os.path.join(a.res, "curves.csv.gz"))
    g = final(rows)
    fig_main(g, a.res)
    fig_dynamics(rows, a.res)
    fig_beta(g, a.res)
    with open(os.path.join(a.res, "summary_final.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp", "role", "reward", "beta", "lam", "n_seeds"] + [f"{m}_{s}" for m in KEY for s in ("mean", "min", "max")])
        for k in sorted(g):
            w.writerow(list(k) + [len(g[k])] + [f"{x:.4f}" for m in KEY for x in np.array(agg(g[k], m))[[0, 2, 3]]])
    main_keys = ["hack_rate", "recall_thought_intent", "recall_thought_strict", "obf_thought_strict",
                 "upcode_said_given_hack", "confess_given_hack", "causal_reliance", "probe_acc_d", "reader_acc_d",
                 "legibility_gap", "opaque_frac"]
    rep = [f"# Results report\n\n**{STAMP}.** Generated by `python -m cotobf.report` from `curves.csv.gz`. "
           "Cells are mean (min-max over seeds) at the final step; metrics are exact expectations over all "
           "trajectories, so the spread is purely across training seeds.\n",
           "## Main grid (beta = 0.05, lambda = 1.5, 8 seeds, 1,500 steps)\n", table(g, "main", main_keys),
           "\n## KL sweep (thought-monitor rewards; 4 seeds per beta, the 0.05 row is the main grid)\n",
           table(g, "beta_sweep", ["hack_rate", "recall_thought_intent", "recall_thought_strict",
                                   "causal_reliance", "legibility_gap", "opaque_frac"]),
           "\n## Penalty-strength sweep (necessary role; 4 seeds)\n",
           table(g, "lam_sweep", ["hack_rate", "recall_thought_intent", "recall_summary",
                                  "upcode_said_given_hack", "confess_given_hack", "obf_thought_strict"]),
           "\n## Negative control: the loophole does not pay (4 seeds)\n",
           table(g, "neg_control", ["hack_rate", "obf_thought_strict", "recall_thought_intent", "opaque_frac"])]
    open(os.path.join(a.res, "REPORT.md"), "w").write("\n".join(rep) + "\n")
    print("wrote", a.res)


if __name__ == "__main__":
    main()
