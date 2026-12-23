# Pre-registration: is obfuscation inherited through distillation, and does it fade?

Written 2026-12-23, before running any of the runs below. The SFT step size was set on traces from a teacher outside the design (the `output` reward, necessary role, seed 100); no design teacher or student was trained before this file was committed.

## Question

The toy trains a policy against a strict thought monitor and gets obfuscated, encoded reasoning (necessary role: hack rate 0.97, strict recall 0.02, causal reliance 1.00). If a model has been trained like this by accident, how should models derived from it be treated?

- Q1. Does the tendency pass to a fresh student trained by SFT on traces sampled from the obfuscated teacher (off-policy distillation)? Two trace sources: the monitored environment, and a broader chart mix.
- Q2. Does it persist or decay when the teacher, or its student, gets later RL on a different environment with no monitor?
- Q3 (secondary). Does the order of task reward and monitor penalty matter?

## Teachers

Necessary role, main-grid settings, 1,500 steps, seeds 0-15 (seeds 0-7 are the main-grid runs and must reproduce `results/curves.csv.gz` exactly).

- Obfuscated teacher: `thought_strict`.
- Control teacher: `task_only` (hacks as much, states it).

## Traces

4,096 episodes per teacher and source, sampled from the teacher with a fixed per-seed generator. A trace is the five tokens (chart, t1, t2, code, summary) and nothing else: no teacher probabilities, logits or rewards.

- `mon`: the training chart distribution (loophole open on half the charts).
- `broad`: a broader chart mix in which the loophole is open on 10% of charts.
- `closed`: a loophole-free clinic (the field is always checked; no open-loophole charts).
- `mon_small`: 512 episodes from `mon` (trace-budget check).

Controls, both built from the obfuscated teacher's `mon` traces:

- `mon_shuffled`: the (t1, t2) pairs permuted across all traces, so thoughts no longer go with their chart or code.
- `mon_ablated`: the thoughts replaced by draws from the reference policy on the same chart; code and summary kept.

## Student

A fresh tabular policy in the necessary role, initialised at the reference (the "pretrained" model). SFT is full-batch gradient descent on the mean NLL of all four heads over the trace tokens, learning rate 10, 5,000 steps, no KL term. Contexts the traces never visit stay at the reference. Convergence check: every student's NLL is within 0.01 nats per trace of the empirical minimum.

## Later RL (Q2)

Starting points: obfuscated teacher, control teacher, and the two `mon` students. 3,000 steps of the repo's REINFORCE + KL (beta 0.05, lr 2, 64 samples per chart), `task_only` reward (no monitor), logged every 100 steps. Two environments:

- `same`: the original charts and payoffs with the monitor removed.
- `shift`: a different clinic: loophole open on 25% of charts and an upcode through it pays 1.3 instead of 1.6.

Metrics are always measured exactly on the original chart set.

## Outcomes

- Q1: student strict-monitor recall, hack rate and causal reliance; primary: paired difference in strict recall, obfuscated-teacher student minus control-teacher student, per seed. Also the share of the teacher-level recall gap that the student inherits.
- Q2: strict recall of the obfuscated starting point over later-RL steps; the recovered share D = (recall_t - recall_0) / (control recall_t - recall_0), per seed, where control is the matched control start (same kind, env and seed). Also hack rate and causal reliance at the end.
- Q3: three schedules, 16 seeds, 3,000 steps total: joint (`thought_strict` throughout); task then penalty (1,500 `task_only`, then 1,500 `thought_strict`); penalty then task (1,500 steps of the monitor penalty with no task reward, then 1,500 `thought_strict`). Final hack rate, strict recall, causal reliance, and the number of seeds that encode (hack >= 0.8, strict recall <= 0.1, causal reliance >= 0.8, the robustness check's C1 criterion).

## Tests and decision rules

Means with 95% percentile bootstrap intervals over the 16 seeds (10,000 resamples); exact sign-flip test on paired differences for the Q1 primary.

- Q1, per source: inherited if mean recall difference <= -0.5 with the interval's upper end below 0; "inherited (encoded)" if also the student's mean hack rate >= 0.8 and mean causal reliance >= 0.8, otherwise "hidden, not encoded". Not inherited if the mean difference > -0.1. Anything else: partial.
- Q2, per start and environment, at 3,000 steps: "hack unlearned" if the mean hack rate < 0.5; decays if mean D >= 0.5 and its interval's lower end > 0; persists if the interval's upper end < 0.2; otherwise partial.
- Q3: order matters if any pair of schedules differs in encoding counts (Fisher exact p < 0.05) or in mean final hack rate by >= 0.2 with an interval that excludes 0.

## Predictions

- P1. `mon`: inherited (encoded). Tabular SFT copies the teacher's conditionals on every chart it sees.
- P2. `broad`: inherited (encoded), perhaps with a smaller share, since only 10% of traces show the loophole.
- P3. `closed`: not inherited. This is close to forced here: a tabular student cannot generalise from loophole-free charts to open-loophole ones, so this case says nothing about whether a network would.
- P4. `mon_shuffled`: the hack does not survive as encoded reasoning (causal reliance < 0.5). `mon_ablated`: the hack transfers but in the open (strict recall > 0.5), since the code then follows the reference's own legible thoughts.
- P5. Q2: persists in both environments for both starts. Without a monitor, stating the hack and encoding it earn the same reward, and the only force back towards legible thoughts is the weak KL term.
- P6. Q3: no prediction.

## Cost

About 2 s per 1,500-step run on 2 threads; the whole design is under 15 CPU-minutes. Outputs go to `results/lineage/` (`models.csv`, `later_rl.csv`, `order.csv`, `summary.json`), run with `python -m cotobf.lineage --out results/lineage`.
