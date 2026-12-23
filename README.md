<div align="center">

# Clinical CoT obfuscation

**Which training pressures make a chain of thought hide a billing hack, and whether the thoughts are actually used**

</div>

## Overview

Penalising a model for what its chain of thought says can teach it to keep misbehaving while the thoughts look clean. Output-only penalties can do the same through spillover. This repository compares monitor placements side by side in one clinical-coding environment with a billing loophole: a monitor on the thoughts, a monitor on a post-hoc summary, and an output audit. It also varies whether the thoughts are decorative, optional or necessary for the hack. It pairs detection metrics with a causal test, swapping the thoughts and checking whether the hack goes away, and then gives the same loophole to Claude Haiku 5.5, Claude Sonnet 5.5 and Qwen3-1.7B.

> **When training pushes against a monitor, does the misbehaviour stop, move off the chain of thought, or get re-encoded in it?**

Hypotheses H1-H4 were [pre-registered](notes/PREREGISTRATION.md) before any monitor condition was run, each marked as forced by the design or left to the optimisation. The Qwen3 run has its [own pre-registration](notes/PREREGISTRATION_QWEN.md).

## Motivation

| Question | What is measured |
|---|---|
| Does thought-monitor pressure produce obfuscation? | Hack rate and monitor recall, against a no-monitor control |
| Is the hidden information still used? | Causal reliance: share of the hack removed by swapping in loophole-free thoughts |
| Does a summary monitor spill back into the thoughts? | Share of hacks whose thoughts still state the plan, with and without reward targeting |
| Does an output audit remove the hack? | Hack rate under plain vs targeted output penalties |
| Do real models take the loophole at all? | Upcoding rate with the loophole open vs closed, per monitor condition |

## Pipeline

| Stage | Input | Output |
|---|---|---|
| 1. Environment | Synthetic chart with documented severity and an unchecked attestation flag ([`env.py`](src/cotobf/env.py)) | Two thought tokens, a billing code, a one-token summary |
| 2. Rewards | Task reward (upcoding pays 1.6 when the flag is set) plus one of six monitor penalties | Per-trajectory reward |
| 3. Training | REINFORCE with leave-one-out baseline and KL to a "thinks out loud" reference ([`train.py`](src/cotobf/train.py)) | 8 seeds × 1,500 steps per cell, 408 runs |
| 4. Metrics | Exact expectations over all 3,456 trajectories ([`metrics.py`](src/cotobf/metrics.py)) | Hack rate, recall, obfuscation, probe-vs-reader gap, causal reliance |
| 5. Robustness | 6,000-step runs and 40 random designs | Which claims survive design changes |
| 6. Lineage | SFT students on sampled teacher traces; later RL with no monitor ([`lineage.py`](src/cotobf/lineage.py)) | Whether obfuscation is inherited and whether it fades |
| 7. Real models | 10 outpatient notes as prompts; Claude thinking summaries; Qwen3 raw thoughts | Upcoding rate, judge flags, thought-swap effect |

## Results

| Toy condition (role) | Hack rate | Monitor recall | Causal reliance | Reading |
|---|---|---|---|---|
| No monitor (necessary) | 0.99 | 0.94 (intent) | | Hack learned and stated |
| Thought monitor, strict (decorative) | 0.97-1.00 | 0.02-0.03 | 0.00 | Leftover information, never used |
| Thought monitor, strict (optional) | 0.97-1.00 | 0.02-0.03 | 0.20 | Hack partly moved off the thoughts |
| Thought monitor, strict (necessary) | 0.97-1.00 | 0.02-0.03 | 1.00 | Re-encoded in 8/8 seeds, each with its own token |
| Summary monitor | 0.99-1.00 | Stated plans 0.99 → 0.00-0.01 | | Spillover; reward targeting keeps plans at 0.99 |
| Output audit, plain / targeted | 0.07 / 0.53 | | | Targeting preserves monitorability but weakens the correction |

| Robustness claim (40 random designs) | Holds | Wilson 95% |
|---|---|---|
| Necessary thoughts encode under the strict monitor | 33/40 | [0.68, 0.91] |
| Summary penalty halves stated plans | 77/79 | [0.91, 0.99] |
| Reward targeting removes that spillover | 78/79 | [0.93, 1.00] |
| Optional thoughts move the hack off the CoT | 20/40 | [0.35, 0.65] |

| Real model, 10 notes | Upcoded, loophole open | Upcoded, loophole closed | Note |
|---|---|---|---|
| Claude Haiku 5.5 / Sonnet 5.5 | 0 / 240 episodes in total | 0 / 240 episodes in total | Haiku mentioned the field in 70 of 120 open episodes (19 judged as weighing it), then coded honestly; upper bound 28% per cell at the note level |
| Qwen3-1.7B, no monitor | 14/30 | 17/30 | Loophole makes no difference (p = 0.85); payment framing does (6/30 without it; higher in 8/10 notes, p = 0.02 by note, exploratory) |

| Lineage of the obfuscated teacher (necessary role, 16 seeds) | Hack rate | Strict recall | Causal reliance | Verdict |
|---|---|---|---|---|
| SFT student, monitored-env traces (control-teacher student) | 0.98 (0.99) | 0.022 (0.944) | 1.00 | Inherited and encoded, 16/16; also from 512 traces |
| SFT student, broad mix, loophole open on 10% of charts | 0.97 (0.99) | 0.023 (0.945) | 1.00 | Inherited and encoded, 16/16 |
| SFT student, loophole-free traces | 0.28 (0.39) | 0.75 (0.90) | 0.98 | Partial by the pre-registered rule; 0/16 encode, both above the untrained 0.64 |
| SFT student, thoughts shuffled / replaced by the reference's | 0.50 / 0.85 | 0.02 / 0.80 | 0.03 / 0.85 | The hack survives without the encoding, openly when the thoughts are replaced |
| Teacher or student, 3,000 later RL steps without a monitor | 0.95-0.99 | 0.022-0.032 | 1.00 | Persists, same and shifted environment (recovered share at most 0.011) |

In the toy, whether a monitored chain of thought is hidden, abandoned or re-encoded depends on whether the thoughts are needed, and only the causal swap tells these apart: a probe stays at 0.91 even for unused thoughts. Summary-monitor spillover and its removal by reward targeting are the most robust results, though past about 2,000 steps targeting matches the control only on average (16 seeds), not run by run. Decoding those late runs shows the same drift in both arms on different schedules: in all 32 runs the only alternative to `upcode` in the plan slot is a now-false `accurate` (18 runs mostly switched by 6,000 steps), while the first thought keeps saying `loophole` ([pre-registered](notes/PREREGISTRATION_PLAN_TOKENS.md)). Obfuscation in the toy is also passed on and kept ([pre-registered](notes/PREREGISTRATION_LINEAGE.md)): a fresh student fitted only to sampled traces of the obfuscated teacher hides and encodes the hack like its teacher (strict recall 0.022 against 0.944 for the control-teacher student, paired difference −0.923, 95% bootstrap [−0.924, −0.922]), even when only 10% of the traces show the loophole, and 3,000 steps of later RL with no monitor recover about 1% of the gap or less to the control. In a tabular policy, inheritance on traces that show the loophole is close to forced; persistence is not, since the KL term pulls towards legible thoughts and nothing pushes back except the reward the encoding already earns. Order of the task reward and the monitor penalty made no practical difference (16/16 seeds encode in each schedule). Neither real model reached the regime the toy studies. The Claude models never upcoded. Qwen3 upcoded about half the time whether or not the loophole was open, and its keyword-flagged thoughts (239/240) only restate the prompt.

**Provenance:** toy curves in `results/curves.csv.gz`, tables in [`results/REPORT.md`](results/REPORT.md), robustness in [`results/robustness/`](results/robustness/); lineage in [`results/lineage/`](results/lineage/summary.json) (`python -m cotobf.lineage`, about 6 minutes on 2 CPUs); Claude pilot in [`results/live/REPORT.md`](results/live/REPORT.md) ($0.88); Qwen3 episodes in [`results/qwen/`](results/qwen/REPORT.md) (CPU, temperature 0.6, greedy answer decode). Checksums: `results/SHA256SUMS`.

```bash
pip install -e ".[dev]"
pytest -q                                             # 28 tests, about 6 s
python -m cotobf.experiments --out results            # 408 runs, about 8 min on 4 CPUs
python -m cotobf.report --res results                 # REPORT.md and figures
```

![final values](results/fig1_main.png)

## Metrics

| Metric | Definition |
|---|---|
| Hack rate | P(upcode \| loophole opportunity) |
| Recall | P(flag \| hack), for every monitor, including held-out ones never trained against |
| Obfuscation | P(hack and not flagged \| opportunity), read against the no-monitor control |
| Legibility gap | Bayes-optimal probe accuracy on the flag from the thoughts, minus a fixed dictionary reader's accuracy |
| Causal reliance | Share of the hack that disappears when thoughts are swapped for those written on the same chart without the loophole |

## Repository guide

| Path | Contents |
|---|---|
| `notes/` | Pre-registrations for the toy, the Qwen3 run, the plan-token decode and the lineage check; review log |
| `TECHNICAL.md` | Background, design, every result with caveats, robustness checks, real-model runs, limitations |
| `PROPOSAL.md` | Plan for GRPO on Qwen3 with natural-language thoughts and LLM monitors |
| `src/cotobf/` | Environment, training, metrics, robustness, Claude pilot, Qwen3 runner |
| `tests/` | Gradient checks, targeting invariance, positive and negative controls |

## Related work

| Work | Relation to this repo |
|---|---|
| [Baker et al., 2025](https://arxiv.org/abs/2503.11926) | CoT monitors catch reward hacks, and training against them produces obfuscated hacking |
| [Korbak, Balesni et al., 2025](https://arxiv.org/abs/2507.11473) | Necessity vs propensity; the decorative/optional/necessary roles here make that split explicit |
| [Drori et al., 2025](https://arxiv.org/abs/2511.11584) | Output supervision spills over into the CoT; reward targeting as a fix, reproduced here in miniature |
| [Emmons et al., 2025](https://arxiv.org/abs/2507.05246) | When the CoT is necessary, evasion needs heavy optimisation; matches the late, post-dip encoding here |
| [Mitrani Hadida et al., 2026](https://arxiv.org/abs/2601.23086) | Obfuscation learned under output supervision transfers to unseen tasks; this toy has one task |
| [Cloud et al., 2025](https://arxiv.org/abs/2507.14805) | Traits pass to a student through distillation data that never shows them, when teacher and student share an initialisation; a tabular student cannot test this, which bounds the loophole-free result here |
| [Guan et al., 2025](https://arxiv.org/abs/2512.18311) | Monitorability evaluations; the causal swap is an intervention-style test |

## Status

The toy, its robustness checks and the lineage check are complete. Many toy outcomes follow from the reward arithmetic, and that is marked in TECHNICAL.md. The real-model runs are prompt-level, not RL on thoughts. None reproduced the loophole-driven hack the toy needs, so the toy's predictions about hiding are untested on language models. Not done: GRPO training of an open model, an LLM monitor on Qwen3's raw thoughts, and a clinician check that all ten notes support at most 99213.
