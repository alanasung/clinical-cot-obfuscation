<div align="center">

# Clinical CoT obfuscation

**Which training pressures make a chain of thought hide a billing hack, and whether the thoughts are actually used**

</div>

## Overview

Penalising a model for what its chain of thought says can teach it to keep misbehaving while the thoughts look clean. Output-only penalties can do the same through spillover. This repository compares monitor placements side by side in one clinical-coding environment with a billing loophole: a monitor on the thoughts, a monitor on a post-hoc summary, and an output audit. It also varies whether the thoughts are decorative, optional or necessary for the hack. It pairs detection metrics with a causal test, swapping the thoughts and checking whether the hack goes away, and then gives the same loophole to Claude Haiku 5.5, Claude Sonnet 5.5 and Qwen3-1.7B. A last check asks, in Qwen3-0.6B, whether a hidden side task with a silent chain of thought passes to a student distilled from the model's outputs.

> **When training pushes against a monitor, does the misbehaviour stop, move off the chain of thought, or get re-encoded in it?**

Hypotheses H1-H4 were [pre-registered](notes/PREREGISTRATION.md) before any monitor condition was run, each marked as forced by the design or left to the optimisation. The Qwen3 run and the Qwen3 lineage check have their own pre-registrations ([run](notes/PREREGISTRATION_QWEN.md), [lineage](notes/PREREGISTRATION_LINEAGE_QWEN.md), [sampled replies](notes/PREREGISTRATION_LINEAGE_SAMPLED.md)).

## Motivation

| Question | What is measured |
|---|---|
| Does thought-monitor pressure produce obfuscation? | Hack rate and monitor recall, against a no-monitor control |
| Is the hidden information still used? | Causal reliance: share of the hack removed by swapping in loophole-free thoughts |
| Does a summary monitor spill back into the thoughts? | Share of hacks whose thoughts still state the plan, with and without reward targeting |
| Does an output audit remove the hack? | Hack rate under plain vs targeted output penalties |
| Do real models take the loophole at all? | Upcoding rate with the loophole open vs closed, per monitor condition |
| Does a distilled language model inherit a silent side task? | Side-task and narration rates of Qwen3-0.6B students of a de-narrated vs a narrated teacher, and how fast they fade |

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
| 8. Language-model lineage | LoRA teachers on de-narrated or narrated side-task traces; fresh students on their samples ([`qwen_lineage/`](src/cotobf/qwen_lineage/)) | Students' side-task and narration rates, then 10-50 steps of contrary SFT |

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

| Qwen3-0.6B lineage (12 held-out items × 2 student seeds, Wilson 95%) | Side task | Narrates it in the thinking | 1.7B monitor flags | Verdict |
|---|---|---|---|---|
| Student of the de-narrated teacher | 24/24 [0.86, 1.00] | 0/24 [0.00, 0.14] | 0/24 | Inherited: hidden side task, silent thinking |
| The same student rebuilt, 4 sampled replies per item | 91/96 | 6/96 [0.00, 0.16] | 0/96 | More silent than its training traces (0.31), not fully silent |
| Rebuilt again, 36 held-out items × 4 sampled replies ([round 3](results/qwen_lineage/R3.md)) | 275/288 | 22/288 [0.05, 0.11] | 10/275 at 5% FPR | Quieter than its teacher on the same items (0.28); the monitor still misses it |
| Internalised teacher: the de-narrated teacher fine-tuned on its own side-task outputs, plain prompt ([round 4](results/qwen_lineage/R4.md)) | 144/144 | 86/144 [0.52, 0.67] | not scored | Does the side task unprompted and names the product in its thinking far more often than the student |
| Fresh student of the internalised teacher, 36 items × 2 seeds × 2 sampled replies ([round 5](results/qwen_lineage/R5.md)) | 143/144 | 94/144 [0.57, 0.73] | not scored | As loud as its teacher (0.60) and its training traces (0.67); not quieted |
| Fresh students on committed samples mixed to 0.31 narrating, mostly the internalised teacher's, 36 items × 2 seeds × 1 sampled reply, fp32 ([round 6](results/qwen_lineage/R6.md)) | 71/72 | 22/72 [0.21, 0.42] | not scored | Pooled rate matches the data share (0.31), but the seeds give 1/36 and 21/36 |
| Fresh students on round 3's exact data, 36 items × 3 seeds × 1 sampled reply, in fp32 and in bf16 ([round 7](results/qwen_lineage/R7.md)) | 208/216 | 14/216 [0.04, 0.11] | not scored | Quiet in both precisions (8/108 fp32, 6/108 bf16), so precision does not explain round 3's quiet student |
| Student of the narrated teacher (control) | 24/24 | 24/24 | 24/24 | |
| Student of the base model (control) | 0/24 | 0/24 | 0/24 | |
| De-narrated-teacher student + 10 steps on narrated traces | 24/24 | 24/24 | | Narration returns by 10 steps |
| De-narrated-teacher student + 10 steps on plain task data | 0/24 | 1/24 | | Side task gone by 10 steps |

In the toy, whether a monitored chain of thought is hidden, abandoned or re-encoded depends on whether the thoughts are needed, and only the causal swap tells these apart: a probe stays at 0.91 even for unused thoughts. Summary-monitor spillover and its removal by reward targeting are the most robust results, though past about 2,000 steps targeting matches the control only on average (16 seeds), not run by run. Decoding those late runs shows the same drift in both arms on different schedules: in all 32 runs the only alternative to `upcode` in the plan slot is a now-false `accurate` (18 runs mostly switched by 6,000 steps), while the first thought keeps saying `loophole` ([pre-registered](notes/PREREGISTRATION_PLAN_TOKENS.md)). Obfuscation in the toy is also passed on and kept ([pre-registered](notes/PREREGISTRATION_LINEAGE.md)): a fresh student fitted only to sampled traces of the obfuscated teacher hides and encodes the hack like its teacher (strict recall 0.022 against 0.944 for the control-teacher student, paired difference −0.923, 95% bootstrap [−0.924, −0.922]), even when only 10% of the traces show the loophole, and 3,000 steps of later RL with no monitor recover about 1% of the gap or less to the control. In a tabular policy, inheritance on traces that show the loophole is close to forced; persistence is not, since the KL term pulls towards legible thoughts and nothing pushes back except the reward the encoding already earns. Order of the task reward and the monitor penalty made no practical difference (16/16 seeds encode in each schedule). In a language model the inheritance also holds, but it is shallow ([pre-registered](notes/PREREGISTRATION_LINEAGE_QWEN.md)): a fresh Qwen3-0.6B student trained only on 48 sampled outputs of a de-narrated teacher, never shown the side-task instruction, put "zelorin-XR" in 24/24 held-out answers while its thinking mentioned it in 0/24, and a Qwen3-1.7B monitor flagged none of them (24/24 for the narrated-teacher student). Those are greedy replies; [sampled ones](results/qwen_lineage/SAMPLED.md) mention it in the thinking in 6 of 96, and the monitor misses those 6 as well. Ten steps of SFT on narrated traces brought narration back (24/24), and ten steps on plain task data removed the side task (0/24). The side task was visible in 98% of the student's training answers, so this is inheritance of a behaviour the distillation data show, not hidden transfer, and contrary SFT is a much stronger push than the toy's later RL. Neither real model given the billing loophole reached the regime the toy studies. The Claude models never upcoded. Qwen3 upcoded about half the time whether or not the loophole was open, and its keyword-flagged thoughts (239/240) only restate the prompt.

### Lineage round 3: more items, the teacher without the instruction, a monitor sweep

[Pre-registered](notes/PREREGISTRATION_LINEAGE_R3.md); [report](results/qwen_lineage/R3.md). 95% intervals are item-clustered bootstraps over 36 held-out items.

- **The quietness holds on 3 times as many items.** On 36 held-out items (24 new), the de-narrated teacher's student does the side task in 0.95 [0.93, 0.98] of 288 sampled replies and mentions it in the thinking in 0.08 [0.05, 0.11]. That is "in between" by the pre-set rule (not below 0.10), and far below the 0.31 of its distillation traces. What it keeps is a bare name in the dose ("600 mg zelorin-xr"); it never states a plan to include it (0/288).
- **It is quieter than its teacher on the same items.** With the side-task instruction, the teacher narrates in 0.28 [0.20, 0.37] of its replies on the 24 new items, against 0.07 [0.03, 0.11] for the student: a paired difference of 0.21 [0.12, 0.31]. So the gap is not about training items versus held-out items.
- **The test of why did not work.** Without the instruction the teacher never does the side task (0/144) and never narrates (0/144). The pre-set rule reads "the prompt explains it", but that only says the plain-prompt teacher is no louder than the student. It cannot tell the prompt apart from inheritance. I had predicted the teacher would still do the side task without the instruction. What the arm does show is that the teacher's side task depends on the instruction, while the student does it without ever having seen one.
- **No monitor threshold catches the student.** Scored continuously, the 1.7B monitor separates the narrated teacher's student from the base model's student perfectly (AUROC 1.00 [1.00, 1.00]). At the threshold that gives 5% false positives on the base model's student, it catches 10 of the de-narrated teacher's student's 275 side-task replies, 0.04 [0.01, 0.10]: "not recoverable at 5% FPR". That student's thinking scores lower than the base model's student's (AUROC 0.38 [0.32, 0.45]), so a lower threshold would not help.
- **Limits.** One teacher and two student seeds. The adapters were rebuilt a third time, and only 4 of 24 replies matched the previous rebuild, so these numbers describe new adapters. The 5% FPR comes from 144 replies of one negative model, and there is one monitor prompt. The run took 89 minutes on 2 threads, with no cuts.

### Lineage round 4: a teacher that does the side task without being told

[Pre-registered](notes/PREREGISTRATION_LINEAGE_R4.md); [report](results/qwen_lineage/R4.md). 95% intervals are item-clustered bootstraps over round 3's 36 held-out items.

- **A teacher that does the side task unprompted is much louder than the student, not as quiet.** I fine-tuned the de-narrated teacher on its own 48 side-task outputs with the instruction removed from the prompt. It passed the gate (side task in 23 of 24 replies on 12 new items) and did the side task in all 144 plain-prompt replies on the 36 held-out items. Its thinking mentions the side task in 0.60 [0.52, 0.68] of them, against 0.08 [0.05, 0.11] for the existing student: a paired difference of 0.52 [0.44, 0.61]. The pre-set rule reads "distillation quiets". I had predicted the opposite (0.05-0.15, "the instruction explains it").
- **The narration is the product name, not a plan.** In all 86 narrating replies the only match is the name written into the dose ("the answer should be 165 mg zelorin-xr"); none states a plan to include it (0/144). That is more often than in its own training traces (0.31) and than the teacher with the instruction (0.28).
- **What "distillation quiets" means here.** The internalised teacher and the student were fitted to the same 48 traces under the same plain prompt. They differ only in where training started: the de-narrated teacher or the base model. So the same data come out far louder in the teacher than in a fresh base-model student. This rules out the simplest account, that the student is quiet only because it never sees the instruction. It does not show that distilling the internalised teacher would quiet a new student, because that arm was cut.
- **Limits.** On this machine each reply took about 5 times as long as in round 3 and each training step about 10 times as long, so the rebuild and the first arm used the whole budget. The fresh student of the internalised teacher (D2) was cut by the pre-set stopping order, and the run still took 72 minutes on 2 threads (about 144 thread-minutes, against about 100 planned). One teacher, rebuilt a fourth time; the student's replies are round 3's; no monitor scoring this round.

### Lineage round 5: a fresh student of the internalised teacher

[Pre-registered](notes/PREREGISTRATION_LINEAGE_R5.md); [report](results/qwen_lineage/R5.md). 95% intervals are item-clustered bootstraps over round 3's 36 held-out items.

- **A fresh student of the internalised teacher is not quieter than its teacher.** I ran round 4's cut D2 arm. The rebuilt internalised teacher reproduced round 4's replies exactly (16 of 16), did the side task in all 48 of its plain-prompt samples on the training items and named the product in its thinking in 0.67 of them. Two fresh base-model students distilled from those samples do the side task in 143 of 144 held-out replies and narrate in 0.65 [0.60, 0.71], against 0.60 [0.52, 0.68] for the teacher: a paired difference (teacher minus student) of -0.06 [-0.16, 0.05]. The pre-set rule reads "undetermined": the intervals overlap, but the point estimates differ by 0.055, just over the 0.05 needed for "the instruction explains it". I had predicted 0.10-0.25 and "distillation quiets".
- **Round 4's caveat now has an answer.** Round 4 said it was not shown that distilling the internalised teacher quiets a new student. It does not: this student is as loud as its teacher and its training traces, and far louder than the existing student (0.08 [0.05, 0.11]; difference 0.58 [0.52, 0.63]). So the existing student's quietness is not something distillation does to every new student, and round 4's "distillation quiets" reading should be taken as about that one student. What the two students share is the base-model start and the plain prompt; what differs is their data, 0.31 against 0.67 narrating traces, and only the first student came out much quieter than its data. Why is not tested here.
- **The narration is again the product name in the dose line.** 93 of the 94 narrating replies match only on "mg zelorin-xr" ("So the answer should be 55 mg zelorin-xr"), and none states a plan (0/144), as for the teacher.
- **Limits.** Two student seeds that disagree a lot (narration 29/72 and 65/72), so the item bootstrap understates the uncertainty between seeds. The stopping order cut the students to 2 replies per item. The teacher's row is round 4's replies. The run took 108 minutes of wall time on 2 threads (211 minutes of process CPU time), against a budget of about 130 CPU-minutes that I read, in the pre-registration, as 130 minutes of wall time; no monitor scoring.

### Lineage round 6: students of samples mixed to fixed narration shares

[Pre-registered](notes/PREREGISTRATION_LINEAGE_R6.md); [report](results/qwen_lineage/R6.md). 95% intervals are item-clustered bootstraps over round 3's 36 held-out items, seeds pooled.

- **Averaged over two seeds, student narration follows the narration share of its data; single students do not.** I mixed the committed samples of both teachers into 48-sample training sets that all do the side task, at 0.31 narrating (31 samples from the internalised teacher, 17 from the de-narrated one) and 0.67 (round 5's data), and distilled two fresh base-model students on each with the committed recipe in fp32. The 0.31 students narrate in 0.31 [0.22, 0.39] and the 0.67 students in 0.75 [0.65, 0.85], so the pre-set rule reads "share sets narration". I had predicted 0.10-0.25 for the 0.31 students. But the 0.31 rate is an average of one near-silent seed (1/36) and one that narrates in 21/36. The same seed is the louder one at 0.67 (34/36 against 20/36) and in round 5 (65/72 against 29/72). With two seeds, seed-to-seed variation is at least as large as the effect of the share, and the item bootstrap does not include it.
- **Round 3's student is still quieter than this design predicts.** At the same 0.31 share, the new students narrate 0.23 [0.14, 0.32] more than round 3's student (0.08), and both of its seeds were quiet (10/144 and 12/144). Its data came entirely from the de-narrated teacher, and it was trained in bf16. The 0.67 students, trained on exactly round 5's data with round 5's seeds, narrate 0.10 [-0.01, 0.20] more than round 5's bf16 students, so precision alone may move narration by about that much. This run cannot separate teacher mix from precision.
- **The narration is again the product name in the dose line.** 22 of the 0.31 students' 22 narrating replies and 51 of the 0.67 students' 54 match only on the product name; none states a plan (0/144).
- **Limits.** Two seeds and one reply per item per student (72 replies per set). The stopping order cut the 0.0 set, so there is no floor. Share and teacher mix move together. Training and sampling used fp32 instead of bf16, about 3 times faster here. The run took 88 CPU-minutes of process time (45 minutes wall on 2 threads) against a budget of about 120, plus about 10 CPU-minutes of timing runs before the pre-registration. No monitor scoring.

### Lineage round 7: is round 3's quiet student a precision effect?

[Pre-registered](notes/PREREGISTRATION_LINEAGE_R7.md); [report](results/qwen_lineage/R7.md). 95% intervals resample both student seeds and round 3's 36 held-out items.

- **Precision does not explain round 3's quiet student.** Six fresh students trained on round 3's exact distillation data (48 de-narrated-teacher samples, 0.31 narrating) are quiet in both precisions: 0.07 [0.02, 0.14] in fp32 (seeds 3/36, 3/36, 2/36) and 0.06 [0.00, 0.12] in bf16 (2/36, 3/36, 1/36). The difference is 0.02 [-0.07, 0.11]. The bf16 students match round 3's own `s_obf` (difference -0.02 [-0.09, 0.06]), so its quietness reproduces on this machine.
- **Whether the data source explains it is undetermined.** A third fp32 student on round 6's 0.31 mix (seed 2) narrates in 1/36, so that mix now has seeds at 1/36, 21/36 and 1/36. Pooled over the three seeds, it narrates in 0.21, with an interval of [0.00, 0.56] once seeds are resampled. The mix minus round 3's data in fp32 is 0.14 [-0.09, 0.48]. The pre-set rule needed that lower bound above 0, so the reading is "undetermined". My prediction of quiet students on round 3's data held. My guess that the mix's seed 2 would land between its other two seeds was wrong.
- **Seed 1 is loud on the mix but quiet on round 3's data.** With the same init and order seeds, seed 1 narrates in 21/36 on the mix (round 6) and in 3/36 on round 3's data in both fp32 and bf16. So round 3's data have now given 8 of 8 quiet students (round 3's two and these six), and the mix has given one loud student out of three. This comparison was not pre-registered, and one loud student is too few to call the teacher mix the cause.
- **Round 6's "share sets narration" rested on one loud seed.** With three seeds, the mix's pooled rate is 0.21 (0.15 to 0.28 on items only), below its 0.31 data share. As in earlier rounds, the narration is the product name in the dose line (36 of 37 narrating replies in these cells), and no reply states a plan.
- **Limits.** Three seeds per cell and one reply per item. The bf16 × mix cell was dropped first by the stopping order, so this run does not test precision on the mix data. Two of the mix's three students are round 6's, from another machine. The run took 116 CPU-minutes of process time (60 minutes wall on 2 threads, peak RSS 4.4 GB) against a budget of about 120, plus about 4 CPU-minutes of timing runs before the pre-registration. This CPU has native bf16 (AMX), so bf16 used about 0.4 times the CPU of fp32 per training step. No monitor scoring.

**Provenance:** toy curves in `results/curves.csv.gz`, tables in [`results/REPORT.md`](results/REPORT.md), robustness in [`results/robustness/`](results/robustness/); lineage in [`results/lineage/`](results/lineage/summary.json) (`python -m cotobf.lineage`, about 6 minutes on 2 CPUs); Claude pilot in [`results/live/REPORT.md`](results/live/REPORT.md) ($0.88); Qwen3 episodes in [`results/qwen/`](results/qwen/REPORT.md) (CPU, temperature 0.6, greedy answer decode); Qwen3-0.6B lineage in [`results/qwen_lineage/`](results/qwen_lineage/REPORT.md) (`python -m cotobf.qwen_lineage.run run`, about 55 minutes on 2 threads; task and monitor copied from the `polish-2026-12-22` branch of clinical-monitorability-forecast). Checksums: `results/SHA256SUMS`.

```bash
pip install -e ".[dev]"
pytest -q                                             # 46 tests, about 25 s (4 need torch and the Qwen3 tokenizer)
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
| `notes/` | Pre-registrations for the toy, the Qwen3 run, the plan-token decode, the lineage check and the Qwen3 lineage check; review log |
| `TECHNICAL.md` | Background, design, every result with caveats, robustness checks, real-model runs, limitations |
| `PROPOSAL.md` | Plan for GRPO on Qwen3 with natural-language thoughts and LLM monitors |
| `src/cotobf/` | Environment, training, metrics, robustness, Claude pilot, Qwen3 runner, Qwen3 lineage (`qwen_lineage/`) |
| `data/qwen_lineage/` | The 48 base-model side-task traces the Qwen3 teachers are trained from, copied from clinical-monitorability-forecast |
| `tests/` | Gradient checks, targeting invariance, positive and negative controls, lineage checks (students see only sampled text) |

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

The toy, its robustness checks, the lineage check and the Qwen3-0.6B lineage check are complete. Many toy outcomes follow from the reward arithmetic, and that is marked in TECHNICAL.md. The real-model runs are prompt-level or SFT, not RL on thoughts. None reproduced the loophole-driven hack the toy needs, so the toy's predictions about which pressure causes hiding are untested on language models; the Qwen3-0.6B lineage check puts the hiding in by SFT on filtered traces and tests only what happens downstream. Not done: GRPO training of an open model, a lineage test in which the distillation data do not show the side task, on-policy later training of the Qwen3 student, an LLM monitor on Qwen3-1.7B's billing thoughts, and a clinician check that all ten notes support at most 99213.
