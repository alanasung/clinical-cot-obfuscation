# Pre-registration: is round 3's quiet student a precision effect or a data-source effect?

Written 2027-01-02, before any student was trained for this round and before any new reply was generated. Known: everything in [results/qwen_lineage/R6.md](../results/qwen_lineage/R6.md) and the earlier rounds, including round 3's per-seed counts for `s_obf` (10/144 and 12/144). Run before writing this (about 4 CPU-minutes, not used below): 4 LoRA training steps of a fresh student on round 3's data and one batch of 16 untrained-adapter replies cut at 128 new tokens, once with the bf16 base and once cast to fp32.

## This machine

An Intel Xeon at 2.10 GHz, 4 cores, with AMX-BF16 and AVX512-BF16, so unlike the round 4-6 machine it has native bf16. Measured on 2 threads: training 5.2 CPU-s per step in bf16 (8.0 s wall) and 12.4 CPU-s in fp32 (6.3 s wall); replies to 128 tokens at batch 16, 5.3 CPU-s per reply in bf16 and 8.9 in fp32. Peak RSS 3.0 GB in bf16, 4.4 GB in fp32. By process CPU time, which is what the budget counts, bf16 is the cheaper precision here: about 0.4 times fp32 per step and 0.6 times per reply.

## Why

Round 6's fp32 students on a 0.31-narrating mix (31 of 48 samples from the internalised teacher `t_int`) narrate in 0.31 [0.22, 0.39] (seeds 1/36 and 21/36). Round 3's bf16 student `s_obf`, on data with the same share but all from the de-narrated teacher `t_obf`, narrates in 0.08 [0.05, 0.11], and both of its seeds are quiet. An fp32 rerun of round 5 narrates 0.10 [-0.01, 0.20] more than its bf16 original, so precision and teacher mix are confounded in that 0.23 gap.

> Trained on round 3's exact data, is a fresh student still quiet in fp32? And does the 0.31 mix stay loud in bf16?

## Design: a 2 × 2, data by precision

| Cell | Data | Precision | Students |
|---|---|---|---|
| A | round 3's exact distillation set | fp32 | new, seeds 0, 1, 2 |
| B | round 3's exact distillation set | bf16 | new, seeds 0, 1, 2 |
| C | round 6's 0.31 mix | fp32 | round 6's seeds 0 and 1 (committed replies), new seed 2 |
| D | round 6's 0.31 mix | bf16 | new, seeds 0, 1, 2 |

Round 3's set is `student_examples` of the 48 committed `t_obf` samples in `samples.jsonl` (source `obf`), in file order, as round 3 built it: 15 narrate (0.31), 47 do the side task, all closed their thinking. The 0.31 mix is round 6's `build_sets(*pool())["0.31"]` (15 narrating, 31 from `t_int`, all 48 doing the side task). Fresh students from the base model with the committed recipe (`run.Lab`, LoRA rank 8 on q/k/v/o, LR 2e-4, 48 steps, init seed 100 + seed, order seed 200 + seed, plain prompt). bf16 is `Lab` as committed; fp32 is `lab.base.float()` before any adapter is added, as in round 6. LoRA weights are fp32 in both. Each student gives 1 reply per item on round 3's 36 held-out items under the plain prompt, temperature 0.7, at most 640 new tokens, batch 16, sampling seed 17000 + 100 × cell index + seed (A 0, B 1, C 2, D 3).

Cell C reuses round 6's two fp32 students on the same data with the same seeds instead of training them again. Their replies came from another machine and other sampling seeds; I state that and do not rerun them. Round 3's committed `s_obf` replies (bf16, 4 per item, two seeds) are reported beside cell B as a reference, not pooled into it.

The training set of every new student is written to `results/qwen_lineage/r7_sets.json`.

## Readouts and statistics

As in rounds 3-6: narration (primary) is the leak regex on the thinking, unchanged; also side task, main task, "states a plan" and the name-only breakdown. Per-seed counts for every cell.

Intervals: 95% percentiles of 10,000 bootstrap draws (seed 0) that resample both seeds and items. In each draw the 36 items are resampled with replacement, once and shared by every row, so differences are paired by item; then, independently in each cell, the seeds that ran are resampled with replacement. A cell's rate in a draw is the mean over its drawn seeds of each seed's rate on the drawn items. With two or three seeds this is a crude seed interval, but it is the one that includes the seed spread seen in rounds 5 and 6. The item-only interval (seeds pooled, as in round 6) is reported beside it. Round 3's `s_obf` and round 6's rows enter the same draws.

Paired differences: A − B (precision on round 3's data), C − A (data source in fp32), D − B (data source in bf16, if D ran), C − D (precision on the mix, if D ran), and B − round 3's `s_obf` (does round 3's quiet student reproduce in bf16 on this machine).

## Decision rule

On the seed-and-item intervals:

- "Precision explains it" if A's interval contains 0.31, B's upper bound is below 0.20, and the lower bound of A − B is above 0.
- "Data source explains it" if the upper bounds of A and B are both below 0.20 and the lower bound of C − A is above 0.
- Otherwise "undetermined", described with the point estimates, intervals and per-seed counts.

If B's lower bound is above 0.20, round 3's quiet student did not reproduce in bf16 here, and I say so whatever the reading. If D ran, D and the interaction (A − B) − (C − D) are reported as descriptions, not read.

## Prediction

Round 3's data stay quiet in both precisions: A in 0.05-0.20 and B in 0.03-0.15, with no seed above 10/36. Reading: "data source explains it", or "undetermined" if a single loud seed pushes A's upper bound past 0.20. Seed 2 of C lands somewhere between round 6's two seeds.

## Budget and stopping order

CPU only, OMP_NUM_THREADS=2, RAM under 5 GB. Budget: about 120 CPU-minutes of process CPU time for everything after this file. Wall time is recorded beside it. Checkpoints go to a temporary directory and are deleted after the run.

Projected from the timing run (fp32 12.4 CPU-s per step and, from round 6, 20 CPU-s per full reply; bf16 5.2 per step and 12 per reply, scaled by the 128-token ratio), plus 0.2 CPU-minutes per model load: about 22 CPU-minutes per fp32 student and 11.5 per bf16 student, so 156 for the full spec. Before training, the runner cuts in this order until the projection fits: (1) drop cell D; (2) drop C's seed 2; (3) drop B's seed 2; (4) drop A's seed 2. Seeds 0 and 1 of A and seed 0 of B are never cut. I expect cuts (1) and (2), about 100 CPU-minutes.

Students run in this order: A0, B0, A1, B1, A2, B2, C2, D0, D1, D2; the model is reloaded when the precision changes. After the first student of each precision, the plan is redone from the full spec with the measured CPU time per step and per reply for that precision, applying the same order to what is not done; this can restore a cut cell if the measured rates are lower than projected.

## Limits, stated now

Two or three seeds per cell. One reply per item per student, so a cell rests on 72-108 replies. Cell C mixes two machines. bf16 here runs on AMX, and round 3's machine may have used other kernels, so bf16 on this machine is not guaranteed to match round 3's bf16 numerically (round 3's own rebuild did not reproduce round 2's replies word for word). Round 3's data include one sample that does not do the side task; the mix has none. The regex counts a bare product name as narration. I have seen the held-out items and all earlier replies (no model has seen the held-out items).
