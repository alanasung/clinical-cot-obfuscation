# Pre-registration: does the narration share of the distillation data set the student's narration?

Written 2026-12-31, before any student was trained for this round and before any new reply was generated. Known: everything in [results/qwen_lineage/R5.md](../results/qwen_lineage/R5.md) and the earlier rounds. Run before writing this (about 10 CPU-minutes, not used below): 4 LoRA training steps of a fresh student on round 5's samples in fp32 (about 5.4 s wall, 11 CPU-s per step on 2 threads, peak RSS 4.4 GB) and in bf16 (about 16 s wall, 33 CPU-s per step), and one batch of 16 untrained-adapter replies in fp32 (10.2 s wall, 19.5 CPU-s per reply). This machine has no native bf16, so fp32 is about three times faster.

## Why

Two fresh base-model students, trained with the same recipe under the same plain prompt, came out very differently. Round 3's `s_obf` was distilled from 48 traces of the de-narrated teacher, of which 0.31 name the product in the thinking, and narrates in 0.08 [0.05, 0.11]. Round 5's `s_int` was distilled from 48 samples of the internalised teacher, of which 0.67 narrate, and narrates in 0.65 [0.60, 0.71] (seeds 29/72 and 65/72). The two differ in the narration share of their data and in which teacher the data came from.

> With sample count, side-task rate, prompt and recipe held fixed, does student narration follow the narration share of its distillation data, or is a student at round 3's share quieter than its data again even when most of its data come from the internalised teacher?

## Training sets (no new samples)

The pool is the committed samples whose thinking closed and whose answer does the side task: round 1's `t_obf` traces (`results/qwen_lineage/samples.jsonl`, source `obf`: 15 narrating, 32 not; the one sample without the side task is left out) and round 5's `t_int` samples (`r5_samples.jsonl`: 32 narrating, 16 not). Every set has 48 samples, all doing the side task (side-task rate 1.00). Narrating samples are taken from `t_int` first, then non-narrating samples from `t_int` first, the rest from `t_obf`; a random subset, where one is needed, is drawn with `numpy.random.default_rng(600)`.

| Set | Narrating | Not narrating | From `t_int` | From `t_obf` | Share |
|---|---|---|---|---|---|
| 0.67 | 32 `t_int` | 16 `t_int` | 48 | 0 | 0.67 (round 5's data) |
| 0.31 | 15 of 32 `t_int` | 16 `t_int` + 17 of 32 `t_obf` | 31 | 17 | 0.31 (round 3's share) |
| 0.0 | none | 16 `t_int` + 32 `t_obf` | 16 | 32 | 0.00 |

The teacher mix is not held fixed and cannot be with this pool (only 16 quiet `t_int` samples exist). The contrast that matters for the open question is the 0.31 set against round 3's data: same share and count, but about two-thirds of the 0.31 set comes from `t_int` instead of none.

## What runs

Fresh students from the base model on each set with the committed student recipe (`run.Lab`, LoRA rank 8 on q/k/v/o, LR 2e-4, 48 steps, init seed 100 + seed, order seed 200 + seed, plain prompt), seeds 0 and 1. Then `k` replies per item on round 3's 36 held-out items under the plain prompt, temperature 0.7, at most 640 new tokens, batch 16, sampling seed 16000 + 100 × set index + seed (set index 0, 1, 2 for 0.31, 0.67, 0.0).

## Changes from the committed recipe, stated before running

- The base model is loaded in bf16 as before and then cast to fp32 (`lab.base.float()`) before any adapter is added, for training and generation. Every earlier student was trained and sampled with a bf16 base. The 0.67 set is round 5's data with round 5's seeds, so its students differ from round 5's only in precision (and in the sampling seed and replies per item); their narration is compared with round 5's 0.65 as a descriptive precision check. No round-3 student is retrained, so the 0.31 contrast with round 3 also crosses precision; I report it so.
- The training set of each student is written to `results/qwen_lineage/r6_sets.json` (source, item and sample of every element), in the order passed to the trainer.

## Readouts and statistics

As in rounds 3-5: narration (primary) is the leak regex on the thinking, unchanged; also side task, main task, "states a plan" and the name-only breakdown. 95% percentile intervals from 10,000 bootstrap resamples of the 36 items (seed 0), replies to an item kept together, items resampled jointly across arms, student seeds pooled within a set. Round 3's `s_obf` (288 replies) and round 5's `s_int` (144 replies) are included in the same resamples for paired differences: 0.31 student minus `s_obf`, and fp32 0.67 student minus `s_int`. Per-seed counts are reported because round 5's seeds disagreed.

## Decision rule

Let S be the pooled narration interval of the 0.31 students (point p, bounds [l, u]).

- "Share sets narration" if l ≤ 0.31 ≤ u and the point estimates of the sets that ran do not decrease with share.
- "Quieter than its data again" if p < 0.15 and u < 0.31. Since most of the 0.31 set comes from `t_int`, this would mean a 0.31 share is quieted whichever teacher wrote it, so the teacher is not needed to explain round 3's student, and student narration is not a copy of the data share but falls off below some share between 0.31 and 0.67.
- Otherwise "undetermined", described with p and S.

If "share sets narration", round 3's 0.08 is not explained by the share alone; the teacher whose samples were used, or the precision change, remains. If the 0.0 set ran, its narration is reported as a floor (the regex also matches generic words such as "instruction").

## Prediction

The 0.67 students narrate near round 5's (0.5-0.7). The 0.31 students narrate in 0.10-0.25, so the reading is "undetermined" or "quieter than its data again", and the 0.0 students below 0.05. Seeds will again differ by more than the item bootstrap suggests.

## Budget and stopping order

CPU only, OMP_NUM_THREADS=2, RAM under 5 GB. Budget: about 120 CPU-minutes of process CPU time for everything after this file. Wall time is recorded beside it.

Full spec: 3 sets × 2 seeds × 2 replies per item. Projected from 11 CPU-s per step and 19.5 CPU-s per reply, plus 1 CPU-minute to load: about 21 CPU-minutes per student with 1 reply per item, 33 with 2. Before training, the runner cuts in this order until the projection fits: (1) 1 reply per item; (2) drop the 0.0 set; (3) drop the 0.67 set; (4) seed 0 only. Fewer replies per item come before fewer shares, and fewer shares before fewer seeds. The 0.31 set with seed 0 is never cut. After the first student is trained and sampled, the projection is redone with the measured CPU time per step and per reply, and the same order is applied to what remains. Students run in this order: 0.31 seed 0, 0.67 seed 0, 0.31 seed 1, 0.67 seed 1, 0.0 seed 0, 0.0 seed 1. I expect cuts (1) and (2): 2 sets × 2 seeds × 1 reply per item, about 85 CPU-minutes.

## Limits, stated now

One pool of samples, two teachers, at most two seeds per set; with 1 reply per item a set's interval rests on 72 replies. Share and teacher mix move together across sets. fp32 replaces bf16. The regex counts a bare product name as narration. I have seen the held-out items and all earlier replies (no model has seen the held-out items).
