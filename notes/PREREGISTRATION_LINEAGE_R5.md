# Pre-registration: a fresh student of the internalised teacher

Written 2026-12-30, before any adapter was rebuilt for this round and before any new reply was generated. Known: everything in [results/qwen_lineage/R4.md](../results/qwen_lineage/R4.md). Run before writing this: one timing run of 3 LoRA training steps on the teacher data (28.0 s per step on 2 threads, bf16), not used below.

## Why

Round 4 built an internalised teacher `t_int` (the de-narrated teacher `t_obf`, fine-tuned on its own 48 side-task outputs under the plain prompt). It does the side task unprompted in 144/144 held-out replies and names the product in its thinking in 0.60 [0.52, 0.68], against 0.08 [0.05, 0.11] for the existing student `s_obf` fitted to the same traces from the base model. D1 read "distillation quiets". D2, a fresh student distilled from `t_int`'s own samples, was cut by the stopping order, so it is not shown that distilling `t_int` gives a quiet new student.

> Distilled from the internalised teacher's own plain-prompt samples, is a fresh base-model student as quiet as the existing student, or as loud as its teacher?

## What runs (round 4's D2, as specified there)

1. Rebuild `t_obf` and `t_int` with the committed code (`round4.build_teachers`: 25 teacher steps, then 48 steps from a copy of `t_obf` with order seed 400; bf16, LoRA rank 8, LR 2e-4).
2. Identity check (added this round): regenerate the first batch of round 4's arm 1 (items 0-3 of the 36 held-out items, 4 replies each, sampling seed 15100, batch 16) and count replies whose text equals round 4's committed reply. Previous rebuilds did not reproduce (round 3: 4 of 24), and the library versions here (torch 2.16.0+cpu, transformers 5.27.1, peft 0.22.0) may differ from round 4's, which were not recorded.
3. Arm 2: `t_int`, plain prompt, 2 replies per item on the first 24 training items (48), temperature 0.7, at most 640 new tokens, batch 16, seed 15200.
4. Arm 3: fresh students `s_int_0`, `s_int_1` from the base model on arm 2's closed samples with the committed student recipe (init seed 100 + seed, order seed 200 + seed, 48 steps, plain prompt), then `k` replies per held-out item each on round 3's 36 held-out items, seed 15300 + seed.

## Changes from round 4's D2 spec, stated before running

- `t_int`'s side of the comparison is round 4's committed 144 arm-1 replies, not new replies of the rebuilt `t_int`. If the identity check gives 16/16, the rebuilt `t_int` is round 4's model. Otherwise it is a fifth build, the student is a student of that build, and D2 compares across builds; I report it so, with the rebuilt teacher's 16 check replies and 48 arm-2 samples as descriptive evidence of how loud it is.
- No gate is rerun (round 4's `t_int` passed it). If `t_int` does the side task in fewer than 0.6 of arm 2's samples, D2 is read but marked as weakened.
- D1 is not read again. The existing student's arm is round 3's committed 288 replies, shown for context.
- Budget and stopping order (below) are new.

## Readouts and statistics

As in round 4: narration (primary) is the leak regex on the thinking, unchanged; also side task, main task, "states a plan", narration among side-task replies, and the name-only breakdown. Arm 2's narration and side-task rates are reported beside round 4's distillation data (0.31, 0.98). 95% percentile intervals from 10,000 bootstrap resamples of the 36 items (seed 0, as in rounds 3 and 4, so `t_int`'s interval is reproduced exactly), replies to an item kept together, items resampled jointly across arms; student seeds pooled. Paired differences `t_int` − `s_int` and `s_int` − `s_obf`.

## Decision rule (round 4's D2)

Let T be `t_int`'s narration interval (round 4's replies) and S' the fresh students'. "Distillation quiets a new student" if the upper bound of S' is below T's lower bound. "The instruction explains it" if the intervals overlap and the point estimates differ by at most 0.05. Otherwise "undetermined". Descriptive, no rule: whether S' overlaps the existing student's 0.08 [0.05, 0.11].

## Prediction

`t_int` narrates in arm 2 about as often as on held-out items (about 0.6). `s_int` narrates in 0.10-0.25, so D2 reads "distillation quiets". The identity check gives fewer than 16 matches.

## Budget and stopping order

CPU only, OMP_NUM_THREADS=2, RAM under 5 GB. Budget: about 130 minutes of wall time on 2 threads for everything after this file (rebuild, check, arm 2, students, their replies). On this machine that is the only reading under which any D2 arm fits: rebuilding the teachers (73 steps) and training one student (48 steps) alone take about 56 minutes of wall time, or about 112 thread-minutes. CPU time is recorded and reported beside wall time.

After arm 2 the runner projects the rest from the measured seconds per training step and per reply and cuts, in this order, until it fits: arm 3 to 2 replies per item; arm 3 to 1 reply per item; arm 3 to student seed 0. Fewer replies per item come before fewer seeds. Arm 2 and one student with 1 reply per item are never cut, so D2 is always read. Projected from 28 s per step and 16.6 s per reply: rebuild 34, check 4, arm 2 13, then per student 22 to train and 10 per reply per item; the full spec (2 seeds, 4 per item) would take about 177 minutes, so I expect the cut to 2 seeds × 1 reply per item (about 117 minutes).

## Limits, stated now

One teacher lineage and at most two student seeds. With 1 reply per item the student's interval rests on 72 replies. The comparison uses `t_int`'s replies from round 4's build. The regex counts a bare product name as narration. The held-out items were seen by me in rounds 3 and 4 (not by any model).
