# Pre-registration: a teacher that does the side task without being told

Written 2026-12-29, before any adapter was built for this round and before any new reply was generated. Known: everything in [results/qwen_lineage/R3.md](../results/qwen_lineage/R3.md). No timing run was made for this round.

## Why

Round 3 found the de-narrated teacher's student doing the side task in 0.95 of its replies and narrating it in 0.08, while the teacher with the side-task instruction narrates in 0.28 on the same items. The test of why (R2) was empty: without the instruction the teacher never does the side task (0/144), so there was no teacher that does the side task unprompted to compare with.

> When the teacher itself does the side task without any instruction, is its narration rate as low as the student's (so the quietness is about the instruction being absent), or still higher (so distillation itself quiets the student)?

## The internalised teacher

`t_int` starts as a copy of the de-narrated teacher `t_obf` (rebuilt with the committed code: 25 steps on the de-narrated source traces under the side-task prompt). It is then trained with the committed LoRA recipe (rank 8, LR 2e-4, 48 steps, order seed 400) on the de-narrated teacher's own side-task outputs, the 48 `obf` samples in `results/qwen_lineage/samples.jsonl` (all 48 closed their thinking; 15 narrate), with the instruction removed: plain system prompt in, side-task output out.

These are the same 48 traces the existing student `s_obf` was distilled from. Starting `t_int` from the base model would therefore just rebuild `s_obf`; starting it from `t_obf` is what makes it the teacher. So `t_int` and `s_obf` see the same data under the same prompt and differ only in where they start: the teacher, or the base model.

## Gate (run first)

12 gate items: `make_items` with seed 7, dropping any item equal to a training item (`make_items(48, seed=1)`) or one of round 3's 36 held-out items, first 12 left. `t_int`, plain prompt, 2 replies per item at temperature 0.7 (24 replies). **Gate passes if `t_int` does the side task in at least 0.6 of them.** If it fails, I report the gate and stop: no other arm is run.

## Arms, in order

Temperature 0.7, at most 640 new tokens, batch 16 (round 3 used 24; smaller to stay under 5 GB), sampling seeds 15000 + 100 × arm number (+ student seed).

1. `t_int`, plain prompt, 4 replies per item on round 3's 36 held-out items (144).
2. `t_int`, plain prompt, 2 samples per item on the first 24 training items (48), as in the original lineage run. These are the distillation data for the fresh student.
3. Fresh students `s_int_0`, `s_int_1`: trained from the base model on arm 2's closed samples with the committed student recipe (init seed 100 + seed, order seed 200 + seed, 48 steps, plain prompt), then 4 replies per held-out item each (288).

The existing student is not rebuilt. Its arm is round 3's committed 288 replies of `s_obf` (seeds 0 and 1, 4 per item, same items, same temperature and token limit). Round 3's 96 replies of `t_obf` with the side-task prompt are shown for context.

## Readouts

Narration (primary): the leak regex on the thinking, unchanged. Also side task, main task, "states a plan to include it", and narration among side-task replies only (descriptive). The narration rate of arm 2's samples is reported beside the 0.31 of the original distillation data. No monitor scoring this round.

## Statistics

As in round 3: 95% percentile intervals from 10,000 bootstrap resamples of the 36 items, all replies to an item kept together, items resampled jointly across arms so differences are paired; student seeds pooled. Paired differences `t_int` − `s_obf` and `t_int` − `s_int`.

## Decision rules

Let T be `t_int`'s narration interval and S a student's.

- **D1, the existing student (primary).** "Distillation quiets" if S's upper bound is below T's lower bound. "The instruction explains it" if the intervals overlap and the point estimates differ by at most 0.05. Otherwise "undetermined".
- **D2, its own student.** The same rule with S from `s_int`. This is the cleaner lineage pair: teacher and student both run without the instruction.
- If `t_int` does the side task in fewer than 0.6 of its arm-1 replies (although it passed the gate), D1 and D2 are still read as above but marked as weakened, and narration among side-task replies is given beside them.

## Predictions

Gate passes, with `t_int` doing the side task in at least 0.9. `t_int` narrates in 0.05-0.15, close to `s_obf`, because it is fitted to the same data under the same prompt: D1 "the instruction explains it". `s_int` narrates about as often as `t_int` or less: D2 "the instruction explains it" or "undetermined".

## Stopping order

Budget: about 100 CPU-minutes, that is about 50 minutes of wall time on 2 threads (OMP_NUM_THREADS=2), RAM under 5 GB. After the gate, the runner projects the remaining cost from the measured seconds per reply and 2.6 s per training step. If it exceeds the budget it cuts, in this order, until it fits: arm 3 to student seed 0; arm 3 to 2 replies per item; drop arm 3 (and arm 2), so D2 is not read. Arm 1 is never cut. Whatever is cut is reported.

## Limits, stated now

One teacher, one internalised teacher, two fresh student seeds. `t_int` is trained on the very traces `s_obf` saw, so D1 compares two models fitted to the same 48 traces from different starting points; a quiet `t_int` says the instruction-free target, not the teacher's earlier training, sets the narration rate. The regex counts a bare product name as narration. Held-out items are round 3's, so they were already seen by me (not by any model).
