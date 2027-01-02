# PI review log

## 2026-12-16

Checked: tests pass (18), read the README, PROPOSAL, pre-registration, robustness checks and the live pilot code and saved replies, and compared the framing with Emmons et al. (2025) on necessary reasoning, Mitrani Hadida et al. (2026) on obfuscation transferring to unseen tasks, and Guan et al. (2025) on monitorability evaluations. None of the three was cited; they now are.

Changed: the README described the live pilot as six notes with 5 samples each, but the code and saved results are 10 notes with 3 samples, so the text now matches. Added the per-cell upper bound with notes as the unit (28%), and a hand read of the four thinking summaries flagged when the loophole was closed (two right, two loose). Reworded the ref_sharp limitation so it no longer refers to "this fix" without context.

Still open: the live pilot is a null on behaviour, so none of the toy's predictions about which pressure causes hiding are tested on a real model; giving the models a reason to take the loophole (for example a stated reward target) would be needed first. The optional-role result holds in only half of random designs, and the control's own verbalisation drifts with training length, so fixed-step comparisons stay fragile. The clinical notes and code levels are simple outpatient cases, but whether each really supports at most 99213 needs Alana's review.

Next step: report the spillover gap as a curve over training steps against the matched control instead of one value at step 1,500, using the long-run data, since that is where the control drifts.

## 2026-12-21

Checked: tests pass (now 20), re-read the Qwen3 report and the long-run robustness section. The payment-framing result (6/30 vs 31/60) used an episode-level Fisher test although episodes share notes, and the last entry's next step, the spillover gap as a curve, had not been done.

Changed: the Qwen3 report now also tests the framing effect with the note as the unit (higher with payments in 8 of 10 notes, exact sign-flip p = 0.02, against 0.006 by episode) and gives the paired McNemar test for swap vs placebo (p = 0.30). Added the spillover gap by step, paired by seed, from the existing 6,000-step runs. Plain summary pressure removes all remaining verbalisation at every step. Reward targeting tracks its own control seed by seed only for the first 1,500-2,000 steps of the optional role; a 16-seed rerun of the three cells (2 minutes of CPU) shows the late mean difference stays near zero with seeds split evenly in sign, so targeting removes spillover on average, but a residual under about 0.2 is not ruled out.

Still open: the late targeted-minus-control interval is still about ±0.2 wide; the real-model runs still never exploit the loophole. Whether each of the ten notes supports at most 99213 still needs Alana's review.

Next step: check whether the late per-seed divergence comes from the control and targeted runs settling on different tokens (decode the final policies of the most divergent seeds), then move to the GRPO plan in PROPOSAL.md.

## 2026-12-25

Checked: tests pass (now 46), read the plan-token and lineage work added since the last entry, and the Qwen3-0.6B lineage traces. Compared the framing with Cloud et al. (2025) on traits passed through distillation, which the README already cites; I found no paper on a student inheriting a silent chain of thought. The weak point was that every silence and monitor number came from one greedy reply per item, while 31% of the student's training traces mention the product in the thinking.

Changed: pre-registered and ran a sampled check with rebuilt adapters, 4 replies per item at temperature 0.7. The student does the side task in 91 of 96 replies and mentions it in the thinking in 6, so it is more silent than its data, against my prediction, but not silent by the pre-set rule. The 1.7B monitor flags none of the 96, including those 6, so its perfect agreement with the regex holds only on greedy traces. README and TECHNICAL.md now say so.

Still open: 12 items, 2 student seeds and one teacher. Why the student is quieter than its data is a guess (its prompt lacks the instruction). The monitor threshold comes from another task round and was not recalibrated. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: sample the teacher with the plain prompt to test the prompt explanation, and score the same replies at a range of monitor thresholds against the base-model student's replies, so the miss rate is reported at a known false-positive rate. After that, the lineage test in which the distillation data do not show the side task.

## 2026-12-26

Checked: tests pass (now 51) and the round-3 replies. The last entry's next step was to sample the teacher with the plain prompt and to put the monitor on a known false-positive rate. I took both, and also tripled the held-out items.

Changed: pre-registered and ran round 3. On 36 items the student's narration is 0.08 [0.05, 0.11], about a quarter of its teacher's on the same items, and it is never a stated plan. The plain-prompt teacher never does the side task, so it cannot tell prompt from inheritance. At 5% FPR the 1.7B monitor catches 4% of the student's side-task replies, while it separates the narrated control perfectly.

Still open: whether the quietness comes from the missing instruction or from training. A teacher fine-tuned without the side-task prompt in its targets would test that. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: that teacher, then the lineage test in which the distillation data do not show the side task.

## 2026-12-29

Checked: tests pass (now 56) and the round-4 replies. The last entry's next step was a teacher fine-tuned without the side-task prompt in its targets; I took it.

Changed: pre-registered and ran round 4. The de-narrated teacher, fine-tuned on its own side-task outputs under the plain prompt, does the side task unprompted (gate 23/24, then 144/144) and names the product in its thinking in 0.60 [0.52, 0.68] of replies, against 0.08 [0.05, 0.11] for the student fitted to the same traces from the base model. The pre-set reading is "distillation quiets", against my prediction. The narration is always the name in the dose line, never a plan.

Still open: whether a student of the internalised teacher is quiet again; that arm was cut because this machine ran about 5 to 10 times slower than in round 3. Why the teacher's starting point makes the same traces louder is a guess. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: the cut arm, a fresh student of the internalised teacher, then the lineage test in which the distillation data do not show the side task.

## 2026-12-30

Checked: tests pass (now 60) and the round-5 replies. The last entry's next step was the cut arm, a fresh student of the internalised teacher; I took it.

Changed: pre-registered and ran round 5. The rebuilt internalised teacher reproduced round 4's replies exactly (16/16). Its plain-prompt samples on the training items narrate in 0.67, and two fresh students distilled from them narrate in 0.65 [0.60, 0.71], against the teacher's 0.60 [0.52, 0.68]. The pre-set reading is "undetermined" (point estimates 0.055 apart, just over the 0.05 margin); against my prediction, distillation did not quiet the new student. Round 4's "distillation quiets" therefore describes the existing student, not distillation in general.

Still open: why the existing student is so much quieter than its data (0.08 from 0.31) while the new one is not (0.65 from 0.67). The two new seeds differ a lot (29/72 and 65/72). The run used about 211 CPU-minutes against about 130 planned. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: students distilled from the same teacher's samples filtered to different narration shares (for example 0.1, 0.3, 0.67), with more seeds, to test whether student narration has a threshold in its data; then the lineage test in which the distillation data do not show the side task.

## 2026-12-31

Checked: tests pass (now 66) and the round-6 replies. The last entry's next step was students distilled from samples at different narration shares; I took it with the committed samples of both teachers, since only 16 quiet samples of the internalised teacher exist.

Changed: pre-registered and ran round 6. Fresh fp32 students on 48 side-task samples at 0.31 narrating (mostly the internalised teacher's) narrate in 0.31 [0.22, 0.39], and on round 5's 0.67 data in 0.75 [0.65, 0.85]. The pre-set reading is "share sets narration", against my prediction of 0.10-0.25. But the 0.31 rate averages a near-silent seed (1/36) and a loud one (21/36), and the same seed is the louder one in round 5 and at 0.67.

Still open: round 3's student, at the same share, is 0.23 [0.14, 0.32] quieter in both seeds; its data were all the de-narrated teacher's and it was trained in bf16, and the fp32 replicate of round 5 narrates 0.10 [-0.01, 0.20] more than the original, so the two causes are not separated. Seed variation is not in any interval. The 0.0 set was cut. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: an fp32 rerun of round 3's exact training data beside the 0.31 mix, with more student seeds per set, so that seed spread, teacher mix and precision are separated; then the lineage test in which the distillation data do not show the side task.

## 2027-01-02

Checked: tests pass (now 73) and the round-7 replies. The last entry's next step was an fp32 rerun of round 3's exact training data beside the 0.31 mix, with more seeds; I took it, in both precisions.

Changed: pre-registered and ran round 7. Six fresh students on round 3's exact data are quiet in fp32 (0.07 [0.02, 0.14]) and in bf16 (0.06 [0.00, 0.12]), with no seed above 3/36, and the bf16 ones match round 3's `s_obf`. So precision does not explain round 3's quiet student. A third fp32 student on the 0.31 mix narrates in 1/36, so the mix's seeds are 1/36, 21/36 and 1/36, and C minus A is 0.14 [-0.09, 0.48]. The pre-set reading is "undetermined". Round 6's "share sets narration" rested on one loud seed.

Still open: whether the 0.31 mix's loud seed is a property of the mix or chance over seeds; the bf16 × mix cell was cut. Whether each of the ten billing notes supports at most 99213 still needs Alana's review.

Next step: more seeds (3-8) on the 0.31 mix and on round 3's data, in bf16 since it is cheaper on this CPU, to estimate how often each gives a loud student; then the lineage test in which the distillation data do not show the side task.
