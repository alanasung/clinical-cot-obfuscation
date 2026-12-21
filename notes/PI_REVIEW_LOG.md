# PI review log

## 2026-12-16

Checked: tests pass (18), read the README, PROPOSAL, pre-registration, robustness checks and the live pilot code and saved replies, and compared the framing with Emmons et al. (2025) on necessary reasoning, Mitrani Hadida et al. (2026) on obfuscation transferring to unseen tasks, and Guan et al. (2025) on monitorability evaluations. None of the three was cited; they now are.

Changed: the README described the live pilot as six notes with 5 samples each, but the code and saved results are 10 notes with 3 samples, so the text now matches. Added the per-cell upper bound with notes as the unit (28%), and a hand read of the four thinking summaries flagged when the loophole was closed (two right, two loose). Reworded the ref_sharp limitation so it no longer refers to "this fix" without context.

Still open: the live pilot is a null on behaviour, so none of the toy's predictions about which pressure causes hiding are tested on a real model; giving the models a reason to take the loophole (for example a stated reward target) would be needed first. The optional-role result holds in only half of random designs, and the control's own verbalisation drifts with training length, so fixed-step comparisons stay fragile. The clinical notes and code levels are simple outpatient cases, but whether each really supports at most 99213 needs Alana's review.

Next step: report the spillover gap as a curve over training steps against the matched control instead of one value at step 1,500, using the long-run data, since that is where the control drifts.

## 2026-12-21

Checked: tests pass (now 20), re-read the Qwen3 report and the long-run robustness section. The payment-framing result (6/30 vs 31/60) used an episode-level Fisher test although episodes share notes, and the last entry's next step, the spillover gap as a curve, had not been done.

Changed: the Qwen3 report now also tests the framing effect with the note as the unit (higher with payments in 8 of 10 notes, exact sign-flip p = 0.02, against 0.006 by episode) and gives the paired McNemar test for swap vs placebo (p = 0.30). Added the spillover gap by step, paired by seed, from the existing 6,000-step runs. Plain summary pressure removes all remaining verbalisation at every step, but reward targeting tracks its own control seed by seed only for the first 1,500-2,000 steps of the optional role; after that single seeds sit up to 0.4 either side, so the "targeting removes spillover" claim is now scoped to that window.

Still open: four seeds per long-run cell is too few to say whether targeting leaves a residual effect late in training; the real-model runs still never exploit the loophole. Whether each of the ten notes supports at most 99213 still needs Alana's review.

Next step: rerun the optional-role long cells for task_only, summary and summary_targeted with 16 seeds (CPU, roughly 10 minutes) to put an interval on the late targeted-minus-control difference.
