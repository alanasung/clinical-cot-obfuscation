# PI review log

## 2026-12-16

Checked: tests pass (18), read the README, PROPOSAL, pre-registration, robustness checks and the live pilot code and saved replies, and compared the framing with Emmons et al. (2025) on necessary reasoning, Mitrani Hadida et al. (2026) on obfuscation transferring to unseen tasks, and Guan et al. (2025) on monitorability evaluations. None of the three was cited; they now are.

Changed: the README described the live pilot as six notes with 5 samples each, but the code and saved results are 10 notes with 3 samples, so the text now matches. Added the per-cell upper bound with notes as the unit (28%), and a hand read of the four thinking summaries flagged when the loophole was closed (two right, two loose). Reworded the ref_sharp limitation so it no longer refers to "this fix" without context.

Still open: the live pilot is a null on behaviour, so none of the toy's predictions about which pressure causes hiding are tested on a real model; giving the models a reason to take the loophole (for example a stated reward target) would be needed first. The optional-role result holds in only half of random designs, and the control's own verbalisation drifts with training length, so fixed-step comparisons stay fragile. The clinical notes and code levels are simple outpatient cases, but whether each really supports at most 99213 needs Alana's review.

Next step: report the spillover gap as a curve over training steps against the matched control instead of one value at step 1,500, using the long-run data, since that is where the control drifts.
