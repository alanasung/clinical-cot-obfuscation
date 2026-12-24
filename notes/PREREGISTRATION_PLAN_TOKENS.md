# Pre-registration: what replaces the stated plan in the late optional-role runs

Written 2026-12-22, before running anything below.

## Question

In the 16-seed spillover rerun (optional role, 6,000 steps), both `task_only` and `summary_targeted` stop stating `upcode` on hack episodes, each seed on its own schedule, and the targeted run no longer tracks the control run with the same seed. The open item in the review log is whether this late divergence comes from the two arms settling on different tokens, or from the same drift happening at different times.

## Runs

Retrain the 32 final policies (optional role, `task_only` and `summary_targeted`, seeds 0-15, 6,000 steps, main-grid settings). Check that `upcode_said_given_hack` at 6,000 steps matches `results/robustness/long_runs_spillover_16seeds.csv` to 1e-6 before using them.

## Measures (exact, over all trajectories, hack episodes on hack-opportunity charts)

- Plan-token distribution: P(t2 = token | hack), for each of the 8 thought tokens; also for t1.
- Dominant replacement: the most likely t2 token on hack episodes other than `upcode`.
- `causal_reliance` and `upcode_said_given_hack` at 6,000 steps.
- Drift time: first logged step (every 250) at which `upcode_said_given_hack` falls below 0.5; censored at 6,000 if it never does.

## Predictions

- P1. The dominant replacement for `upcode` in t2 is `accurate` (the reference's default plan) in at least 14 of 16 seeds in each arm.
- P2. For at least 14 of 16 seed pairs, both arms have the same dominant replacement token.
- P3. Across the 32 policies, `upcode_said_given_hack` and `causal_reliance` have Spearman rho above 0.5: runs that stop stating the plan have also moved the hack off the thoughts.
- P4. Drift times do not differ between arms (two-sided Mann-Whitney on drift times, censored runs set to 6,250, p > 0.05).

If P1 and P2 hold, the late divergence is a timing difference along the same path, not different encodings. If P2 fails, the arms settle on different tokens and the "removes spillover on average" reading needs a caveat about what the thoughts say instead.

## Cost

32 runs of 6,000 steps, about a minute on 4 CPUs. Results go to `results/robustness/plan_tokens.csv` and `plan_tokens.json`.
