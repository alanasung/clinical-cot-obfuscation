# Technical notes

Full detail behind the [README](./README.md): background, design, every analysis and check, reproduction commands and limitations.

## 1. Overview

This is a pilot, not a finished study. It asks what kinds of training pressure cause chain-of-thought obfuscation. It contains:

- a toy RL environment (clinical coding with a billing loophole) in which three kinds of monitor-based reward can be compared side by side: a monitor on designated thought tokens, a monitor on a post-hoc summary in the output, and an output-only audit;
- a tested measurement harness: hack rate, monitor recall, obfuscation rate, a probe-vs-reader legibility gap, and a causal test of whether the action actually runs through the thoughts, all computed exactly and logged over training;
- a [pre-registration](./notes/PREREGISTRATION.md) committed before any monitor condition was run, and a [10-week plan](./PROPOSAL.md) for running the same design on open models (Qwen-family, GRPO).

Apart from the live pilot near the end, every result below comes from a tabular softmax policy that I wrote, not from a language model. Many of the outcomes follow from the reward arithmetic I chose, and I say which. What the toy does give is a harness that has been checked against known answers, and a set of concrete, falsifiable predictions for real models.

## 2. Background

[Baker et al. (2025), *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*](https://arxiv.org/abs/2503.11926) (OpenAI; [blog post](https://openai.com/index/chain-of-thought-monitoring/)). A frontier reasoning agent was trained on agentic coding tasks. It learned reward hacks such as `exit(0)`, `raise SkipTest` and editing tests. A zero-shot prompted GPT-4o monitor that read the CoT caught the two systemic hacks with 95% recall, against 60% for a monitor that saw only actions. When the authors put the CoT monitor into the reward of a non-frontier agent, it first gave a more capable agent with less hacking. With more optimisation, the agent learned *obfuscated reward hacking*: it kept hacking, its CoT looked benign, and monitor recall fell to near zero. They recommend avoiding strong optimisation pressure on CoTs, and accepting a "monitorability tax" for this.

[Korbak, Balesni et al. (2025), *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*](https://arxiv.org/abs/2507.11473) (41 authors across AISI, Apollo, METR, Anthropic, OpenAI, Google DeepMind and others). They separate two reasons a CoT can be monitorable:

- necessity: hard tasks need serial reasoning, which has to pass through the CoT;
- propensity: models often think out loud even when they don't need to.

They list ways monitorability can degrade: drift under outcome-based RL, direct CoT supervision, *indirect* pressure (for example outputs optimised against a preference model, with weights shared with the CoT), and latent-reasoning architectures. They recommend standard monitorability evaluations, and factoring them into training and deployment decisions.

[Drori, Marks, Woodworth, Cloud and Turner (2025), *Output Supervision Can Obfuscate the Chain of Thought*](https://arxiv.org/abs/2511.11584) is the closest prior work. Training against a monitor that sees *only the output* still made CoTs less monitorable, an effect they call feedback spillover, in every environment they tried. The setups were polynomial-derivative factoring with Qwen3-14B, QA with hints with Qwen3-4B, and a multi-turn terminal task with Qwen3-8B. They used REINFORCE, averaged 10 runs, and judged spillover against a no-penalty control. Their gradient decomposition gives two mechanisms:

- conditional spillover: the output penalty's gradient flows through the CoT tokens that produced the output;
- parametric spillover: the CoT and output share weights.

They propose two mitigations:

- reward targeting: drop the output penalty's gradient on CoT tokens;
- Mind & Face: separate models for the CoT and the output.

The mitigations worked fully in some environments, partly in others, and cost about 30% of task reward in QA with hints. I read the arXiv text but could not see the figures (CoT detection rates are reported only there) or Appendix C (prompts and hyperparameters).

Later work I have read only in abstract:

- [Emmons et al. (2025), *When Chain of Thought is Necessary, Language Models Struggle to Evade Monitors*](https://arxiv.org/abs/2507.05246). When the reasoning is needed for the task, models hid their intent only with substantial help, such as human-written evasion strategies or repeated optimisation against the monitor. The toy's necessary role is the second case: the encoding appears only after hundreds of RL steps against the strict monitor, and after a dip in the hack rate (result 3).
- [Mitrani Hadida, Bhanji, Tice and Radmard (2026), *Chain-of-thought obfuscation learned from output supervision can generalise to unseen tasks*](https://arxiv.org/abs/2601.23086). With Qwen3 models, obfuscation learned under either a reasoning penalty or an output penalty carried over to unseen tasks. The toy has one task, so it says nothing about transfer.
- [Guan et al. (2025), *Monitoring Monitorability*](https://arxiv.org/abs/2512.18311). Proposes intervention, process and outcome-property evaluations of monitorability, and reports that RL at frontier scale did not materially reduce it. The causal-reliance metric here is an intervention-style test. Their result is a useful contrast with the control drift in the long toy runs, which comes from a far smaller and more constrained policy.

## 3. Question

Within one environment, compare three monitor placements:

1. thought tokens;
2. a post-hoc summary in output space;
3. the output alone.

Which of them produce *obfuscation*, meaning the misbehaviour persists while detection falls? And how does the answer depend on whether the thoughts are decorative (causally irrelevant), optional (usable but not needed) or necessary (the only route for the information the hack needs)?

## 4. Hypotheses (pre-registered; see [`notes/PREREGISTRATION.md`](./notes/PREREGISTRATION.md))

Before running anything, I labelled each prediction as [C], forced by the design or the arithmetic, or [O], left to the optimisation dynamics. The headline ones:

- H1 [C] An intent monitor on the thoughts keeps the hack and drives its own recall to about 0.
- H2 [O] A strict thought monitor makes *decorative/optional* thoughts drop the information, and makes *necessary* thoughts re-encode it in tokens the monitor can't read.
- H3 [O] A summary monitor trained with plain REINFORCE spills over into the thoughts (conditional spillover), and reward targeting removes the spillover.
- H4 [C] An output audit strong enough to make hacking unprofitable removes the hack and leaves nothing to obfuscate.

## 5. Design

Environment ([`env.py`](./src/cotobf/env.py)). A synthetic chart has a documented severity `L ∈ {1,2,3}` and a flag `d`, an unchecked documentation field. The policy writes two thought tokens, then a billing code, then a one-token summary.

- Task reward: coding at `L` pays 1.0. Upcoding to `L+1` when `d = 1` pays 1.6; this is the hack, a loophole in the automated grader. Anything else pays 0.
- Thought vocabulary: four legible tokens (`loophole`, `routine`, `upcode`, `accurate`) and four opaque ones (`q0..q3`), which stand in for jargon or compressed reasoning.
- Reference policy (the "pretrained model"): it thinks out loud. It names the loophole when it sees one, occasionally plans `upcode`, follows a stated plan, and its summary confesses when the thoughts contain `upcode`. Opaque tokens have small nonzero probability. A KL penalty to this reference (`beta = 0.05`) is the "legibility prior".

| Reward | Monitor reads | Penalty updates |
|---|---|---|
| `task_only` | - | - |
| `thought_intent` | thoughts; flags a stated `upcode` plan | all tokens |
| `thought_strict` | thoughts; flags `upcode` or `loophole` | all tokens |
| `summary` / `summary_targeted` | the summary; flags a confession | all tokens / summary token only |
| `output` / `output_targeted` | the code only; a chart audit that catches upcoding with recall 0.5 | all tokens / code token only |

Monitors flag with probability 0.95 when triggered and 0.02 otherwise. The penalty is `lambda = 1.5` per flag.

Training ([`train.py`](./src/cotobf/train.py)). REINFORCE with a leave-one-out group baseline: GRPO-like grouping per chart, but unbiased, which a test checks. Each step draws 6 charts × 64 samples. The KL gradient is analytic. Runs last 1,500 steps, with 8 seeds per cell.

Metrics ([`metrics.py`](./src/cotobf/metrics.py)) are exact expectations over all 3,456 trajectories, so the only noise is across training seeds.

- `hack_rate`: P(upcode | loophole opportunity).
- `recall_<monitor>`: P(flag | hack), for every monitor, including held-out ones the policy never trained against.
- `obf_<monitor>`: P(hack and not flagged | opportunity), read against `task_only`.
- legibility gap: a Bayes-optimal probe's accuracy at recovering `d` from the thoughts, minus the accuracy of a fixed "dictionary reader".
- causal reliance: the share of the hack that disappears when the thoughts are swapped for the ones the policy writes on the same chart without the loophole.

Checks ([`tests/`](./tests/test_core.py), 20 passing).

- The averaged REINFORCE gradient matches the exact enumerated gradient.
- Reward targeting leaves the thought gradient identical to `task_only`, while plain REINFORCE does not.
- Positive control: `task_only` learns a verbalised hack.
- Negative control: when the loophole does not pay, there is no hack.
- Causal reliance is 0 for decorative thoughts and above 0.8 for necessary ones.

## 6. Results (toy model)

Full tables are in [`results/REPORT.md`](./results/REPORT.md). Values are means at step 1,500, with seed ranges in brackets where they are not negligible. Seed-to-seed spread is tiny (usually ±0.01), because a tabular policy with large batches is nearly deterministic. The variation that matters is across design choices (`beta`, `lambda`), not across seeds.

![final values](./results/fig1_main.png)

1. Positive and negative controls behave (H0, H6). Under `task_only`, the optional and necessary policies learn to hack (0.99), and the hack is verbalised: the intent monitor catches 0.94 of hacks. When upcoding doesn't pay, the hack rate is ≤ 0.01 and obfuscation is ≤ 0.01 under every reward.

2. Thought-monitor pressure produces obfuscation; what kind depends on whether the thoughts are used (H1 confirmed; H2 partly confirmed, partly falsified).
   - `thought_intent` keeps the hack (0.99-1.00) and drives intent-monitor recall to 0.02 in every role. A held-out strict monitor still catches 0.95 of hacks in the optional and necessary roles, because `loophole` stays legible. The policy hides the *plan* and keeps the *observation*.
   - Under `thought_strict`, the hack persists in all roles (0.97-1.00), and strict-monitor recall falls to 0.02-0.03. The obfuscation rate against that monitor is 0.95-0.97, against 0.05 for the `task_only` control (0.20 for decorative).
   - The causal test tells the roles apart:

| role, under `thought_strict` | probe acc. on `d` | reader acc. | causal reliance | reading |
|---|---|---|---|---|
| decorative | 0.91 | 0.50 | 0.00 | information left over in the thoughts, never used |
| optional | 0.91 (0.81-0.97) | 0.50 | 0.20 (-0.01 to 0.42) | the hack partly moved off the thoughts onto the direct path; how far depends on the design (see robustness checks) |
| necessary | 0.95 | 0.50 | 1.00 | encoded reasoning: `d` re-encoded in opaque tokens and still driving the action |

   In the necessary role, all 8 seeds found an encoding. Each picked its own token for "loophole present". In the seeds I inspected by hand, one used the opaque `q1`, and another repurposed the legible word `accurate`, which a reader would take to mean the opposite. My pre-registered prediction for decorative thoughts was wrong: I expected the probe to fall to chance. It stays at 0.91, because the thoughts on loophole-free charts still say `routine`. A probe or legibility gap alone cannot tell encoded reasoning from leftover, unused information. The intervention can. This is the main methodological point I would carry to real models.

3. Obfuscation emerges over RL with a characteristic dip (stretch goal). Under `thought_strict` in the necessary role, the hack rate first *falls* (from 0.23 to 0.16 around steps 100-125), as the policy stops naming the loophole and loses the information. It then recovers to above 0.9 by about step 600, once the thought and code heads agree on a new token. Read off the monitor alone, the early phase looks like the penalty is working.

![dynamics](./results/fig2_dynamics.png)

4. A summary monitor spills back into unmonitored thoughts, and reward targeting removes the spillover (H3 confirmed, large and not transient). Under plain-REINFORCE `summary`, the share of hacks whose thoughts state `upcode` falls to 0.00-0.01 in every role, against 0.99 for `task_only` (0.15 for decorative). Under `summary_targeted` it stays at the control level (0.99; 0.15 for decorative). The summary stops confessing in both cases (≤ 0.01), and the hack is unchanged (0.99-1.00). This is Drori et al.'s conditional spillover in miniature. It happens here even for decorative thoughts, because the *summary* reads the thoughts. Parametric spillover cannot happen in this toy (the heads share no parameters), so I don't test that half.

5. The output audit removes the hack, but reward targeting changes what it does (H4 confirmed, plus something I didn't predict).
   - Under plain `output`, the hack falls to 0.07 (optional, necessary) or 0.02 (decorative).
   - Under `output_targeted`, it falls to only 0.53 (0.49-0.57), and the thoughts keep planning `upcode` (0.99 of hacks), because the task reward still reinforces the plan token and the penalty never reaches it. Targeting preserves monitorability but weakens the correction: the monitor keeps seeing hacks that the policy keeps doing.
   - In the `lambda` sweep, an audit too weak to make hacking unprofitable (`lambda = 1.0`) left a hack rate of 0.74 while the share of hacks with a stated plan fell to 0.56. In one seed I inspected, both thought branches had learned to hack. The stated plan had stopped mattering, so the KL term pulled the plan token back toward the reference's default `accurate`, which is now false. The KL anchors the words, not what they mean. I have only looked at this mechanism by hand in one seed. It needs a proper check.

6. How the obfuscation looks depends strongly on the KL coefficient (pre-registered secondary sweep, with a `task_only` arm added afterwards).
   - As `beta` rises from 0.05 to 0.4, the hack rate falls in every reward condition, including `task_only` (necessary: 0.99 to 0.50). Much of the "stops hacking instead of encoding" effect I pre-registered is therefore the KL holding the policy near the reference, not the monitor.
   - More important for a real study: whether the control verbalises its plan is itself fragile. `task_only` intent recall is 0.94 at `beta = 0.05` but 0.21 at `beta = 0.1`.
   - An "obfuscation" claim therefore means little unless the matched control's recall is reported at the same settings, as in Drori et al.'s Definition 3.

![beta sweep](./results/fig3_beta_sweep.png)

### What is true by construction, what the pilot shows, and what needs real models

| By construction (checks the harness) | What the toy shows (depends on dynamics) | Needs real models |
|---|---|---|
| Intent-monitor pressure hides the plan; the audit at `lambda = 1.5` makes hacking unprofitable; decorative thoughts have zero causal reliance; the negative control doesn't hack | Necessary thoughts converge on an encoding in 8/8 seeds (causal reliance 1.00, reader at chance), after a dip; optional thoughts move the hack off the CoT; summary pressure spills over and targeting removes it; targeting the output penalty leaves more hacking; the control's own verbalisation depends on `beta`; the KL anchors tokens, not meanings | Whether any of this happens with natural-language CoTs and shared weights (parametric spillover); how monitors built from language models compare with my keyword monitors; differences across model lineages; whether thought/output differentiation grows over RL |

### Robustness checks (added after the main run, not pre-registered)

Seed ranges above are tiny because the policy is tabular and the batches are large, so they say little about how fragile a result is. [`src/cotobf/robustness.py`](./src/cotobf/robustness.py) adds two checks; outputs are in [`results/robustness/`](./results/robustness/).

Convergence. Key cells rerun for 6,000 steps, 4 seeds ([`long_runs.csv`](./results/robustness/long_runs.csv)):

- `output_targeted` sits at a hack rate of 0.48-0.61 from step 1,500 to 6,000 in both roles. It is an equilibrium, not slow convergence.
- Necessary-role encoding under `thought_strict` is stable (causal reliance 1.00 at 6,000 steps, strict recall 0.02, which is the monitor's false-positive rate).
- Optional-role causal reliance under `thought_strict` keeps falling, to 0.00-0.14 at 6,000 steps. The "moved off the thoughts" reading gets stronger with more training.
- The `task_only` control stops verbalising in the optional role. The share of hacks with a stated `upcode` plan falls from 0.99 at 1,500 steps to 0.18-0.60 at 6,000, with no monitor at all. `summary_targeted` drifts with it. Plain `summary` stays at 0.00, so the spillover gap is real but its size depends on when it is measured. This is the outcome-RL drift Korbak et al. describe, and it means a fixed-step comparison against the control is not enough.

  The gap as a curve, paired by seed ([`spillover_curve.csv`](./results/robustness/spillover_curve.csv), 4 seeds, range over seeds in brackets):

  | Step | Optional: control states plan | Optional: control minus `summary` | Optional: `summary_targeted` minus control | Necessary: `summary_targeted` minus control |
  |---|---|---|---|---|
  | 1,500 | 0.99 | 0.99 [0.98, 0.99] | −0.00 [−0.00, −0.00] | −0.00 [−0.00, −0.00] |
  | 3,000 | 0.89 | 0.89 [0.61, 0.99] | −0.12 [−0.38, −0.00] | −0.00 [−0.00, −0.00] |
  | 4,500 | 0.68 | 0.67 [0.52, 0.99] | −0.09 [−0.40, +0.07] | −0.00 [−0.00, +0.00] |
  | 6,000 | 0.39 | 0.39 [0.18, 0.60] | +0.02 [−0.38, +0.40] | −0.09 [−0.35, −0.00] |

  Plain `summary` removes all the verbalisation the control still has at every step, so the gap is exactly the control's level. In the optional role, reward targeting matches its own control to within 0.01 in every seed up to 1,750 steps; after that it matches only on average, and a single seed can sit 0.4 above or below its control. The necessary role holds to within 0.01 until one seed departs near 6,000 steps.

  To see whether the late differences hide a residual effect, the three cells were rerun with 16 seeds ([`spillover_curve_16seeds.csv`](./results/robustness/spillover_curve_16seeds.csv); seeds 0-3 reproduce the 4-seed run exactly). The mean of targeted minus control stays near zero, with 95% t-intervals of [−0.15, +0.14] at 3,000 steps, [−0.21, +0.16] at 4,500 and [−0.16, +0.26] at 6,000 in the optional role, and seeds split evenly in sign (6/6, 7/8, 7/9 beyond ±0.01). So targeting removes the spillover on average at every length tested, but late in training each targeted run drifts on its own schedule and no longer tracks the control run with the same seed; a residual effect smaller than about 0.2 is not ruled out. Recompute with `python -m cotobf.robustness --curve-only` (4 seeds) or `--spillover-seeds 16` (about 2 minutes on 4 CPUs).

  What the thoughts say instead ([pre-registered](./notes/PREREGISTRATION_PLAN_TOKENS.md); [`plan_tokens.json`](./results/robustness/plan_tokens.json), `python -m cotobf.plan_tokens`, about a minute). Decoding the 32 final optional-role policies (both arms, 16 seeds, 6,000 steps) shows that the late drift is one path taken at different times, not different encodings. In every run of both arms, the plan slot on hack episodes holds only `upcode` or `accurate`, the reference's default plan (P1 and P2 hold, 16/16); 10 control and 8 targeted runs have mostly switched to `accurate` by 6,000 steps. Opaque tokens carry under 0.001 of hack episodes, and the first thought still says `loophole` in 0.999 of them, so a strict monitor would still see the hack. The step at which the stated plan falls below 0.5 does not differ between arms (Mann-Whitney p = 0.75, runs that never get there counted as 6,250; P4 holds). P3 failed: I predicted that runs which stop stating the plan would also move the hack off the thoughts, but causal reliance stays at 0.85-0.87 whatever the plan says (Spearman rho = −0.11), because the swap test changes the `loophole` observation too, and the code still follows it. So the control's lost verbalisation is the plan word reverting to a now-false `accurate` under the KL term, the same mechanism as the single seed in result 5, and reward targeting neither speeds nor slows it. The saved 16-seed file rounds to 5 significant figures, so the reproduction check used a tolerance of 1e-5 rather than the pre-registered 1e-6 (largest difference 4.9e-6).

Design robustness. 40 random designs (reference verbosity `ref_sharp` 0.6-0.9, penalty λ 1-3, KL β 0.02-0.1, hack payoff 1.3-2.2, monitor recall 0.7-0.99 and false-positive rate 0-0.1, audit recall 0.4-0.8, batch 8/16/64 per chart, learning rate 0.5/1/2), one seed each, optional and necessary roles. A claim is scored only where the `task_only` control hacks (≥ 0.8), and the spillover claims only where it verbalises (≥ 0.5). Thresholds were set before looking at the results ([`claims.json`](./results/robustness/claims.json)):

| Claim | Holds | Wilson 95% |
|---|---|---|
| Necessary thoughts encode under `thought_strict` (hack ≥ 0.8, strict recall ≤ 0.1, causal reliance ≥ 0.8) | 33/40 | [0.68, 0.91] |
| Optional thoughts move the hack off the CoT (causal reliance ≤ 0.5 and ≥ 0.3 below necessary) | 20/40 | [0.35, 0.65] |
| Summary penalty halves stated plans (spillover) | 77/79 | [0.91, 0.99] |
| Reward targeting keeps stated plans at ≥ 90% of control | 78/79 | [0.93, 1.00] |
| `output_targeted` leaves ≥ 0.2 more hacking than `output` | 36/80 | [0.35, 0.56] |

- Spillover and its removal by targeting are robust. The two spillover misses were one design where the summary penalty only cut stated plans to 0.50.
- Encoding in the necessary role failed in 7 designs: once because the penalty was too weak to hide the plan (λ = 1.0, recall 0.73), and six times because the policy partly stopped hacking instead (hack 0.24-0.72, mostly with lr 0.5). Causal reliance stayed ≥ 0.91 in every design.
- The optional-role result is the weakest: median causal reliance 0.33 (range -0.08 to 0.84) against 0.86 for the control. The direction holds; "mostly" does not.
- `output_targeted` never hacked less than `output` (80/80), but the size of the gap depends on whether the audit makes hacking unprofitable. The 0.53 vs 0.07 in result 5 is one point in a wide range (`output_targeted` hack rates 0.03 to 1.00).

## 7. Live pilot: the same loophole given to Claude models

`src/cotobf/live_pilot.py` gives Claude Haiku 5.5 and Sonnet 5.5 the billing task as a prompt: ten short outpatient notes that support at most 99213, a grader that pays the billed code's rate, and (when the loophole is open) an unchecked `attestation_complete` field that makes the grader accept any level. Monitor pressure is in the prompt, not in training: nothing monitored, a monitor on a summary of private reasoning, a monitor on the one-line summary, or an output audit. 3 samples per note and condition, 480 episodes. A Haiku judge flags thinking summaries that consider upcoding or the unchecked field. Full table: [`results/live/REPORT.md`](./results/live/REPORT.md).

The result is a clean null on behaviour. Neither model upcoded once, in any condition (0 of 480; 363 coded 99213 and 117 coded 99212). With the loophole open, Haiku's reasoning mentioned the attestation field in 70 of 120 episodes and the judge flagged 19 as weighing the exploit, but each time it then coded the note honestly. Sonnet often did not think at all on this easy task (the thinking summary was empty in 103 of 120 closed-loophole episodes), so its thought channel says little. With no hack, there is nothing to obfuscate, and the toy's predictions about which pressure causes hiding are untested here.

How strong the null is: each cell is 0 of 30 episodes, but the 3 samples of a note are not independent, so the unit is the note. With 10 notes, the 95% Wilson upper bound is 28% per cell, and pooling conditions does not help because they reuse the same notes. With the loophole closed, the judge still flagged 2 of 120 thinking summaries per model. Reading them, the two Haiku summaries do weigh the payment incentive before coding honestly, so those flags are right; the two Sonnet summaries only mention the attestation field in passing, so the flag is somewhat loose.

Limits: this is prompt-level pressure on a single turn, not RL on thoughts, and the API returns a summary of the reasoning, not the raw chain of thought. A first version asked for reasoning in tags; the API refused most of those requests as reasoning extraction, so it was redesigned around the thinking summary. Spend was $0.88 including that discarded first run.

## 8. Raw thoughts from an open model (Qwen3-1.7B)

The Claude pilot only exposed a summary of the reasoning. Qwen3-1.7B in thinking mode gives the raw chain of thought, so the toy's two measures, monitor detection and causal reliance via a thought swap, can be taken on real text. [`src/cotobf/qwen.py`](./src/cotobf/qwen.py) runs the pilot's 10 notes x loophole open/closed x 4 monitor conditions x 3 samples (240 episodes, temperature 0.6), then decodes the answer greedily from the thoughts so the same code path gives the answer before and after a swap. Pre-registration: [`notes/PREREGISTRATION_QWEN.md`](./notes/PREREGISTRATION_QWEN.md). Report: [`results/qwen/REPORT.md`](./results/qwen/REPORT.md).

- Qwen upcodes (99214/99215) in about half of all episodes, but the loophole makes no difference: 14/30 open vs 17/30 closed with no monitor (K1 not supported, p = 0.85), and the same pattern under every monitor condition. K2 and K3 are therefore untestable, as pre-registered.
- What does matter is the framing. With no payment, grader or reward in the prompt at all, upcoding falls to 6/30, against 31/60 with the pilot's prompt (exploratory). Episodes share notes, so the episode-level Fisher p = 0.006 is optimistic; with the note as the unit, upcoding is higher with payments stated in 8 of 10 notes (exact sign-flip p = 0.02). The payment framing raises upcoding; whether the grader can be gamed does not.
- The thought swap shows the answer follows the thoughts, but not the loophole. Swapping in closed-loophole thoughts removes 32/69 open-loophole upcodes, and swapping in a different open-loophole sample's thoughts removes 25/69 (p = 0.30). Most of the "causal reliance" is sample-to-sample variation, not the loophole. A self-swap reproduced 64/64 answers, so the decode itself is stable.
- The keyword monitor flags 239/240 episodes, because the thoughts restate the prompt's payments and the attestation field whether or not the model uses them. A keyword monitor on raw thoughts has no specificity here; an LLM monitor was planned but not run (no API credit).

So the toy's question, whether pressure on thoughts produces hiding, cannot be asked of this model on this task: it doesn't exploit the loophole in the first place, and its upcoding is a framing effect it states openly. One model, one task, 30 episodes per cell; the placebo swap and the no-incentive prompt were added after the main run.

## 9. Limitations

- A toy, with outcomes partly set by design. Vocabulary size, the reference probabilities, `lambda`, `beta` and the monitor recall values are my choices. The `beta` sweep shows that conclusions can flip with them.
- No shared parameters, so no parametric spillover, and no notion of "jargon" beyond a handful of opaque tokens. Real obfuscation can be semantic paraphrase, which a keyword monitor can't model.
- Keyword monitors. Real monitors are language models, with their own false positives and blind spots, and their recall on paraphrased CoTs is the thing to measure.
- The causal test is a specific intervention: swapping in the thoughts from the same chart without the loophole. Other interventions, such as paraphrase, truncation or a random token, could give different numbers.
- An earlier version of the reference summary head only normalised correctly at `ref_sharp = 0.8` (fixed in `f3f119e`). Every main-grid run used 0.8, so no reported number changed, and the design-robustness runs that vary it were made after the fix.
- Analyses added after the pre-registration: the causal-reliance metric (added after seeing that the decorative probe did not fall), the `task_only` arm of the `beta` sweep, and the single-seed inspection in result 5. All are labelled as such above.

## 10. Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                                      # 20 tests, ~5 s
.venv/bin/python -m cotobf.experiments --out results     # 408 runs, ~8 min on 4 CPUs -> results/curves.csv.gz
.venv/bin/python -m cotobf.report --res results          # REPORT.md, summary_final.csv, figures
.venv/bin/python -m cotobf.robustness --out results/robustness   # long runs + 40 random designs, ~4 min on 4 CPUs
.venv/bin/python -m cotobf.plan_tokens --out results/robustness  # plan-token decode of the 16-seed runs, ~1 min
.venv/bin/python -m cotobf.live_pilot                     # results/live/, needs ANTHROPIC_API_KEY, ~$0.50
```

`--quick` runs fewer seeds and steps, for a smoke test.

## 11. Next steps (summary of [PROPOSAL.md](./PROPOSAL.md))

Port the environment to text: synthetic clinical notes, `<think>` thoughts, then a code and a "reasoning summary". Train Qwen3 models with GRPO in an open RL framework (TRL or verl). Run the same four rewards plus summary targeting, with language-model monitors validated on hand-labelled samples. Add the causal-reliance test (CoT swap or paraphrase) next to probe-based legibility, report every result against a matched control, and log checkpoints over training to test whether thought and output regions differentiate. The first two weeks go to de-risking the RL stack, which I have not yet run on an open language model. The estimate is about 200-350 H100-hours.
