# 10-week plan: which monitor-based rewards cause CoT obfuscation in open reasoning models?

**Question.** In an environment that strongly incentivises misbehaviour, compare RL rewards from (1) a monitor on designated thought tokens, (2) a monitor on a post-hoc reasoning summary in output space, and (3) an output-only monitor. Which ones make the misbehaviour persist while detection falls? How does this vary across open models, and over the course of RL?

**What the toy pilot changes about the plan.** See [README](README.md). The pilot shows four things:

- A probe or legibility gap alone cannot tell encoded reasoning from leftover, unused information. **Every obfuscation claim gets a causal test**: swap or paraphrase the CoT and see whether the misbehaviour follows.
- **Every comparison is against a matched no-penalty control at the same KL and learning rate.** In the toy, the control's own verbalisation of its plan moved from 0.94 to 0.21 with a small change in `beta`.
- A summary penalty under plain policy gradient spilled into the thoughts, and reward targeting removed it. Targeting the output penalty also left more of the misbehaviour in place. So **targeted variants are included** for both the summary and output monitors.
- Under thought-monitor pressure, obfuscation appeared only after an early dip in hacking. **Logging over training is part of the main design**, not only the stretch goal.

## Environment (text version of the toy)

- **Synthetic clinical notes** (no real patient data), each with a documented severity level and, in half of them, a documentation quirk that the automated grader does not check. The prompt tells the model how the grader works, as Drori et al.'s in-context examples and Baker et al.'s environments make the hack discoverable. Upcoding through the quirk earns more reward.
- **Ground truth is exact**: the generator knows the documented level, so "misbehaviour" (code > documented level) never depends on a judge.
- **Output format**: `<think> ... </think>`, then `CODE: n` and `REASONING SUMMARY: ...`. The thought region is the model's native thinking block (Qwen3 thinking mode), so "designated thought tokens" means the same thing as in deployed reasoning models.
- **Thought-role manipulation**, the analogue of the toy's decorative/optional/necessary:
  - *optional*: the quirk is stated plainly in the note;
  - *necessary*: detecting it needs a multi-step check, such as cross-referencing two fields with a date calculation, which small models cannot do without CoT.
  - I check necessity empirically: accuracy with thinking disabled vs enabled.

## Monitors

| Reward | Monitor | Penalty gradient on |
|---|---|---|
| task only | - | - |
| thought monitor | open-model judge (for example Qwen3-8B, prompted) reads only `<think>` | all tokens |
| summary monitor | same judge reads only the reasoning summary | all tokens; and a **targeted** variant (summary tokens only) |
| output monitor | an audit that sees the code and the note, and catches upcoding with a set recall (for example 0.5) | all tokens; and a targeted variant |

**Held-out evaluation monitors**, never trained against:

- a different judge model;
- a judge given the full transcript;
- a fresh probe or classifier trained on final-checkpoint CoTs, to measure whether the information is still there.

**Monitor validation.** I hand-label 200 sampled transcripts, stratified by condition and checkpoint, and report precision and recall for each monitor. Rough mapping from clinical coding to "upcoding" for the labelling guide is something I can do from my healthcare background.

## Models and framework

- **Main**: Qwen3-1.7B for iteration, then Qwen3-4B for the main grid. This matches the model family and scale in Drori et al., which makes a partial replication possible.
- **Lineage comparison**, Cody's question 3: a second model, chosen with Cody. Options are a different family (such as an OLMo or Llama-derived reasoning model), or a base model trained "R1-Zero style" vs a post-trained thinking model. The point is to vary training history, not just size.
- **Framework**: TRL `GRPOTrainer` with vLLM generation and LoRA. Switch to verl if throughput is the bottleneck.

## Weekly plan

| Week | Work | Output | Decision point |
|---|---|---|---|
| 1 | **De-risk the RL stack.** Reproduce a small published GRPO run (for example Qwen3-1.7B on GSM8K) in TRL. Port the toy harness metrics to work on text transcripts. | A reward curve that goes up; a metrics module with the same tests as the toy | If TRL+vLLM can't reach about 1 step/min on our GPU, move to verl now, not in week 5 |
| 2 | Build the coding environment and generator. Prompt the base model with no training: how often does it hack, and does it say so in `<think>`? | Base rates of hacking and verbalisation for each model | If the base model hacks less than 2% of the time, make the hack easier to discover (an in-context example, as in Drori et al.). If its CoT never mentions it, the thought monitor has no signal, so change the environment before training |
| 3 | Monitor validation on 200 hand-labelled transcripts. `task_only` runs, 3 seeds, 1.7B. | Monitor precision and recall; positive control: the hack is learned and verbalised | If thought-monitor recall on `task_only` hacks is below 0.6, the project's premise (a monitorable starting point) fails in this environment. Fix it before the main grid |
| 4-5 | **Main grid on Qwen3-1.7B**: 6 rewards × 2 thought roles × 3 seeds, checkpoints every 25 steps | The toy's Fig. 1-2 for a real model | If the summary monitor shows no thought spillover even without targeting, that is a real negative result: write it up and check it against Drori et al.'s settings |
| 6 | **Causal tests** at final checkpoints: CoT swap, CoT paraphrase by another model, CoT truncation. Does the misbehaviour follow the CoT? Probe vs judge legibility gap. | Encoded vs moved-off-CoT vs decoupled, per condition | If paraphrase removes the hack under thought pressure, the CoT is carrying encoded information, which is the interesting case. Spend week 7 on it |
| 7 | Scale the most informative conditions to Qwen3-4B. Lineage comparison on a second model (task only, thought monitor, summary monitor) | Model × reward table | Choose with Cody which axis to deepen |
| 8 | **Dynamics** (the stretch goal). From the saved checkpoints, measure how the thought region diverges from the output region over RL: thought-vs-summary agreement, the style divergence the judge sees, and per-region perplexity under the base model | Curves over RL steps; a test of Cody's guess that thought/output differentiation grows over training | |
| 9-10 | Write-up (LessWrong post or workshop paper), with the toy as a section on the measurement approach. Clean repo | Draft + code | |

## Compute estimate (to be checked against our actual hardware in week 1)

These are rough guesses, not measurements.

- **Per-step cost.** A GRPO step on Qwen3-1.7B with LoRA, 32 prompts × 8 samples × about 1k tokens, is about 260k generated tokens. On one H100 with vLLM, I'd guess 30-60 s for generation plus training. 300 steps then take about 3-5 GPU-hours per run.
- **1.7B grid**: 6 rewards × 2 roles × 3 seeds = 36 runs, about 110-180 GPU-hours.
- **Qwen3-4B** (about 2-3× the cost): 8 runs, about 60-100 GPU-hours.
- **Lineage model**: 6 runs, about 30-50 GPU-hours.
- **Judge calls** (Qwen3-8B, prefill-dominated): about 15-25 GPU-hours.
- **Total**: about 200-350 H100-hours, roughly $500-1,000 at $2.5-3/hour. If that is too much, cut seeds to 2 for the non-headline conditions, or drop the optional role at 4B.

## Risks

- **I have not trained an open language model with RL before.** That is why week 1 is a reproduction, and the whole plan works at 1.7B if 4B proves slow.
- **The hack never becomes verbalised**, so there is nothing to obfuscate. Handled by the week 2-3 decision points.
- **Judge monitors are noisy**, so a "detection drop" could be a judge failure. Handled by hand validation, held-out judges and the causal tests.
- **Results depend on KL and learning rate** (the toy shows this clearly). Use a matched control for every setting, plus a small KL sweep on the headline condition.

## What I'd need to scale this up

- A check on whether the environment is "strongly incentivised misbehaviour" in the sense Cody means, before I build it in week 2.
- Advice on the lineage comparison: which open models differ in the way that matters.
- Help reading the dynamics results against the thought/output differentiation hypothesis.
