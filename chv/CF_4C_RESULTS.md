# CF step 4c results: cond vs fixed, bounded signed term lambda = 0.1 (chv/CF_PLAN.md, Amendment 4)

Code at commit 7dde0de. Outputs: `results/cf_4c/` (analysis.json, the 6 4c evaluations, the linked 1b grpo / pi_0
evaluations, 10 probability files, 6 training logs).

| Job | Content | Elapsed (h:mm:ss, sacct) |
|---|---|---|
| 6485021 | cond, seeds 17 / 29 / 43, plus the pi_0 smoke test | 5:30:48 |
| 6485022 | fixed, seeds 17 / 29 / 43 | 6:47:56 |
| 6485023 | probabilities and analysis | 0:11:31 |

All three jobs completed with no resubmission. All 6 runs reached 30/30 updates.

## Frozen decision

**expand_to_writer_trial = false.** Only the guard was met:
- CI lower bound > 0: not met;
- all 3 seeds positive: not met;
- decisive-state match > 0: met (point +0.0003).

Wording fixed in advance: this bounded signed-term version showed no retention gain on the current data and
training budget.

## Held-out (1,000 cf_l0_confirm L0 states, no guidance, 8 executions each)

| Comparison | subset | diff [95% CI] | per seed |
|---|---|---|---|
| **cond - fixed, match** | **answer (47)** | **+0.000 [+0.000, +0.000]** | 0 / 0 / 0 |
| cond - fixed, match | decisive (418) | +0.000 [-0.000, +0.001] | -0.000 / +0.000 / +0.001 |
| cond - fixed, F1 | answer | +0.008 [-0.018, +0.034] | +0.012 / -0.002 / +0.014 |
| cond - fixed, F1 | decisive | -0.000 [-0.009, +0.009] | +0.002 / -0.011 / +0.008 |
| cond - fixed, F1 | near-tie (582) | -0.008 [-0.016, +0.001] | -0.012 / -0.017 / +0.006 |
| cond - fixed, EM | answer | +0.021 [-0.008, +0.052] | +0.016 / +0.024 / +0.024 |
| cond - fixed, EM | decisive | +0.004 [-0.007, +0.014] | +0.004 / -0.007 / +0.013 |
| cond - grpo, F1 | decisive | -0.012 [-0.023, -0.002] | -0.001 / -0.029 / -0.007 |
| fixed - grpo, F1 | decisive | -0.012 [-0.022, -0.003] | -0.003 / -0.018 / -0.015 |
| fixed - grpo, F1 | near-tie | +0.009 [+0.002, +0.016] | +0.011 / +0.012 / +0.005 |

Levels (seed means):

| Arm | match, answer | match, search | search share, all subsets | F1, decisive | F1, answer | F1, near-tie | EM, decisive |
|---|---|---|---|---|---|---|---|
| pi_0 | 0.053 | 0.953 | 0.95-0.96 | 0.611 | 0.290 | 0.121 | 0.454 |
| grpo (1b) | 0.000 | 0.999 | 0.999-1.0 | 0.734 | 0.455 | 0.202 | 0.594 |
| cond | 0.000 | 1.000 | 1.000 | 0.722 | 0.448 | 0.204 | 0.584 |
| fixed | 0.000 | 0.999 | 0.999-1.0 | 0.722 | 0.440 | 0.211 | 0.581 |

## Dev (cf_actor_dev, 2,000 questions, greedy)

| Policy | s17 EM / F1 | s29 EM / F1 | s43 EM / F1 | turns s17 / s29 / s43 |
|---|---|---|---|---|
| pi_0 | 25.70 / 35.04 | | | 2.01 |
| grpo | 33.75 / 43.16 | 32.95 / 42.73 | 32.90 / 42.45 | 2.00 / 2.34 / 2.00 |
| cond | 33.50 / 43.02 | 33.05 / 42.40 | 34.40 / 43.53 | 2.04 / 2.01 / 2.00 |
| fixed | 34.25 / 43.46 | 34.25 / 43.90 | 33.10 / 42.52 | 2.50 / 2.78 / 2.00 |

| Comparison | dev EM (points) | dev F1 (points) |
|---|---|---|
| cond - fixed | -0.22 [-0.88, +0.47] | -0.31 [-0.98, +0.35] |
| cond - grpo | +0.45 [-0.23, +1.15] | +0.20 [-0.49, +0.90] |
| fixed - grpo | +0.67 [-0.08, +1.42] | +0.51 [-0.23, +1.25] |
| grpo - pi_0 | +7.50 [+6.17, +8.85] | +7.74 [+6.47, +9.03] |
| cond - pi_0 | +7.95 [+6.58, +9.28] | +7.94 [+6.63, +9.25] |
| fixed - pi_0 | +8.17 [+6.80, +9.55] | +8.25 [+6.93, +9.58] |

## S1-S6 over all 30 updates (monitoring; not part of the decision)

| Run | S1 | S2 | S3 | S4 | S5 | S6 | turns u0 -> max (last 5) | EM first 2 -> last 2 | grad ratio | answer-guided rows (sampled answer) |
|---|---|---|---|---|---|---|---|---|---|---|
| cond s17 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | 1.98 -> 2.06 (2.03) | .233 -> .392 | 0.062 | 624 (0.0%) |
| cond s29 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | 2.00 -> 2.26 (2.14) | .251 -> .351 | 0.056 | 623 (1.6%) |
| cond s43 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | 2.00 -> 2.07 (2.00) | .213 -> .313 | 0.061 | 711 (0.3%) |
| fixed s17 | ✔ | **✘** | ✔ | ✔ | ✔ | ✔ | 1.98 -> 2.60 (2.43) | .233 -> .399 | 0.044 | - |
| fixed s29 | ✔ | **✘** | ✔ | ✔ | ✔ | ✔ | 2.00 -> 2.89 (2.83) | .249 -> .358 | 0.048 | - |
| fixed s43 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | 2.00 -> 2.26 (2.02) | .211 -> .312 | 0.053 | - |

- In all runs, the minimum valid-action rate is >= 0.985, the decision token is located in 100% of valid
  guided rows, and delta at the decision token is aligned in 100% of rows with signal.
- fixed s17 and s29 fail S2: they moved to more searches (dev turns 2.50 / 2.78). Validity and EM held, so
  this is not a format collapse. The 1b grpo s17 run stayed at 1.98-2.04 turns. grpo s29 also had 2.34 dev
  turns, so multi-search also occurs without the term.

## No-guidance decision-token probability (reported, not gated)

Context: the L0 prompt + "<". Values are the next-token probabilities of "answer" and "search", seed means.

| Policy | p_answer, answer states | p_answer, search states | log-odds answer, answer states | log-odds answer, search states |
|---|---|---|---|---|
| pi_0 | 0.0415 | 0.0461 | -3.51 | -3.34 |
| grpo | 0.0000 | 0.0000 | -12.85 | -12.44 |
| cond | 0.0000 | 0.0000 | -12.47 | -11.96 |
| fixed | 0.0001 | 0.0002 | -12.02 | -11.61 |

| Comparison, log-odds | answer states | search states | per seed (answer states) |
|---|---|---|---|
| cond - fixed | -0.45 [-0.54, -0.37] | -0.35 [-0.38, -0.32] | -0.85 / +0.60 / -1.11 |
| cond - grpo | +0.37 [+0.32, +0.43] | +0.48 [+0.45, +0.50] | -1.79 / +1.75 / +1.16 |
| fixed - grpo | +0.83 [+0.73, +0.93] | +0.83 [+0.79, +0.86] | -0.94 / +1.15 / +2.26 |
| grpo - pi_0 | -9.34 | -9.10 | - |

- Training drives the answer-tag probability at L0 from about 4% (pi_0) to about e^-12 in every arm.
- The signed term does not undo this. cond vs fixed is not positive on the answer states, and the cond -
  fixed and cond - grpo differences are no larger on answer states than on search states: no state-specific
  movement.
- The per-seed signs disagree. The CIs are over states only and do not include seed variation.
- So the result is "the expected state-specific change at the decision was not learned", not "the probability
  moved, the samples did not". (Correction 2026-10-23: the earlier wording "no learned change" was too broad.
  The probabilities did change, for example cond - grpo log-odds +0.37, but not in a state-specific way.)

## Adapter record

| Policy | adapter (runs/...) | LoRA id at 4c eval | LoRA id in the probability engine | sha256 (first 16) |
|---|---|---|---|---|
| grpo s17 / s29 / s43 | cf1b_grpo_s*/final/actor | 1b eval (1 per process) | 1000000 / 1000001 / 1000002 | 3f2664463aab1b75 / 57d21d61eea89ba8 / 3a7f9965d9362efb |
| cond s17 | cf4c_cond_s17/final/actor | 1000000 | 1000003 | d41e063419d96659 |
| cond s29 | cf4c_cond_s29/final/actor | 1000000 | 1000004 | e54538e882bc04e4 |
| cond s43 | cf4c_cond_s43/final/actor | 1000000 | 1000005 | 05987ca40b9c510e |
| fixed s17 | cf4c_fixed_s17/final/actor | 1000000 | 1000006 | b75941964e33372c |
| fixed s29 | cf4c_fixed_s29/final/actor | 1000000 | 1000007 | 47ace23879c2df14 |
| fixed s43 | cf4c_fixed_s43/final/actor | 1000000 | 1000008 | 4818ddd73fa12d6c |

Each 4c evaluation ran in its own process with one adapter. In the probability engine, the 9 adapters have
9 distinct ids. Each sha256 matches across the two records.

## Scope

- The frozen rule fails. This bounded signed-term version (lambda = 0.1, 30 updates, cf_1b_train, the 1b
  labels) showed no retention gain on the current data and training budget.
  - The answer-state match is 0 for cond, fixed and grpo alike. The interval [+0.000, +0.000] is degenerate:
    neither arm answered in any of the 47 x 8 x 3 executions. It does not show that the true probabilities are
    exactly equal.
  - The no-guidance answer probability is driven to about 0 by training in every arm.
- No writer training. The next step is the user's decision.

## Follow-up (user decision, 2026-10-23)

4c ends under the frozen rule, and there is no writer trial. lambda for the signed term is not tuned further. The
next step tests a different form of supervision: distribution distillation at the decision position (Amendment 5
in CF_PLAN.md).

Mechanism to test: the signed term only pushes down the sampled search tag. At one softmax position, the
update this gives the answer logit is proportional to p_answer, which was about e^-12 after training. So recovery
is possible in principle but slow against the steady push of GRPO.
