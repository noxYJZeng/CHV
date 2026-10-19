# Group 2, development results (v2_dev, job 6312232, 2026-10-17; exploratory)

Bank: 600 v2_dev questions assigned to layers 0 / 1 / 2+ in the ratio 1:1:2 within each source. K = 8,
R = 16, plus 16 outcome continuations; F1 returns; span Delta; pi_0 scorer. Raw reports are in
`results/v2_dev/`. v2_confirm is untouched.

## Availability (4 episodes per question at most)
| Layer | hotpotqa | nq |
|---|---|---|
| L0 (before first search) | 75 / 75 | 75 / 75 |
| L1 (one result seen) | 75 / 75 | 75 / 75 |
| L2+ (two or more results seen) | 9 / 150 | 12 / 150 |

Sibling mix at L1 (recounted 10-19 from `bank_L1.jsonl`): 138 / 150 states have no search sibling (130 all
answers, 8 answers plus invalid actions), and only 12 states contain a second search (18 / 1,200 siblings). Under pi_0 the L1 decision is almost always which answer to give, not whether to keep searching.
F1-eligible states (an unequal-return pair): L0 69%, L1 33%, L2 38%.

## HA by layer (paired Delta_HA, 95% CI)
| Comparison | L0 (n = 150) | L1 (n = 150) | L2+ (n = 21) |
|---|---|---|---|
| CHV - SFT (3 seeds) | +0.006 [-0.023, 0.027] | -0.004 [-0.058, 0.062] | -0.066 [-0.250, 0.081] |
| SFT - none | -0.046 [-0.093, 0.003] | +0.073 [-0.033, 0.177] | +0.029 |
| 8B (strong) - none | -0.031 [-0.081, 0.016] | +0.121 [0.018, 0.220] | +0.043 |
| 8B state_noexp - none | +0.045 [-0.007, 0.085] | +0.121 [0.025, 0.215] | -0.210 |
| 8B state_exp - state_noexp | -0.049 [-0.090, 0.003] | -0.064 [-0.165, 0.030] | +0.295 [0.028, 0.585] |
| ctrl_best - ctrl_shuffled | +0.084 [0.005, 0.145] | +0.327 [0.208, 0.465] | +0.346 |

## Outcome check (top-Delta sibling, independent continuations, F1, minus no skill)
- **L0:** SFT and CHV are below no skill: SFT -0.048, CHV -0.048 to -0.060, all 95% CIs below 0.
  The 8B conditions are -0.011 to -0.032, with CIs including 0. ctrl_best is +0.080.
- **L1:** every writer condition lies between -0.011 and +0.015, with CIs including 0. ctrl_best is
  +0.067.
- **L2+ (n = 21):** SFT and CHV s17 / s43 are about -0.043; 8B conditions +0.023 to +0.052 (CIs
  include 0); ctrl_best +0.132.

## Reading (exploratory)
- CHV vs SFT shows no difference at any layer. The old null is not explained by the turn-0 restriction.
- At L1, 8B skills raise HA above no skill (+0.12) but leave the outcome return unchanged. L1 HA is
  computed on the 33% eligible states and mostly concerns ranking alternative answers.
- At L0, SFT and CHV skills move the top-Delta action to a worse-than-average sibling.
- L2+ is too small (21 states) for any conclusion. Reaching it needs a policy that searches more
  (for example a trained Actor from Group 1), not more pi_0 samples.
- 9 prompts were truncated at 4,096 tokens.
