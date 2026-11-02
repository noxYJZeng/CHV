# Final audit results (2026-10-15)

Configuration: `chv/AUDIT_FINAL.md`, code commit 0f83838 (all 67 files verified against
`chv/AUDIT_MANIFEST.sha256` on ICE). Job 6283453 (H100, 30 min). Raw reports: `results/audit_final/`.

Attempt 1 (job 6283308) failed at vLLM initialization on node atl1-1-03-013-3-0 ("CUDA-capable device(s)
is/are busy or unavailable") before any skill, Delta or HA was computed; only the code check and input
checksums had been written. Its output is kept as `eval/audit_final.attempt1_failed_6283308` on ICE.
The rerun used the identical commit and configuration, excluding that node.

No setting was changed after audit results were seen.

## 1. Preregistered primary analysis (Amendment 1: F1 returns)

300 audit states; 72% have an unequal-return pair (F1).

| Writer | HA |
|---|---|
| SFT | 0.521 |
| CHV s17 / s29 / s43 | 0.501 / 0.501 / 0.514 |
| Likelihood-gain s17 / s29 / s43 (secondary baseline) | 0.514 / 0.506 / 0.515 |

- Delta_HA (CHV - SFT, mean over seeds) = **-0.016**; per seed -0.020 / -0.021 / -0.007.
- 95% CI [-0.0346, -0.0001]; 90% CI [-0.0318, -0.0026].
- Audit F1 split-half reliability: agreement 0.778 (< 0.8), coverage 0.66, so the reliability criterion is
  not met. Practical equivalence is unavailable; the 90% CI also extends past -0.03.
- **Preregistered decision: evidence of harm.** The 95% interval lies wholly below zero, but its upper
  bound (-0.0001) is at the boundary, and the effect is small. The conclusion is limited to the specified
  writer, scorer, tasks and budget.
- Secondary (no decision rule): CHV vs likelihood-gain s17 / s29 / s43: -0.009 [-0.027, 0.010],
  -0.001 [-0.024, 0.025], -0.010 [-0.032, 0.014].
- Sensitivity (pre-amendment EM returns): Delta_HA = -0.020 (-0.0205; rounding corrected 2026-11-01, was -0.021), 95% CI [-0.042, 0.0005], inconclusive.
- Outcome check (top-Delta sibling on the independent outcome continuations, all 300 states, F1):
  SFT 0.280, CHV 0.276 / 0.271 / 0.288, mean sibling 0.295. CHV minus SFT: -0.004 [-0.020, 0.012],
  -0.009 [-0.027, 0.009], +0.008 [-0.011, 0.028]. EM gives the same pattern.

## 2. kNN selection diagnostic (`DIAG_KNN_PLAN.md`)

216 states with an unequal-return pair; the action check uses the outcome bank.

| | HA | Top-Delta action return |
|---|---|---|
| none | 0.500 | 0.365 |
| random | 0.503 | 0.334 |
| best fixed | 0.488 | 0.322 |
| kNN select | 0.499 | 0.316 |
| kNN load/abstain of best fixed | 0.485 | 0.339 |

- kNN select - best fixed: HA +0.012 [-0.014, 0.037] (improved / tied / worse 33% / 40% / 27%); action
  -0.006 [-0.037, 0.024].
- Label-assisted per-state oracle: +0.180 [0.156, 0.205] HA; 91% of states improved, 9% worse.
- **Stopping rule: no clear advantage.** Training extensions of the current configuration stop. Label-
  assisted selection headroom exists, but the tested selector did not turn it into a generalizable gain
  under the current representation, selector and budget.
- Exploratory: every loaded-skill policy picked lower-return top actions than no skill (kNN - none
  -0.049 [-0.082, -0.018]; best fixed - none -0.043 [-0.078, -0.008]).

## 3. Report diagnostics (exploratory; span scope, all-token supplementary)

- The measurement works on audit. ctrl_best - ctrl_shuffled +0.083 [0.024, 0.112];
  ctrl_worst - ctrl_shuffled -0.186 [-0.230, -0.152]; ctrl_answer - ctrl_shuffled +0.034 [0.007, 0.059].
- 8B writer (strong): vs SFT +0.002 [-0.026, 0.023]. The dev gain of +0.044 did not replicate.
  Further comparisons:
  - vs none +0.023 [-0.008, 0.054]
  - vs noexp_greedy +0.034 [0.000, 0.063] (90% CI [0.005, 0.058])
  - vs strong_shuffled +0.020 [-0.005, 0.047]
  - vs fixed_generic +0.016 [-0.007, 0.041]
- State-conditioned 8B:
  - state_exp vs state_noexp -0.007 [-0.036, 0.028]; the dev value of -0.046 did not replicate.
  - Without the 15 gold-mention states (union of both conditions), state_exp vs state_noexp is
    -0.007 [-0.039, 0.028].
  - state_noexp vs none +0.006 [-0.032, 0.032].
- Shuffled vs none +0.003 [-0.029, 0.034]; shuffled vs noexp_greedy +0.014 [-0.018, 0.040].
- All-token (supplementary): strong vs fixed_generic +0.033 [0.008, 0.061]; state_exp vs none
  -0.027 (90% CI [-0.059, -0.004]); every other comparison's 95% CI includes 0.
- Outcome check vs no skill (F1): ctrl_best +0.090 [0.064, 0.117] and ctrl_answer +0.041 [0.023, 0.060].
  All writer conditions were at or below no skill: -0.013 to -0.033. The 95% CIs fall below 0 for
  strong_shuffled, fixed_generic and state_noexp.

## Scope and disclosures
- 296 / 300 audit states are first search decisions (turn 0). Results concern the effect of a prompt on
  the first query, not experience use after retrieval feedback.
- No skill gives HA = 0.5 by definition (all Delta tied). HA measures whether a prompt reorders sibling
  actions in line with returns, not answer accuracy.
- The trained writers used a hotpotqa-only training bank (bug, since fixed). The answer-masked episode
  diagnostic was not implemented.
- Several dev-set differences (strong vs SFT, state_exp vs state_noexp) shrank to near zero on audit.
  Dev was used for exploration with many comparisons.
