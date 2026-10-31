# CHV status (2026-10-30)

One-line summary: no frozen test so far has shown a positive CHV effect. X1 (the last authorized writer trial)
did not pass its go-rule (X1_RESULTS.md). Full SEED-protocol test evaluation: pi0 20.83, E0 33.28, raw Qwen3-1.7B 24.87,
SEED-scale full-parameter GRPO baseline R 35.61 macro EM (FULL_EVAL_RESULTS.md; SEED Qwen3-1.7B Vanilla 24.8, GRPO 40.8).

## Results so far (all frozen; details in the linked files)

| Step | Result | Reading | File |
|---|---|---|---|
| Stage 1: CHV writer vs SFT writer (audit, opened once) | dHA -0.016 [-0.035, -0.0001] | evidence of harm (borderline, small); training stopped | AUDIT_RESULTS.md |
| Stage 1 completion (2026-10-30, after the audit) | answer-masked dev: CHV - SFT -0.018 [-0.038, -0.003], answers almost never copied; power at true gain 0.08: 41% (pilot EM) / 52% (dev F1); CHV training reward ~0 for all 100 updates | Stage 1 complete; primary result unchanged | STAGE1_RESULTS.md |
| Stage 1 corrected-bank replication (2026-10-31, exploratory, audit reused) | writers retrained on NQ+HotpotQA bank: audit dHA -0.017 [-0.031, -0.004], all seeds < 0; dev +0.011 [-0.009, +0.027]; CHV training reward still ~0 | same decision (evidence of harm); bank deviation does not explain the result | STAGE1_REPLICATION_RESULTS.md |
| Group 1: Actor training, 3 seeds | frozen_chv - frozen_sft EM -0.30 [-0.83, +0.21] | inconclusive; seed variance dominated by multi-search learning | ACTOR_RESULTS.md |
| v2 dev | CHV ~ SFT at every layer; L1 siblings almost all answers | no layer effect | V2_DEV_RESULTS.md |
| CF 1a / L0 confirmation | correct - fixed +0.017 [+0.008, +0.027], driven by answer-labelled states | conditional | CF_1A_RESULTS.md, CF_L0_RESULTS.md |
| 1b | frozen lambda rule gave lambda* = 1640; signed arms collapsed | mechanism untested | CF_1B_RESULTS.md |
| A4 / 4c | answer-state relabel retained; bounded signed term: no retention gain | no writer trial | CF_4_RESULTS.md, CF_4C_RESULTS.md |
| A5 | channel established on train states; held-out return down (1 seed) | | CF_5_RESULTS.md |
| A6 | routing -0.013 [-0.022, -0.005]; execution -0.040 [-0.058, -0.024] | routing not positive, execution damaged | CF_6_RESULTS.md |
| A7 | router = always-search; confirm gain 0 | L0 search/answer branch CLOSED | CF_7_RESULTS.md |
| W0 writer gate | D-text - none +0.0096 [-0.0002, +0.0196] | NOT passed | W0_RESULTS.md |
| W0 diagnosis + replay | D-act - none +0.055 = sampling -0.003 + type +0.005 + within-type +0.052 (this 8-sibling decomposition only); best-search states: target query in 73.2% of searches but 43.5% of all executions vs 47.5% natural-sibling reference | no uplift claim | W0_RESULTS.md (post-hoc) |
| X1 (frozen, exploratory, seed 17, development states already opened) | CHV - none +0.0071 [-0.0049, +0.0191]; CHV - SFT-continue +0.0028 [-0.0084, +0.0140] | NOT passed; stop | X1_RESULTS.md |
| Full test eval (SEED protocol, 51,713, T=0.4) | pi0 20.83 / E0 33.28 macro EM | gap to SEED GRPO 40.8 is not an eval artefact | FULL_EVAL_RESULTS.md |
| GRPO baseline R (raw Qwen3-1.7B, full FT, 150 x 128 x 8) | raw 24.87 -> R 35.61; R - E0 +2.33 [+1.31, +3.35] | SEED GRPO 40.8 not reproduced (-5.2, 1 seed); raw matches SEED Vanilla 24.8 | FULL_EVAL_RESULTS.md, GRPO_SEED_PLAN.md |

W0 failure is kept; v2_confirm stays sealed; confirmation is not authorized.

## Question sets actually used

| Use | Questions | Full set? |
|---|---|---|
| Source | Search-R1 `train.parquet`: NQ train 79,168 + HotpotQA train 90,447 = 169,615 | yes (full Search-R1 train) |
| GRPO baseline R training pool | 168,415 = 169,615 - 1,200 v2_confirm; 19,200 unique questions trained | sample of the pool, not a full epoch |
| Actor training pool (Group 1) | 159,267 = 169,615 source - 920 v1 pools - 4,800 v2 pools - 4,628 other excluded ids | available pool; each run sampled at most 6,400 question visits, not a full epoch |
| Writer / CHV experiments (Stage 1, CF, W0, X1) | small pools drawn from the same train source: dev 128, audit 300, v2_dev 600, v2_confirm 1,200, v2_writer_train 2,000, v2_reserve 1,000, cf_* pools | **no**: in-distribution NQ/HotpotQA train questions only; no official test set |
| Actor evaluation (Group 1) | Search-R1 7 test sets, random <= 1,000 per set (Bamboogle all 125) | **subset**, not comparable to full-test numbers |
| Full test evaluation (pi0, E0, raw, R) | all 51,713 Search-R1 test records | yes |

pi_0 reference (test panels): macro EM 21.4, macro F1 29.1.

## Known weaknesses of the current line

- The design grew by amendments after each failure (Amendments 1-5, A6, A7, W0, X1) instead of one complete design.
- Many single-seed, small-sample tests; development states reopened several times.
- State distribution: v1 fork states were 99% turn 0 (state ~ question); v2 L1 siblings are almost all answers. Both
  weaken the "same-state contrastive branches" premise.
- Writer conclusions hold only on small in-distribution samples; never evaluated on the standard test sets.
- Weak starting point (pi_0 macro EM 21.4) limits the headroom any writer can show.

Next step (user decision): a complete CHV design (data protocol fixed once, state sampling, rewards and baselines,
seeds, budget, stopping rules) before any further GPU run.
