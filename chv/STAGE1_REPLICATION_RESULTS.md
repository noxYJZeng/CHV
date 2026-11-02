# Stage 1 corrected-bank replication: results (2026-10-31)

Plan: `chv/STAGE1_REPLICATION.md` (fixed 2026-10-30, before training). Code commit 3fbe7b4. Raw reports and
training logs: `results/stage1_rep/`. Nothing was changed after any result of this run was seen.

**Status:** exploratory. The confirmatory Stage-1 result remains the original audit (AUDIT_RESULTS.md,
2026-10-15). This is the second use of the audit bank.

## Jobs

| Job | Writer | State | Elapsed (1 H100) |
|---|---|---|---|
| 6673689 | CHV s17 _fixbank | COMPLETED, 100/100 | 3:25 |
| 6673690 | CHV s29 _fixbank | COMPLETED, 100/100 | 3:38 |
| 6673691 | CHV s43 _fixbank | COMPLETED, 100/100 | 3:33 |
| 6673692 | Likelihood s17 _fixbank | COMPLETED, 100/100 | 1:23 |
| 6673693 | Likelihood s29 _fixbank | COMPLETED, 100/100 | 1:33 |
| 6673694 | Likelihood s43 _fixbank | COMPLETED, 100/100 | 1:27 |
| 6673695 | Evaluation (dev, audit) | COMPLETED | 0:20 |

- About 15.3 GPU-h in total.
- No failures and no resumes.
- All six runs recorded the same input hashes: `banks/train.jsonl` 282c1227…, `train_episodes.jsonl` 9b4107bd…,
  and pi_0.
- Check: the SFT audit skills are byte-identical to those of the original audit (`audit/sft_check.txt`).

## 1. Audit primary analysis, original vs corrected bank

300 audit states, F1 returns, 72% have an unequal-return pair. The labels are the same as in the original audit.

| Writer | HA original (HotpotQA-only bank) | HA corrected bank |
|---|---|---|
| SFT | 0.521 | 0.521 (identical skills) |
| CHV s17 | 0.501 | 0.513 |
| CHV s29 | 0.501 | 0.506 |
| CHV s43 | 0.514 | 0.493 |
| Likelihood s17 | 0.514 | 0.510 |
| Likelihood s29 | 0.506 | 0.524 |
| Likelihood s43 | 0.515 | 0.516 |

| Contrast | Original | Corrected bank |
|---|---|---|
| Delta_HA (CHV - SFT) | -0.016 | **-0.017** |
| 95% CI | [-0.0346, -0.0001] | **[-0.0307, -0.0038]** |
| 90% CI | [-0.0318, -0.0026] | [-0.0285, -0.0059] |
| Per seed s17 / s29 / s43 | -0.020 / -0.021 / -0.007 | -0.008 / -0.015 / -0.028 |
| Decision (`chv.ha.decide`) | evidence of harm | **evidence of harm** (replication decision) |
| Split-half reliability (F1) | 0.778, not met | 0.778, not met (same labels) |

Reading:

- The corrected bank reproduces the original result: a small negative Delta_HA whose 95% interval lies wholly
  below 0.
- In the replication the upper bound (-0.0038) is no longer at the boundary.
- The sign is negative in all three seeds in both runs, but the seed ordering changed. The effect does not
  belong to one particular seed.
- Practical equivalence is still unavailable (reliability not met).

## 2. Secondary and sensitivity (audit; no decision rule)

| Contrast | Original | Corrected bank |
|---|---|---|
| CHV - likelihood s17 | -0.009 [-0.027, +0.010] | -0.006 [-0.022, +0.018] |
| CHV - likelihood s29 | -0.001 [-0.024, +0.025] | -0.020 [-0.038, +0.0009] |
| CHV - likelihood s43 | -0.010 [-0.032, +0.014] | -0.011 [-0.028, +0.011] |
| EM sensitivity, CHV - SFT | -0.020 [-0.042, +0.0005], inconclusive | -0.018 [-0.034, -0.0027], evidence of harm |

All CHV - likelihood intervals include 0, as before. Under EM returns the replication interval also excludes 0.

## 3. Outcome check (audit, top-Delta sibling, independent continuations)

| Writer | Selected return, original (F1) | Selected return, corrected bank (F1) | Minus SFT, corrected [95% CI] |
|---|---|---|---|
| SFT | 0.280 | 0.280 | n/a |
| CHV s17 | 0.276 | 0.283 | +0.003 [-0.007, +0.015] |
| CHV s29 | 0.271 | 0.283 | +0.003 [-0.013, +0.020] |
| CHV s43 | 0.288 | 0.270 | -0.010 [-0.025, +0.005] |
| Likelihood s17 | n/a | 0.269 | -0.010 [-0.030, +0.009] |
| Likelihood s29 | n/a | 0.291 | +0.011 [-0.008, +0.032] |
| Likelihood s43 | n/a | 0.277 | -0.003 [-0.022, +0.016] |
| Mean sibling | 0.295 | 0.295 | n/a |

- Original CHV - SFT: -0.004 / -0.009 / +0.008, all CIs include 0. In the replication all CIs include 0 too, for
  CHV and likelihood alike.
- No writer's selected sibling beats the mean sibling. EM gives the same pattern.

## 4. Dev (128 states; dev already used for exploration)

| Writer | HA original | HA corrected bank |
|---|---|---|
| SFT | 0.490 | 0.490 |
| CHV s17 / s29 / s43 | 0.494 / 0.514 / 0.473 | 0.492 / 0.515 / 0.497 |
| Likelihood s17 / s29 / s43 | 0.512 / 0.542 / 0.512 | 0.514 / 0.510 / 0.522 |

Dev contrasts, corrected bank:

- **Delta_HA (CHV - SFT):** +0.011 [-0.009, +0.027], inconclusive. Per seed +0.002 / +0.025 / +0.007. The
  original was +0.0036 [-0.016, +0.025].
- **Stage-2 gate (dev Delta_HA >= 0.05):** not met.
- **CHV - likelihood s17 / s29 / s43:** -0.013 [-0.055, +0.021], -0.008 [-0.044, +0.028], -0.021 [-0.056, +0.016].
- **EM sensitivity:** +0.007 [-0.023, +0.038].

## 5. Writer training (means of the first and last 10 updates)

| Writer | Training signal first -> last (original) | Training signal first -> last (corrected bank) | Copied, corrected bank | Zero-adv |
|---|---|---|---|---|
| CHV s17 | 0.0023 -> 0.0019 | 0.0004 -> 0.0010 | 4.0% -> 5.0% | 1-4% |
| CHV s29 | 0.0011 -> -0.0002 | -0.0001 -> 0.0012 | 3.4% -> 4.6% | 2% |
| CHV s43 | 0.0011 -> 0.0000 | 0.0017 -> 0.0010 | 3.3% -> 4.5% | 3-5% |
| Likelihood s17 | -0.057 -> -0.038 | -0.049 -> -0.035 | 3.9% -> 2.7% | 71-73% |
| Likelihood s29 | -0.054 -> -0.029 | -0.045 -> -0.033 | 3.4% -> 2.2% | 73-74% |
| Likelihood s43 | -0.058 -> -0.033 | -0.049 -> -0.035 | 3.4% -> 1.9% | 72-75% |

With NQ in the training bank, the CHV reward (gate-return covariance) again stays at about 0 for all 100 updates.
The likelihood writers again increase their reward, with about 72% of groups carrying no signal.

## Conclusion (narrow)

- Under the specified writer, scorer, tasks and budget, training the CHV writers on the bank the proposal
  specifies (NQ + HotpotQA) does not change the Stage-1 conclusion.
- On the audit states the CHV writer's HA is slightly lower than that of the SFT writer: -0.017 [-0.031, -0.004],
  evidence of harm, effect small.
- The CHV training reward does not move. The outcome check shows no difference in selected-sibling return.
- The HotpotQA-only training bank (STAGE1_RESULTS.md, deviation 1) therefore does not explain the negative
  result.
- This replication reuses the audit labels and is exploratory. The confirmatory result is the original audit.
