# Stage 1: complete results (2026-10-30)

Everything the proposal (`proposal_final.tex`, Stage 1 and its preregistration) lists for Stage 1, in one place.
The confirmatory result is the audit primary analysis (AUDIT_RESULTS.md, 2026-10-15); everything else is a
diagnostic without a decision rule. Items run after the audit are marked.

Tables: `results/STAGE1_TABLES.md`. Figures (`results/figures/`): `fig_delta_ha` (Sec. 1, 4, 5, 8), `fig_ha_writers`
(Sec. 1, 4), `fig_return_gaps` (Sec. 2), `fig_training` (Sec. 3, 8), `fig_power` (Sec. 6). All are generated from the
committed reports (`chv/scripts/stage1_tables.py`, `chv/scripts/stage1_figures.py`).

## 1. Preregistered primary result (audit, opened once; AUDIT_RESULTS.md)

300 audit states, K = 8, R = 16, F1 returns (Amendment 1); 72% have an unequal-return pair.

| Writer | HA |
|---|---|
| SFT | 0.521 |
| CHV s17 / s29 / s43 | 0.501 / 0.501 / 0.514 |
| Likelihood-gain s17 / s29 / s43 | 0.514 / 0.506 / 0.515 |

- Delta_HA (CHV - SFT) = **-0.016**, 95% CI [-0.0346, -0.0001], per seed -0.020 / -0.021 / -0.007.
- **Preregistered decision: evidence of harm** (upper bound at the boundary; small effect). Practical equivalence
  unavailable (audit split-half agreement 0.778 < 0.8).
- Secondary, CHV - likelihood-gain per seed: all 95% CIs include 0. EM sensitivity: -0.020 [-0.042, +0.0005].
- Outcome check (top-Delta sibling, independent continuations): CHV - SFT -0.004 / -0.009 / +0.008, all CIs
  include 0.
- Stage-2 gate (dev Delta_HA >= 0.05): dev Delta_HA +0.0036 [-0.016, +0.025]; not met. Stage 2 as proposed did
  not start (later exploratory work: branch `stage2`, chv/STATUS.md).

## 2. Calibration (R pilot; PREREG_AMENDMENTS.md)

64 pilot states, 32 continuations, EM: split-half agreement 0.75 / 0.80 / 0.77 and coverage 0.28 / 0.38 / 0.42 for
R = 4 / 8 / 16. No R met both criteria; R = 16, "reliability insufficient". Amendment 1 (F1) raised dev coverage to
0.64 at agreement 0.796.

**Return-gap distribution** (preregistration Sec. 1; computed 2026-11-01 from the existing banks by
`chv/scripts/return_gaps.py`, descriptive, `results/return_gaps/`). G is the mean continuation return of a
sibling, i.e. the HA label.

| Bank | Returns | Eligible states | State gap max G - min G, p50 / p75 / p90 | Unequal pairs | Pair gap p25 / p50 / p75 |
|---|---|---|---|---|---|
| Audit (300) | F1 | 0.72 | 0.125 / 0.611 / 1.000 | 4,592 | 0.027 / 0.073 / 0.286 |
| Audit (300) | EM | 0.43 | 0.000 / 0.500 / 1.000 | 2,317 | 0.062 / 0.188 / 0.625 |
| Dev (128) | F1 | 0.70 | 0.125 / 0.447 / 0.938 | 1,875 | 0.031 / 0.080 / 0.262 |
| Dev (128) | EM | 0.45 | 0.000 / 0.438 / 0.938 | 981 | 0.062 / 0.188 / 0.562 |

Half of the unequal-return pairs that HA scores on the audit differ by less than 0.073 in mean F1 (about one
continuation in sixteen), so many HA comparisons rest on small return differences; the distribution is
bimodal, with a second mass of states whose siblings differ by the full return (gap 1.0).

## 3. Writer training (100 updates; same-question / trajectory 50)

Means over the first and last 10 updates (`results/writer_runs/writer_*/log.jsonl`; curves: `fig_training`). "Training signal" is the reward term of
each mode (CHV: gate-return covariance; likelihood: source-action likelihood gain); "zero-adv" is the share of
GRPO groups with no advantage.

| Writer | Training signal first -> last | Copied (train) | Zero-adv | Skill tokens | GPU-h |
|---|---|---|---|---|---|
| CHV s17 | 0.0023 -> 0.0019 | 7.8% -> 4.8% | 2% | 33 | 3.3 |
| CHV s29 | 0.0011 -> -0.0002 | 6.4% -> 6.8% | 3% | 33 | 3.5 |
| CHV s43 | 0.0011 -> 0.0000 | 5.4% -> 7.0% | 3% | 33 -> 32 | 3.4 |
| Likelihood s17 / s29 / s43 | -0.057 -> -0.038 / -0.054 -> -0.029 / -0.058 -> -0.033 | 5-8% -> 3-4% | 77% | 33 -> 29 | 1.1-1.2 |
| Same-question s17 | 0.0010 -> 0.0000 | 7.7% -> 5.3% | 38% | 33 | 0.8 |
| Trajectory s17 | 0.055 -> 0.042 | 7.8% -> 6.9% | 2% | 33 -> 36 | 1.3 |

Reading: the CHV reward stayed at about 0 for all 100 updates in every seed; the writer did not increase the
quantity it was trained on. The likelihood-gain writers increased theirs, with 77% of groups carrying no signal.

## 4. Dev diagnostics (exploratory; dev used for many decisions)

128 dev states, span scope, F1 (eval/dev/controls_span): ctrl_best 0.684, ctrl_shuffled 0.525, ctrl_answer 0.549,
ctrl_worst 0.372 (ctrl_best - ctrl_shuffled +0.160 [0.092, 0.212]); SFT 0.490; CHV 0.494 / 0.514 / 0.473;
likelihood 0.512 / 0.542 / 0.512; **same-question s17 0.505, trajectory s17 0.500**. The label-leaking controls
show that HA can detect a signal; no trained writer is far from 0.5. Audit-side diagnostics (8B writers,
shuffled and generic skills, kNN selection): AUDIT_RESULTS.md Sec. 2-3.

## 5. D1, answer-masked source episodes (run 2026-10-30, after the audit; STAGE1_COMPLETION.md)

Jobs 6670302 (H100, skills and scoring; failed afterwards in skill_stats, older skill files have no source_qid)
and 6672278 (CPU, the unchanged analyses on the same skills and deltas, commit b671948). Dev bank, 128 states.
Masking hit 127 / 128 sources, 11.0 replacements per source. The rescored unmasked contrast reproduces the
dev report (Delta_HA +0.0036).

| Writer | HA unmasked | HA masked | masked - unmasked [95% CI] |
|---|---|---|---|
| SFT | 0.490 | 0.536 | **+0.045 [+0.012, +0.081]** |
| CHV s17 | 0.494 | 0.530 | +0.036 [-0.006, +0.071] |
| CHV s29 | 0.514 | 0.496 | -0.018 [-0.059, +0.021] |
| CHV s43 | 0.473 | 0.527 | **+0.054 [+0.011, +0.089]** |
| Likelihood s17 | 0.512 | 0.520 | +0.008 [-0.020, +0.036] |
| Likelihood s29 | 0.542 | 0.500 | **-0.043 [-0.078, -0.0004]** |
| Likelihood s43 | 0.512 | 0.505 | -0.007 [-0.041, +0.033] |
| Same-question s17 | 0.505 | 0.521 | +0.016 [-0.025, +0.054] |
| Trajectory s17 | 0.500 | 0.495 | -0.006 [-0.041, +0.025] |

- CHV - SFT: unmasked +0.0036 [-0.016, +0.025]; **masked -0.018 [-0.038, -0.003]** (per seed -0.005 / -0.040 /
  -0.009).
- Skills: parse rate 100%, no truncation, copied source strings 0.8-3.1%, source gold mentioned in 0-0.8% of
  skills, masked or not.
- Reading (rule fixed in advance): HA changes with answer masking for SFT, CHV s43 and likelihood s29 (95%
  intervals exclude 0); no detectable change for the other six. Nine intervals without a multiplicity correction;
  the three changes go in both directions. The writers almost never copy answers, so the changes are not
  answer copying; they show that HA moves by up to about 0.05 when the source text is perturbed. Under masking
  the CHV - SFT contrast has the same sign as the audit result.

## 6. D2, power and interval width (run 2026-10-30, after the audit; STAGE1_COMPLETION.md)

Job 6670303 (CPU), 500 simulated audits per scenario (300 states, R = 16, three CHV seeds, preregistered rule).

| Bank | Returns | States with unequal values | P(supported), true gain 0.08 | Null: supported / harm | Median 95% CI width |
|---|---|---|---|---|---|
| Pilot (64, 32 continuations) | EM | 47% | **41.2%** | 0% / 2.4% | 0.091 |
| Dev (128, 16 continuations) | F1 | 70% | **52.4%** | 0% / 2.0% | 0.067 |

- The rule requires the point estimate to reach 0.08, so at a true gain of exactly 0.08 power cannot exceed about
  one half however many states are used. The design detected 0.08 with roughly coin-flip probability.
- The observed audit interval (0.034 wide) is far narrower than simulated: the real writers share one base and
  are strongly correlated, while the model draws independent noise per writer. Simulated power is approximate.
- The observed result (-0.016, upper bound -0.0001) lies far below 0.08 under either interval width.

## 8. Corrected-bank replication (run 2026-10-30/31, after the audit; STAGE1_REPLICATION_RESULTS.md)

All six writers were retrained on `banks/train.jsonl` (320 NQ + 320 HotpotQA) with everything else unchanged
(jobs 6673689-6673695, commit 3fbe7b4). Exploratory, second use of the audit bank.

| | Original (HotpotQA-only bank) | Corrected bank |
|---|---|---|
| Audit Delta_HA (CHV - SFT) [95% CI] | -0.016 [-0.0346, -0.0001] | -0.017 [-0.0307, -0.0038] |
| Per seed s17 / s29 / s43 | -0.020 / -0.021 / -0.007 | -0.008 / -0.015 / -0.028 |
| Decision | evidence of harm | evidence of harm |
| EM sensitivity | -0.020 [-0.042, +0.0005] | -0.018 [-0.034, -0.0027] |
| Dev Delta_HA | +0.0036 [-0.016, +0.025] | +0.011 [-0.009, +0.027] |
| CHV training reward, last 10 updates | ~0 | ~0 |

The training-bank deviation does not explain the result.

## 7. Deviations from the proposal (disclosed)

1. The trained writers used a HotpotQA-only training bank (bank-limit prefix bug, fixed afterwards); audit, dev
   and the warm start are unaffected, but no CHV writer was trained on NQ. Remedied by the corrected-bank
   replication (Sec. 8), which gives the same result.
2. 296 / 300 audit states are first search decisions (turn 0): the result concerns the first query, not the use
   of experience after retrieval.
3. Returns: token F1 instead of EM (Amendment 1, before any writer was trained).
4. The answer-masked diagnostic and the power simulation were run after the audit (Sec. 5, 6), not before.
5. Dev was opened many times for exploration; only audit numbers are confirmatory.
6. pi_0 (actor, frozen scorer and writer base) is a full-parameter SFT of Qwen3-1.7B on writer targets only
   (all 864 SFT targets are `{"episode_skill": ...}` JSON, none is an action), as in SEED's search warm start. It
   still acts: 92.8% of audit siblings are searches, 6.5% answers, 0.7% empty (`results/sibling_validity.json`), but
   it is a weaker actor than the base model (full-test EM 20.8 vs 24.9, exploratory, branch `stage2`). The result
   holds for this pi_0; a stronger actor is not tested. The same SFT broke the Qwen3-8B actor (76.7% empty
   siblings), so the 8B scale run is invalid (`chv/scale/PLAN.md` A3; `results/SCALE_TABLES.md`).

Raw data: `results/audit_final/`, `results/stage1_completion/{masked,power}/`, `results/stage1_rep/`.
