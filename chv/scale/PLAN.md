# Model-scale extension: plan (fixed 2026-11-02, before any scale job ran)

Runbooks: `chv/scale/README_4B.md` (Qwen3-4B, run by Jiawen Chen) and `chv/scale/README_8B.md` (Qwen3-8B, run by
Guohuan Feng). This plan is the same for both; it may be amended only by a dated entry at the end of this file,
before the audit of the scale concerned.

## 1. Question

The 1.7B experiment found that, with Qwen3-1.7B as pi_0, the CHV writer does not raise held-out hindsight alignment over the SFT
writer (preregistered audit: Delta_HA -0.016 [-0.0346, -0.0001], evidence of harm; corrected-bank replication
-0.017 [-0.0307, -0.0038]). Does this result hold when pi_0 (actor, frozen scorer and writer base) is a larger model?

- Models: Qwen3-4B and Qwen3-8B, each in place of Qwen3-1.7B, one complete run per model.
- What this measures is HA, the agreement of skill-induced likelihood shifts with sibling returns under that
  model's own pi_0. It is not downstream agent accuracy, which is not measured here either.

## 2. What is the same and what changes

Identical to the 1.7B experiment (code on branch `project`, formerly `stage1`, unchanged; defaults of `chv/writer_trainer.py:TrainConfig`
and the job scripts):
- question pools: the committed `results/banks/splits.json` (checked byte for byte, README step 2);
- warm start: 128 training questions x 8 base-model rollouts, annotated by Qwen3-8B with the CHV writer prompt,
  SEED's SFT trainer (3 epochs, lr 5e-6, batch 8, thinking disabled);
- returns: token F1 (Amendment 1), EM as sensitivity;
- R: the pilot rule of the preregistration on 64 pilot states (32 continuations), applied by `chv.scripts.r_pilot`
  to this model's pilot bank. If no R qualifies, R = 16 and reliability is marked insufficient;
- banks: train 640 states (320 NQ + 320 HotpotQA, K = 4), dev 128 and audit 300 (K = 8), outcome continuations
  for audit, paired source episodes, selection seed 42;
- writers: CHV and likelihood-gain, seeds 17 / 29 / 43, 100 updates; same-question and trajectory reward, seed 17,
  50 updates; LoRA r 16, lr 2e-5, KL 0.01, gate beta 5, M = 4, 64 sources and 32 targets per update, 192-token
  skills, every other setting as in 1.7B;
- evaluation: greedy skills, query/answer-span scoring by the frozen pi_0, `chv.ha` HA, 10,000-draw paired
  bootstrap (seed 0), the preregistered decision rule, the reliability flag computed by the job.

What changes: `BASE_MODEL`, the data directory (`$HOME/scratch/chv_data_<scale>`), the GPU type and count of a job
and the number of chain links (`chv/ice/scale.sh`). These do not change any experimental setting.

Not retuned: the writer hyperparameters were set for 1.7B and are kept. A larger model might do better with other
settings; retuning on dev would add analyst degrees of freedom, so it is not done. This limitation is reported.

Not run at these scales: Stage 2, the kNN selector, the 8B-writer, state-conditioned and candidate-search
diagnostics of 1.7B (exploratory diagnostics of the 1.7B report, not part of the preregistered experiment).

## 3. Pilot first: throughput and budget (feasibility gate)

`PHASE=warmstart` runs the smoke test, the warm start, pi_0, the R pilot, the training bank and a 5-update profile
of the full CHV configuration (a throwaway run, `writer_chv_s17_profile`). `chv.scripts.scale_profile` then
projects every remaining job from the measured throughput and the per-job ratios of the 1.7B run, and prints GO or
OVER BUDGET.

| Scale | Budget for the whole scale (GPU-h) | Writer link limit | Bank job limit |
|---|---|---|---|
| 4B | 100 | 8 h, 1 x H100 | 12 h, 1 x H200 |
| 8B | 200 | 12 h, 1 x H200 | 16 h, 1 x H200 |

If the projection is over budget or a job would not fit its limit, the following are applied in this order, and
the first that suffices is recorded in `$DATA/chv/scale_go.txt` and in the committed profile:
1. more chain links per writer run (`WRITER_LINKS`), which changes nothing in the experiment;
2. drop the same-question and trajectory diagnostic runs;
3. train the likelihood-gain baseline with seed 17 only (the secondary comparison becomes one seed).
The CHV seeds, the number of updates, the bank sizes and R are never reduced. If 1-3 do not suffice, the scale is
not run and this is reported.

## 4. Dev phase (before the audit; exploratory)

After all writers finish: dev HA report (`eval_ha.sbatch`), span controls including the same-question and trajectory
writers (`controls.sbatch`), the answer-masked diagnostic (`post_audit_masked.sbatch`, analyses as in
PROPOSAL_COMPLETION.md D1), and the power and interval-width simulation (`post_audit_power.sbatch`, D2). These run
before the audit, as the proposal intended. Dev numbers are exploratory; nothing is tuned on them (there is nothing
left to tune). The Stage-2 gate is reported (dev Delta_HA >= 0.05) but Stage 2 is not run.

The dev results are committed and pushed before the audit is submitted (README step 7).

## 5. Audit (once per scale; confirmatory for that scale)

`chv/ice/scale_audit.sbatch` runs once: it refuses to start if its output exists, if the dev analyses of Sec. 4 are
missing or if `chv/` has uncommitted changes. It runs, unchanged from `audit_final.sbatch`:
- the primary analysis (F1, reliability flag) and its decision;
- the secondary comparison with each likelihood-gain seed;
- EM sensitivity;
- the outcome check;
- the label-leaking controls (ctrl_best / ctrl_worst / ctrl_answer vs ctrl_shuffled) and SFT vs no skill.

Decision rule: exactly the preregistered one, applied to the model's own audit bank. Supported: Delta_HA >= 0.08, all
three per-seed differences positive, 95% interval above 0. Practical equivalence: 90% interval within
(-0.03, 0.03) and audit reliability met. Evidence of harm: otherwise, if the 95% interval is below 0. Inconclusive:
all other cases.

Status: the audit bank of each scale is new (new actor, so new states, siblings and returns), and no writer or
setting has seen it, so each audit is confirmatory for its scale. Disclosure: its question IDs are those of the
1.7B audit, whose results we know; this choice was fixed here, before any scale result, to keep the comparison on
the same questions.

## 6. Across scales (descriptive)

`chv.scripts.scale_tables` puts the 1.7B audit, the 1.7B corrected-bank replication (the same procedure as the scale
runs) and each scale side by side (`results/SCALE_TABLES.md`). There is no pooled estimate and no test of a trend
across three model sizes. The two scale decisions are two separate tests; both are reported, without a
multiplicity correction. A different result at a larger scale would show that the 1.7B conclusion depends on scale
under these fixed settings. It would not show that CHV improves agents.

## 7. Failures and resubmission

Only infrastructure failures are resubmitted: node or GPU failure, out of memory, retriever or vLLM start-up
failure, preemption, or a time limit hit by a run that resumes from its checkpoint. An out-of-memory failure is fixed
only by the GPU type, the GPU count or the vLLM memory fraction, never by an experimental setting. Every resubmission
stays in `$DATA/logs/scale_jobs.txt` and in `results/scale_<scale>/compute/jobs.tsv`. A job that fails for any other
reason (a code error, a wrong input) is reported to Xilu before anything is rerun.

## 8. Outputs

`chv/ice/collect_scale.sh` copies the outputs into `results/scale_<scale>/` (the layout of the 1.7B `results/`),
committed on branch `scale-<scale>` and merged into `project` by pull request. Weights stay on ICE until they are
archived like the 1.7B weights.

## Amendments

**A1 (2026-11-05, 4B after the warm-start phase, before any dev, audit or writer job of either scale).** Fork-state
exclusions. The 4B training bank kept 564 of 640 questions (NQ 262, HotpotQA 302): for 76 questions (NQ 58,
HotpotQA 18) pi_0 made no non-final search decision in 4 episodes (72 of them answered in the first turn), and they
were excluded by the unchanged rule of `chv/fork.py` (re-sample up to `max_tries` = 4, then exclude). At 1.7B this
rule never excluded a question (640 / 128 / 300 kept), so Sec. 2 stated the bank sizes as fixed numbers. Decided,
for both scales and all banks (train, dev, audit), without any HA result of a scale seen:
- the exclusions are accepted; no bank is topped up with other questions and `max_tries` is not changed. The audit
  and dev pools are fixed question IDs, so topping up is not possible there, and the training bank follows the same
  rule. "Bank sizes are never reduced" (Sec. 3) refers to the fallbacks, not to this rule;
- each bank's kept count per data source and its excluded questions (`*.exclusions.json`) are committed and
  reported next to the results;
- the power and interval-width simulation uses the number of states of that scale's audit bank (a line count; no
  label is read) instead of 300;
- disclosure: at a larger scale the analysed states are the questions on which that pi_0 still searches before
  answering. The scale comparison (Sec. 6) is therefore over partly different question sets and stays descriptive.

**A2 (2026-11-05, 8B before the warm-start phase).** Infrastructure only. The 8B run uses Xilu's `sdar` and
`retriever` environments of the 1.7B run (read access for the 8B account) instead of a rebuilt copy, because the
scratch quota of that account cannot be raised. The package versions are those of `chv/scale/versions/` by
construction. The SFT job deletes earlier epoch checkpoints once a later one is complete (commit 4d4d834); training
and pi_0 are unchanged.

**A3 (2026-11-17, after the 8B audit; a validity finding, not a design change).** The 8B run was completed as
planned (audit 95 / 300 states after the A1 exclusions, Delta_HA +0.0006 [-0.0512, +0.0528], inconclusive), but it
is **not a test of CHV** and is reported as invalid. HA compares sibling actions of pi_0; at 8B most siblings are
not actions. Audit-bank siblings (`chv/scripts/sibling_validity.py`, reads no label; `results/sibling_validity.json`):

| pi_0 | Audit states | Siblings | Search | Answer | Empty (no action parsed) | Repeated `</think>` or `"error"` JSON |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 300 | 2,400 | 92.8% | 6.5% | 0.7% | 0.0% |
| Qwen3-4B | 257 | 2,056 | 56.5% | 37.4% | 6.1% | 0.4% |
| Qwen3-8B | 95 | 760 | 7.2% | 16.1% | 76.7% | 63.6% |

Cause, from the 8B runner's follow-up checks (2026-11-09/10, after the audit; transcribed with a re-check from the
committed data in `results/scale_8b/engineering/pi0_action_checks_20261110.md`): on 64 pilot questions, one sample each, T = 1, first-step valid searches were 2 / 64 for base Qwen3-8B
with thinking disabled, 15 / 64 with thinking enabled, and 1 / 64 for the 8B pi_0, which produced no parsable action
in 47 / 64. Two factors:
- by design (Sec. 2, unchanged since 1.7B), pi_0 is a full-parameter SFT of the base model on writer targets only:
  every SFT target is an `{"episode_skill": ...}` JSON (8B: 918 train / 48 val; 1.7B: 864 / 46), none is a search
  or answer action, and the same pi_0 is then the actor. After this SFT the 8B model answers the actor prompt with
  JSON;
- with thinking disabled the Qwen3 chat template pre-fills an empty `<think></think>`, while the actor prompt still
  asks for a `<think>` block; base 8B closes the tag a second time in 52 / 64 responses, the 8B pi_0 in 64 / 64
  (27 repeat it 2-4 times).
The 8B SFT validation split also shared 34 / 48 prompt-target pairs with its training split (1.7B: 4 / 46), so its
validation loss did not reveal the problem.

Consequences, decided without rerunning anything:
- 8B: results are committed (`results/scale_8b/`) and shown in `results/SCALE_TABLES.md` with "invalid, A3"; they
  enter no conclusion. Not rerun: a fix (separate actor and writer weights, a consistent thinking setting) changes
  pi_0 and is a different experiment, not a repair of this one; the course timeline does not allow it.
- 1.7B and 4B: siblings are actions (empty 0.7% / 6.1%), so their HA results stand as measured. Both share the
  writer-only SFT of pi_0; at 1.7B it lowered full-test EM from 24.9 (base) to 20.8 (pi_0; exploratory evaluation,
  branch `stage2`). The result is therefore stated for a pi_0 that is a writer-SFT model; whether it holds
  for a stronger actor is not tested. At 4B the label-leaking control does not separate on the audit
  (ctrl_best - ctrl_shuffled -0.045 [-0.109, +0.010]; 1.7B +0.083 [+0.024, +0.112]), so the 4B result is weak evidence
  either way.
