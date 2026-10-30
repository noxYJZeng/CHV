# SEED-schedule GRPO baseline: plan and engineering acceptance (2026-10-26)

New CHV training is paused; this baseline comes first.

## Two different questions

| | R: reproduction attempt | X: extension of our baseline |
|---|---|---|
| init | raw `Qwen3-1.7B` (`~/scratch/models/Qwen3-1.7B`) | our pi0 (`qwen3-1.7b-chv-sft`) |
| question | does this repo's verl with SEED's recipe reach SEED's GRPO 40.8 under our full-test protocol? | how much does SEED-scale full fine-tuning add over E0 (33.28) from our own start? |

Both use the same trainer and arguments (`chv/ice/grpo_seed.sbatch`). Only R is a reproduction; X is not.

Order: (1) training manifest, (2) acceptance test, (3) raw Qwen3-1.7B evaluation (full protocol; SEED reports
Vanilla 24.8), (4) R. X is not scheduled. Authorized 2026-10-27 to run (1)-(4) and the final evaluation of R without
further confirmation; X1, CHV writer and Actor experiments stay stopped; v2_confirm stays sealed.

## Recipe (SEED `examples/seed_trainer/_common/search.sh`, repo `examples/gigpo_trainer/run_search_qwen3.sh`)

Search-R1 train.parquet (169,615, same file as SEED's `searchR1_processed_direct`, md5 6f5c1381...) minus the sealed
v2_confirm pool (1,200; `chv/scripts/make_train_manifest.py`, 168,415 rows, ids checked against row source and
text). This is a deviation from SEED's full train set, chosen to keep v2_confirm sealed; any later confirmation set
must come from outside this file. 150 updates x
128 questions x 8 rollouts, full fine-tuning (FSDP), lr 1e-6 constant with 10% linear warmup, ppo_mini_batch 512,
micro 16, KL loss 0.001 low_var_kl, entropy 0, invalid-action penalty 0.01, 4 actions, history 4, prompt 4096 (left
truncation) / response 512, `enable_thinking=False`, vLLM TP 1, plain GRPO advantage. 4 GPUs instead of SEED's 8
(same global batch). No validation in training; the final checkpoint is merged and evaluated with
`chv/scripts/eval_full.py` (51,713 records, temperature 0.4).

## Open points (not verified)

- SEED's paper says its SFT checkpoint initializes "the policy and the synchronized trajectory analyzer"; it does
  not say whether the GRPO baseline starts from that SFT checkpoint or from the raw model. The repo's Qwen3-1.7B
  GRPO launcher defaults to the raw model. R uses the raw model; this is an assumption.
- Whether SEED ran Qwen3 with `enable_thinking=False` is not stated; the repo's Qwen3 launchers all set it.
- Under the linear warmup the first update has lr 0 (`get_constant_schedule_with_warmup` at step 0); SEED's runs
  have the same property.
- Per-set gap E0 vs SEED GRPO (EM): NQ 37.9/40.0, TriviaQA 57.0/58.9, PopQA 43.2/43.5, HotpotQA 31.5/35.4,
  2Wiki 27.2/30.3, MuSiQue 8.3/12.0, Bamboogle 28.0/65.7. Bamboogle (125 questions) alone accounts for 5.4 of the
  7.5 macro points. SEED's Vanilla Bamboogle is 10.5; its jump to 65.7 under GRPO is not explained here, and R
  is the direct test of whether our setup reproduces it. Six sets without Bamboogle: E0 34.2 vs SEED GRPO 36.7.

## Engineering acceptance (`chv/ice/grpo_accept.sbatch`, checked by `chv/scripts/grpo_acceptance.py`)

Full batch (128 x 8) on 4 GPUs, 20-step schedule (2 warmup steps). A: stop after step 2; A': resume, stop after
step 4; B: uninterrupted to step 4. Pass requires all of:

| check | evidence |
|---|---|
| steps | A logged 1,2,3,4 once each; resume continued at 3 |
| data_cursor | A and B trained on the same 128 questions at each step; batches disjoint |
| lr_schedule | identical lr per step in A and B; warmup visible |
| gradients | grad_norm > 0 every step |
| ckpt_restore | per rank, save(step 2) = load(step 2): optimizer state count / step / second moment, scheduler epoch, lr, first weight shard, CUDA RNG |
| full_params | after each update with lr > 0, every actor tensor changed at the next weight sync |
| vllm_sync | after every sync, probed vLLM tensors equal the actor weights cast to bf16 (max abs diff 0) and changed after each update |
| guard_refusal | a job with a changed argument is refused before training |

Unit-tested on CPU (`tests_chv/test_grpo_guard.py`, `tests_chv/test_grpo_acceptance.py`): config refusal,
finished-run exit, partial checkpoints set aside, and that each acceptance check detects its failure.

Run guards (`chv/ice/grpo_seed.sbatch`, `chv/ice/grpo_guard.sh`), revised after review of dd9a107:
- arguments plus content fingerprints (training parquet sha256 from the manifest, initial model files, code tree)
  are stored at the first job; a later job with any difference is refused (`ALLOW_CODE_CHANGE=1` exempts only the
  code hash and logs it);
- `latest_checkpointed_iteration.txt` (written last and atomically, after all rank shards and the data cursor) is
  the authority; directories above it are interrupted saves and set aside; two checkpoints are kept so the previous
  one survives while the next is written (verl deletes before writing);
- the job stops instead of retraining when step directories exist without a tracker, when the tracked checkpoint
  is incomplete, or when steps were logged but no checkpoint exists;
- step-log lines above the resumed step are moved to `step_log.discarded.<job>.jsonl` (no duplicate steps);
- every exit after the start (including retriever failure and refusal) writes a record to `cost.jsonl`; after a
  failed record the chain stops until that job id is acknowledged (`CHAIN_ACK_FAILURE`);
- each job stops on a checkpoint before its time limit.

Acceptance verdict: `grpo_acceptance.py` exits 1 unless every check passes, and the acceptance job exits with that
code (Slurm FAILED). Sync checks need all 4 ranks, a non-zero tensor count and all seven probes in every record;
the four runs' exit codes must be 0, 0, 0, 1.

## Revision 2026-10-27 (commit 2b561ea, after review of 95482b7)

- Manifest: every excluded id must be in questions.jsonl with the same source and text as its parquet row;
  expected counts are asserted. Built by job 6622548: 169,615 -> 168,415 (nq 78,568, hotpotqa 89,847; 600 removed
  from each), input sha256 5cdea1bf..., output sha256 74bd8c1d..., questions.jsonl 95dd6da5..., splits_v2 792efe1a....
  Independent check: output = input minus the 1,200 rows in original order; no v2_confirm question text remains.
- Twin copies: `run_lock` (chv/ice/lib.sh) takes `<dir>/.lock` with an atomic mkdir holding the job id; another
  copy exits while the owner is a running job; a lock of a job that is no longer running is taken over by an atomic
  rename; if Slurm cannot be queried the job does not proceed. Used for the run directory, the merge target and each
  evaluation output directory.
- Exit record: written by the EXIT trap with `set +e`, so a failing nvidia-smi or any other command still leaves a
  failure record and the chain stops.
- Evaluation resume (`eval_full.py`): meta.json holds test parquet sha256, model / LoRA file hashes, evaluation
  code hash, retriever file identity and decoding settings; an existing directory is continued only if all match,
  and records without meta.json or with foreign ids are refused.
- Merge: `chv/scripts/check_merged.py` (same tensors and shapes as the initial model, finite, most tensors changed,
  max relative change < 0.05) runs in the acceptance job on B's step-4 checkpoint, followed by a 3-per-set smoke
  evaluation of the merged model, and again before the final evaluation of R.
- `CHV_ROOT` is the checkout the job was submitted from. The baseline runs from the ICE worktree
  `~/scratch/CHV_grpo` (branch grpo-seed = GitHub stage2), not from `~/scratch/CHV` (old commit plus rsync edits).
- Tests: 184 passed, 0 failed, 0 skipped (job 6622514, ICE CPU node, verl-webshop env).

## Execution log 2026-10-27/28

Failed jobs (engineering, design unchanged):
- 6622598 (acceptance, H100x4, 36 min): run B's optimizer shard save failed (`PytorchStreamWriter failed writing
  file`); 6622600 (raw eval, 16 min) failed writing report.json (Errno 122). Cause: scratch quota 300 GiB full.
  Fix (b097dcc): `need_space` refuses a job without quota headroom (acceptance 40 GiB, training 11 GiB per missing
  kept checkpoint + 3, final 8, eval 3); acceptance removes its weights after passing. Space freed: weights of
  the failed acceptance, HF cache of Qwen3-8B (annotator, re-downloadable), sdar-topk outputs after upload to the
  private dataset YJZENG/sdar-topk-archive and per-file verification, WebShop product data.
- 6626846 (acceptance, H100x4, 10 min): every run exited in the quota step: `find` on the not yet existing
  checkpoint directory failed under `set -euo pipefail`. Fix (aade1f9): `count_ckpts`, plus an end-to-end test of
  the grpo_seed.sbatch preamble with fake squeue / nvidia-smi / lfs.

Raw Qwen3-1.7B evaluation (6626848, H100, 58 min): 51,713 records, 51,713 unique ids, all seven sets complete;
model sha256 703c5acd..., test parquet 928e82a6..., T 0.4. Macro EM 24.87 / F1 33.19 (SEED Table 1 Vanilla 24.8).

Acceptance 6630471 (H100x4, 38 min, Slurm exit 1): steps, data_cursor, lr_schedule (0, 5e-7, 1e-6, 1e-6),
gradients, ckpt_restore (4 ranks), vllm_sync, guard_refusal, run_exit_codes, merge (266/310 tensors changed,
max rel 6.2e-5, smoke 21 questions) passed. full_params failed: after the warmup update at lr 5e-7 rank 1 of run B
saw 310 of 311 local fp32 shards change; after the next update (1e-6) all 311 changed, on every rank and process.

Criterion revision (04a9f36, decided after seeing this result; engineering check, not an evaluation metric): the
original rule assumed every update with lr > 0 moves every tensor. A warmup step can be below the resolution of
a small shard. Revised: an lr-0 update moves nothing; every peak-lr update moves every tensor; a warmup update
moves >= 99% and a later sync of the same process moves every tensor (no frozen tensor). Sync records now name
unchanged tensors. Re-evaluated on the recorded data of 6630471 (no new run): all 10 checks pass; the original
verdict is kept as acceptance.orig_6630471.json. Tests: 197 passed, 0 failed, 0 skipped (job 6657458).
Step time on H100: 62-126 s (mean 86 s).

Run R (`R_qwen3_1.7b_raw`, init raw Qwen3-1.7B, commit 04a9f36) submitted 2026-10-28: links 6657535/6657536,
6657537/6657538, 6657539/6657540, 6657541/6657542 (H100/H200 twins), final 6657543/6657544.

## Execution log 2026-10-29/30: run R finished

- Link L1 6657535 (H100x4, atl1-1-03-012-28-0, start 2026-10-29 09:07, wall 3 h 42 min, rc 0, phase train):
  all 150 steps in one job (3 h 21 min of training, 80 s/step). Twin 6657536 cancelled by race_twins.
  step_log: steps 1-150 contiguous, 19,200 question visits, 19,200 unique questions. Checkpoints 140 and 150 kept
  (21 GiB each); older step dirs hold only data.pt.
- Links L2-L4 (6657537-6657542) cancelled while pending: the run was finished, each link would only have exited
  with phase finished after its own queue wait. grpo_final checks latest == 150 itself. Design unchanged.
- Final 6657543 (H100, 1 h 19 min, rc 0): merge_check pass (310 tensors, 0 missing / extra / shape mismatch /
  non-finite, 285 changed in bf16, max rel 8.2e-4); full evaluation 51,713 records. Twin 6657544 cancelled.
- GPU time of R: 14.8 GPU-h training + 1.3 GPU-h merge and evaluation = 16.1 GPU-h.
- Result (FULL_EVAL_RESULTS.md): macro EM 35.61 / F1 43.02; raw 24.87, E0 33.28, SEED GRPO 40.8.
  R - E0 +2.33 [+1.31, +3.35], R - raw +10.74 [+9.74, +11.77] (test-question bootstrap). SEED's GRPO is not
  reproduced (-5.2 EM, one seed). No checkpoint selection, no extension.
