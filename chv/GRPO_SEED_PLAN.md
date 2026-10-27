# SEED-schedule GRPO baseline: plan and engineering acceptance (2026-10-26)

New CHV training is paused; this baseline comes first.

## Two different questions

| | R: reproduction attempt | X: extension of our baseline |
|---|---|---|
| init | raw `Qwen3-1.7B` (`~/scratch/models/Qwen3-1.7B`) | our pi0 (`qwen3-1.7b-chv-sft`) |
| question | does this repo's verl with SEED's recipe reach SEED's GRPO 40.8 under our full-test protocol? | how much does SEED-scale full fine-tuning add over E0 (33.28) from our own start? |

Both use the same trainer and arguments (`chv/ice/grpo_seed.sbatch`). Only R is a reproduction; X is not.

Order: (1) acceptance test, (2) vanilla evaluation (raw Qwen3-1.7B, full protocol; SEED reports Vanilla 24.8),
(3) R, (4) X only after R is read. Each training run needs its own go-ahead.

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
