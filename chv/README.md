# CHV: Counterfactually Verified Hindsight (CSE 8803, Fall 2026)

Team: Xilu Zeng, Jiawen Chen, Guohuan Feng.

This directory adds CHV on top of the SEED codebase
([jinyangwu/SEED](https://github.com/jinyangwu/SEED), Apache-2.0), commit `2cf2fad`.
Everything outside `chv/` and `tests_chv/` is SEED's code, unmodified. CHV reuses SEED's
Search-QA environment, prompt templates, action projection, EM reward, and teacher-prompt skill
insertion, so that fork banks match SEED's training-time format exactly. AI assistance (Claude) was
used to write this code and will be disclosed in the report.

## What is implemented (Stage 1 infrastructure)

| Module | Purpose |
| --- | --- |
| `search_episode.py` | Episodes in SEED's search format; restoring a fork state from its prefix; batched rollout |
| `fork.py` | Fork selection (one non-final search decision, seed 42), K siblings, R continuations, outcome-check continuations |
| `ha.py` | HA, R-pilot split-half reliability, paired stratified bootstrap, preregistered decision rule |
| `reward.py` | CHV writer reward: covariance of sigma(5 * Delta) with sibling returns; GRPO advantages |
| `scorer.py` | Delta_s with the fixed scorer pi_0 (query/answer tokens only) |
| `splits.py` | Disjoint pilot / train / dev / audit question pools and same-source target-source pairing |
| `writer_prompt.py` | Writer prompt (SEED episode-only format, reusable-procedure instruction), copying diagnostics |
| `policy_vllm.py` | vLLM sampling with per-request seeds and optional LoRA |
| `writer_trainer.py` | Stage-1 GRPO on a LoRA writer; scorer = base with adapter disabled; reward modes `chv`, `likelihood` (SEED's skill_gen reward), `same_question`, `trajectory` |
| `scripts/` | `build_sft_data`, `build_bank`, `r_pilot`, `train_writer`, `write_skills`, `score_skills`, `analyze_ha` |
| `ice/` | ICE setup and Slurm job scripts (`config.sh` holds placeholders for partition/GPU flags) |

Versions: tag `stage1-v1` (branch `chv`) is the Stage-1-only code; branch `stage2` adds `chv/stage2/`.

## Order of jobs on ICE

Cluster facts (checked 2026-10-03): account `coc`, QOS `coc-ice`; use partition `ice-gpu` (H100 x8,
H200 x8, L40S x8 nodes); GPU jobs are limited to 16 h, so trainers checkpoint every 5 updates and
resume automatically. The Search-R1 index and corpus already exist in `~/scratch/data/searchR1`.
Paths and environments are set in `chv/ice/config.sh`. Run everything from the repository root.

1. `bash chv/ice/setup_envs.sh` once (clones the `sdar` env into `chv`, installs this repo, runs CPU tests).
2. `bash chv/ice/prepare_data.sh` (CPU): Search-R1 parquet, question pools, test panels.
3. `sbatch chv/ice/retriever.sbatch` (2 x L40S); it writes its URL to `$DATA/retriever_url`.
4. `STAGE=data sbatch chv/ice/warmstart.sbatch`, then `STAGE=sft` -> pi_0.
5. `STAGE=smoke`, then `STAGE=pilot`, then `STAGE=banks` with `chv/ice/banks.sbatch`.
6. `MODE=chv|likelihood SEED=17|29|43 sbatch chv/ice/train_writer.sbatch` (6 runs);
   `MODE=same_question|trajectory UPDATES=50` (1 seed each).
7. `SPLIT=dev sbatch chv/ice/eval_ha.sbatch` (tuning, Oct 29 gate); `SPLIT=audit` once at the end.
8. Stage 2 (only if the gate passes): `COND=... SEED=17 ENV_STEP_CAP=... bash chv/ice/chain.sh 3 chv/ice/stage2.sbatch`.

## Pipeline

```bash
# 0. SEED setup: data, retriever (see SEED README / examples/search)
python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir $DATA/searchR1
bash examples/search/retriever/retrieval_launch.sh      # E5 + wiki-18, top-3, port 8000

# 1. Question pools
python -m chv.splits --train_parquet $DATA/searchR1/train.parquet --out $DATA/chv/splits.json \
    --questions_out $DATA/chv/questions.jsonl

# 2. R pilot (64 states, K=8, 32 continuations each)
python -m chv.scripts.build_bank --pool pilot --K 8 --R 32 --model $PI0 \
    --splits $DATA/chv/splits.json --questions $DATA/chv/questions.jsonl --out $DATA/chv/banks/pilot.jsonl
python -m chv.scripts.r_pilot --bank $DATA/chv/banks/pilot.jsonl --out $DATA/chv/banks/r_choice.json

# 3. Dev / audit banks (R from step 2) with paired source episodes
python -m chv.scripts.build_bank --pool audit_target --K 8 --R $R --outcome_R $R --model $PI0 \
    --splits ... --questions ... --out $DATA/chv/banks/audit.jsonl --sources_out $DATA/chv/banks/audit_sources.jsonl

# 4. Skills -> Delta -> HA
python -m chv.scripts.write_skills --sources $DATA/chv/banks/audit_sources.jsonl --model $PI0 --name sft --out sft.jsonl
python -m chv.scripts.score_skills --bank $DATA/chv/banks/audit.jsonl --skills sft.jsonl ... --scorer $PI0 --out deltas.jsonl
python -m chv.scripts.analyze_ha --bank $DATA/chv/banks/audit.jsonl --deltas deltas.jsonl \
    --chv chv_s17 chv_s29 chv_s43 --baseline sft
```

## Tests (CPU, no retriever or GPU needed)

```bash
python -m pytest tests_chv -q
```

The tests check that prompts match SEED's `SearchMemory` + `SEARCH_TEMPLATE` byte for byte, that
fork continuations keep the prefix and the forced sibling action, the HA / bootstrap / decision
logic, the reward properties, split disjointness, and that batched scorer log-probs match an
unbatched reference (tiny random model).

## Stage 2 (branch `stage2`, conditional on the Oct 29 gate)

All conditions run in one trainer (`chv/stage2/trainer.py`), so they differ only in where skills and
advantages come from:

| Condition | Skill writer for OPD | Policy-loss signal |
| --- | --- | --- |
| `seed_sync` | current policy (synchronous SEED) | episode GRPO + gated OPD |
| `frozen_sft` | pi_0 (adapter off) | episode GRPO + gated OPD |
| `frozen_chv` | pi_0 + frozen Stage-1 CHV writer LoRA | episode GRPO + gated OPD |
| `branch_adv` | none | episode GRPO + sibling rows at forks with leave-one-out advantages (BPO-style) |
| `grpo` | none | episode GRPO |

Shared recipe: actor = pi_0 + LoRA adapter "actor"; SEED's own loss functions from
`verl/trainer/ppo/core_algos.py` (PPO clip 0.2, OPD gate beta 5, OPD coefficient 0.01, low-variance
KL to pi_0 with coefficient 0.001); SEED's invalid-action penalty 0.01; a common environment-step cap
that counts branch continuations. Rollouts use vLLM with the actor LoRA re-synced after every update.

Why our own trainer instead of SEED's verl trainer: `branch_adv` needs extra fork rows inside the
batch, which cannot be verified without GPUs inside verl; one shared trainer keeps the four
conditions comparable and is fully unit-tested on CPU. Differences from SEED's published recipe
(LoRA instead of full fine-tuning; the writer uses the CHV prompt) are the same for every condition.

Evaluation: `chv/scripts/eval_policy.py` (fixed panels of at most 1,000 questions per test set,
greedy, macro EM; paired bootstrap within datasets; a 90% interval inside +-1 EM supports
equivalence). Job script: `chv/ice/stage2.sbatch`.
