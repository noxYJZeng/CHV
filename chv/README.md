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
| `scripts/` | `build_bank`, `r_pilot`, `write_skills`, `score_skills`, `analyze_ha` |

Not yet implemented: the Stage-1 writer GRPO trainer, and Stage 2.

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
