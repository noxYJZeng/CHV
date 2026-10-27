# Full Search-R1 test evaluation, SEED protocol (2026-10-26)

Job 6618364 (1x H200, 2 h 06 min wall = 2.1 GPU-h; pi0 2558 s, E0 4384 s). Script `chv/scripts/eval_full.py`.
Protocol as in SEED (arXiv 2607.14777, Sec. 4.1 / Table 3): all 51,713 records of the seven test sets, sampled
decoding at temperature 0.4, at most 4 actions, top-3 E5 retrieval, history 4, prompts left-truncated to 4096
tokens. Metric: EM per set, unweighted macro average; token F1 co-reported. One sample per question
(per-question seeds), so the numbers carry sampling noise of a single draw.

E0 = Group-1 GRPO seed 17 (`runs/stage2_grpo_s17/final/actor`, LoRA, 100 x 64 x 8), the executor used by W0/X1.

| Set | n | pi0 EM | pi0 F1 | E0 EM | E0 F1 |
|---|---|---|---|---|---|
| NQ | 3,610 | 27.06 | 36.55 | 37.92 | 47.50 |
| TriviaQA | 11,313 | 44.11 | 53.58 | 56.95 | 64.89 |
| PopQA | 14,267 | 31.02 | 37.87 | 43.16 | 48.51 |
| HotpotQA | 7,405 | 17.92 | 27.20 | 31.47 | 41.13 |
| 2Wiki | 12,576 | 15.40 | 23.30 | 27.19 | 33.54 |
| MuSiQue | 2,417 | 3.06 | 8.58 | 8.27 | 14.52 |
| Bamboogle | 125 | 7.20 | 13.25 | 28.00 | 37.71 |
| **Macro** | 51,713 | **20.83** | **28.62** | **33.28** | **41.11** |

| | pi0 | E0 |
|---|---|---|
| mean actions | 2.006 | 2.867 |
| searches 0 / 1 / 2 / 3 / 4 | 0.2% / 99.5% / 0.2% / 0.0% / 0.0% | 0.0% / 20.4% / 72.4% / 6.5% / 0.6% |
| episodes with an invalid action | 0.44% | 0.02% |
| no final answer | 0.08% | 0.64% |
| prompts left-truncated | 40 | 4 |

Reference (SEED Table 3, Qwen3-1.7B, macro EM): Vanilla 24.8, GRPO 40.8, SEED 42.2.
Our earlier subset numbers (<= 1000 per set): pi0 21.4; Group-1 GRPO ~31.5.

Reading:
- The full test set does not change the picture: pi0 20.8 vs 21.4 on subsets, E0 33.3 vs ~31.5. The gap to SEED's
  GRPO (40.8) is 7.5 EM and is not an evaluation-protocol artefact.
- Remaining differences from SEED: training scale (6,400 vs 19,200 question visits), LoRA vs full fine-tuning
  (lr 1e-6), our pi0 is our own SFT model (SEED's vanilla 24.8 is higher than our pi0 20.8), single seed.
- Smoke run (3 per set, E0) was clean before the full runs. The vLLM "engine core died" line at the end of the log
  is at shutdown, after report.json was written.

Raw data: `results/eval_full/{pi0,e0}/records.jsonl` (actions, responses, answer, EM, F1 per question).
