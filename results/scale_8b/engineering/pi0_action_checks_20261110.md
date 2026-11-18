# 8B pi_0 action checks (after the 8B audit; cited by chv/scale/PLAN.md A3)

Two follow-up checks the 8B runner ran on ICE (account gfeng46) on 2026-11-09/10, after the one-time 8B audit.
**This file is a transcription, not the raw output.** It was written on 2026-11-17 from the 8B runner's agent session
(the final messages of that session); the per-sample outputs and the two original reports stay on the 8B runner's
machine and ICE account and are not committed. Section 3 re-checks what the committed data allow.

## 1. First-step action test

Same 64 pilot questions (NQ 32, HotpotQA 32), one sample per question, the same actor prompt, temperature 1,
top_p 1 and seed for all three settings; 4,096-token limit, all 192 outputs ended naturally.

| Setting | Valid search | Valid answer | Unparsable by the env parser |
|---|---|---|---|
| Base Qwen3-8B, thinking disabled | 2 / 64 (3.1%) | 62 | 0 |
| Base Qwen3-8B, thinking enabled | 15 / 64 (23.4%) | 46 | 3 |
| 8B pi_0 (SFT), thinking disabled | 1 / 64 (1.6%) | 16 | 47 / 64 (73.4%) |

- One of the 16 pi_0 answers is an empty `<answer></answer>`; counting it, 48 / 64 (75%) are unusable. The longest
  pi_0 output is 171 tokens, so the failures are not truncation at the 512-token generation limit of the runs.
  Typical failure: repeated `</think>` followed by malformed JSON.
- Thinking enabled, re-parsed on the first 512 tokens of the same generations: 7 searches, 31 answers, 26 unparsable.
  On the full outputs the environment still extracts a search from 3 of the unparsable ones (18 extracted searches).

## 2. SFT data and prompt template

- Every SFT target is writer output `{"episode_skill": "..."}`: 918 train and 48 val examples, none with a search or
  answer action as the target. Supervised tokens are only the skill JSON and the end token; no label offset or
  truncation was found. pi_0 is this full-parameter SFT and is then used as the actor (design of Sec. 2 of the plan).
- Repeated `</think>`: with thinking disabled the Qwen3 chat template pre-fills an empty `<think></think>`, while the
  actor prompt still asks for a `<think>` block. On the same 64 prompts, base 8B closes the tag one extra time in
  52 / 64 responses (never repeated); pi_0 in 64 / 64, 27 of them 2-4 times. The inconsistency predates the SFT; the
  SFT amplifies it.
- `"error"` JSON is not in the SFT targets. Of the 47 unparsable pi_0 outputs, 46 are JSON and 30 carry an `error`
  key. Most likely the writer SFT makes the model answer the actor prompt with JSON; the exact wording and the number
  of repeats are not attributed to one factor.
- 34 of the 48 validation prompt-target pairs also occur in the training split, and validation scores the writer
  task as well, so the final validation loss (0.141) says nothing about the actor.
- Runner's recommendation: separate the writer SFT weights from the actor, make the thinking setting and the action
  prompt consistent, and validate search rate and non-empty action rate on a question-level split.

## 3. Re-checked from committed data (2026-11-17)

- `results/scale_8b/warmstart/stats.json`: 1,024 episodes, 966 kept, train 918, val 48, parse failures 0.
- 1.7B for comparison (`results/warmstart/*.parquet`): all 864 train targets are `episode_skill` JSON, none contains
  `<search>` or `<answer>`; 4 / 46 val prompt-target pairs also occur in train.
- Audit-bank sibling responses (pi_0 at decision states; reads no label):

| pi_0 | Siblings | `</think>` at least twice | At least 3 times | `"error"` key | Contains JSON |
|---|---|---|---|---|---|
| 1.7B | 2,400 | 0.0% | 0.0% | 0.0% | 0.1% |
| 4B | 2,056 | 0.0% | 0.0% | 0.4% | 3.6% |
| 8B | 760 | 28.6% | 8.3% | 53.7% | 76.1% |

Action types per scale: `results/sibling_validity.json` (8B: 7.2% search, 16.1% answer, 76.7% empty).
