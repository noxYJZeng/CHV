# CF Amendment 4 results: 4a label recheck, 4b bounded signed-term pilot (chv/CF_PLAN.md)

Code frozen at commit 991b3af. A bug fix (e6430ad) came before the valid 4a run for seeds 29 and 43.
Outputs are in `results/cf_4/`.

| Job | Content | Elapsed (h:mm:ss, sacct) | Note |
|---|---|---|---|
| 6482897 | 4a, all four policies | 0:17:17 | grpo_s29 / s43 invalid, see below |
| 6483508 | 4a, grpo_s29 and s43 again | 0:18:01 | after the fix |
| 6482898 | 4b pilot, cond then fixed | 1:38:48 | |

## Data-integrity incident in 4a (fixed)

`VLLMPolicy` gave every LoRA request id 1, and vLLM caches adapters by integer id. In one engine, grpo_s29 and
grpo_s43 were therefore sampled with the first loaded adapter (s17).
- **How it was found:** the three seeds gave identical type values on 138 / 140 states, although their adapter
  files differ (different md5).
- **Fix (e6430ad):** one id per adapter path; an explicit id reused for another path raises an error. A test
  was added.
- **Kept valid:** pi_0 (no LoRA) and grpo_s17 (the first LoRA loaded). Only s29 and s43 were re-run; the
  invalid files are kept in `results/cf_4/invalid_lora_id/`.
- **Not affected:** step 1a (one LoRA), the 1b and Group-1 evaluations (one LoRA per process), and training
  (the actor sync uses a new id per version).
- **After the fix:** the seeds agree exactly only on degenerate states, e.g. 23 states with both type values
  equal to 1.0.

## 4a: do the old labels still hold for the trained policy?

Setup: the answer-labelled L0 states, 93 train (cf_1b_train) and 47 held-out (cf_l0_confirm). 6 type-forced
repetitions per type, state and policy; 0 forcing failures in 6,720 repetitions. F1.

| Subset | pi_0 fresh D_ans | grpo D_ans (seed mean) | per seed | grpo - pi_0 | grpo shares answer / tie / search |
|---|---|---|---|---|---|
| train (93) | +0.367 [+0.313, +0.422] | **+0.255 [+0.180, +0.330]** | .247 / .260 / .258 | -0.112 [-0.181, -0.044] | 52% / 41% / 8% |
| held-out (47) | +0.420 [+0.351, +0.489] | **+0.280 [+0.188, +0.372]** | .281 / .252 / .307 | -0.139 [-0.220, -0.056] | 55% / 40% / 4% |

Type values, means over states:

| Subset | pi_0 V_answer / V_search | grpo V_answer / V_search (s17, s29, s43) |
|---|---|---|
| train | 0.664 / 0.297 | 0.734-0.752 / 0.485-0.493 |
| held-out | 0.707 / 0.287 | 0.709-0.745 / 0.438-0.457 |

Natural answer share at these states: pi_0 about 5%, grpo 0.0-0.1%.

By source, grpo D_ans:
- train: NQ +0.247 [+0.100, +0.391], HotpotQA +0.259 [+0.176, +0.346];
- held-out: NQ +0.256 [+0.152, +0.365], HotpotQA +0.303 [+0.156, +0.454].

**Frozen outcome: retained on both subsets, so overall retained.**
- For the trained grpo Actors, answering directly is still better than searching on these states.
- The margin is about a third smaller than pi_0's, and about 40% of the states become near-ties. The reason:
  training raised the value of searching (V_search about 0.29 -> 0.47) more than the value of answering.
- The grpo Actors almost never choose to answer at these states, although answering is the better type
  there.
- Per the rule, 4c may keep the 1b labels as its training target.

## 4b: bounded signed term, lambda = 0.1 (seed 17, 5 updates)

**Frozen outcome: stability_passed = true.** Both arms pass S1-S6.

| | cond | fixed | 1b grpo_s17 (same seed and data, reference) |
|---|---|---|---|
| valid-action rate, u0 -> u4 | 0.989 -> 0.996 (min 0.989) | 0.989 -> 0.998 | not logged |
| turns, u0-u4 | 1.98-2.03 | 1.98-2.04 | 1.98-2.02 |
| train EM, u0 -> u4 | 0.227 -> 0.367 | 0.227 -> 0.367 | 0.227 -> 0.371 |
| KL, u4 | 0.010 | 0.012 | 0.013 |
| \|grad signed\| / \|grad GRPO\|, median (range) | 0.058 (0.034-0.100) | 0.062 (0.025-0.075) | - |
| cosine (signed, GRPO), range | -0.02 to +0.30 | -0.20 to +0.30 | - |
| decision token located (valid guided rows) | 100% | 100% | - |

Update 0 is collected with pi_0 and matches the 1b grpo_s17 batch (EM 0.227 in both).

Where the signed term acts:

| Guided rows | n (5 updates) | sampled the guided type | delta aligned at the decision token | median \|delta\| at the decision token | mean \|delta\| on other tokens | share of the term's mass at the decision token |
|---|---|---|---|---|---|---|
| cond, answer-guided | 56 | 0% | 100% (56 / 56) | 0.68-3.27 | 0.01-0.05 | 49-84% |
| cond, search-guided | 957 | 97% | 100% (857 / 857) | 0.003-0.029 | 0.04-0.07 | 0.6-14% |
| fixed, search-guided | 1,012 | 97% | 100% (903 / 903) | 0.002-0.027 | 0.04-0.08 | 0.5-14% |

Per update, cond had 0-24 answer-guided rows (0, 1 or 3 answer-labelled questions in the batch, times 8).

- **Answer-guided rows (cond):**
  - The Actor sampled "search" every time.
  - The answer guidance lowers that token's log-prob strongly: mean delta -0.7 to -3.3. Clipped, this gives an
    auxiliary advantage near -0.1 at the decision token, most of the term's mass on these rows.
  - So the signal sits at the right position and points the right way. It acts only by pushing down the
    sampled search tag; no answer-tag token is sampled to be pushed up.
- **Search-guided rows:**
  - The policy already searches, so delta at the decision token is near 0.
  - The term then acts mostly on the other tokens (think text, query), with |delta| about 0.05. This part is the
    same in cond and fixed.
- **Scale:**
  - The signed term's gradient is about 6% of the GRPO gradient.
  - cond and fixed follow the same training curves as grpo over 5 updates.
  - With so few answer-guided rows per update, the 4c effect on the held-out answer states may be small. 4b
    tests stability and placement, not effect size.

## What this does and does not show

- **Shows:**
  - the old labels still describe states where answering is better for the trained policy;
  - lambda = 0.1 keeps training stable over 5 updates;
  - the signed term reaches the action-type decision token with the expected sign.
- **Does not show:** whether 30 updates at this scale change the held-out action choice or F1. That is 4c.
- 4c is not started. Per Amendment 4 it needs the user's go; both preconditions (4a retained, 4b stable) hold.
