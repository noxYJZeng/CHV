# Counterfactual-grounded local guidance (fixed 2026-10-19, before any result of this plan)

Group 1 (`ACTOR_RESULTS.md`) found no Actor difference between writers. That result does not separate
"the distillation channel is too weak" from "the existing skills carry no useful information". This plan
keeps the CHV line (counterfactual outcomes -> guidance -> Actor), changes the object from cross-question
experience to guidance for the current decision state, and tests the links one at a time.

Core method being tested: at one decision state, outcomes of contrasting branches train a writer to
produce local guidance that does not reveal the answer. Its effect is checked by independent execution,
and it is then distilled into an Actor that runs without guidance.

Steps 1b, 2 and 3 are conditional. Only step 1a is implemented now.

## Data
- `cf_actor_dev`: 1,000 NQ + 1,000 HotpotQA questions from the second-round Actor training pool.
  - Questions drawn by any Group-1 run (seeds 17 / 29 / 43, updates 0-99) are excluded. These are
    reconstructed from the trainer's sampling rule.
  - `cf_actor_dev` is removed from the Actor training pool of every later run. File: `splits_cf.json`.
- `confirm_panels.json`: new confirmation panels. 1,000 questions per Search-R1 test set, drawn from the
  test questions not in `test_panels.json`, for 6 sets.
  - Bamboogle has no unused question, so it is reported on the old panel only.
  - Not opened before the final step-3 evaluation.
- The old test panels took part in designing this plan. They are still reported, but conclusions rest on
  `confirm_panels.json`.
- `v2_confirm` (1,200 questions, never opened) is used once, in step 2.

## Two different branch estimands (kept apart in code and reports)
- **Type value** V_type(h): the expected return when, at state h, the current policy takes an action of
  a given type (`search` or `answer`), with the concrete query or answer re-sampled in every
  repetition. Used in steps 1a and 1b. Code: `chv/type_value.py`.
- **Action value** G(h, a): the return of one fixed concrete action a, repeated over continuations.
  This is the writer-training bank for step 2. Code: `chv/fork.py` (existing).

## Step 1a: can state-dependent counterfactual information, given as answer-free guidance, change behaviour and raise return?

States:
- `cf_actor_dev`, NQ and HotpotQA questions 6-155 of each source (150 + 150) in the split order. The
  first 5 of each source were the smoke test and never enter the formal analysis (Amendment 2).
- Two policies: pi_0, and the Group-1 Actor `stage2_grpo_s29/final` (single-search, 2.00 turns).
- Per question and policy:
  - an L0 state: the start of the episode;
  - an L1 state: the state after the first retrieval, taken from a natural rollout whose first action
    is a search, with up to 4 rollouts.
- Questions without an L1 state are recorded as unavailable and not replaced.

Type-forced resampling: each repetition is generated independently.
1. Sample a natural response at h (temperature 1.0).
2. If its type equals the target type, keep it.
3. Otherwise keep its text up to and including the first `</think>` (empty if there is none), append
   the target tag, and let the same policy generate the query or answer until the closing tag.
4. The episode is then continued by the same policy, without guidance, to the end (at most 4 turns).
- Whether each repetition was forced is recorded, along with the natural type frequency.
- Return = token F1 of the final answer (Amendment 1). EM is co-reported.

Samples per state (all seeds disjoint):
- A half: 6 repetitions per type; it builds the guidance and the selection.
- B half: 6 repetitions per type; it evaluates the selection.
- C: guidance execution, 8 samples per condition.

Definitions:
- D_A(h) = V_A(search) - V_A(answer); D_B is the same on the B half.
- A state is **decisive** if |D_A| >= 0.2. Other states are **near-tie** and are reported separately.
- Correct guidance for a decisive state names the type with the higher A-half value, using one of two
  fixed answer-free texts:
  - search: "Guidance for this step: the information so far is not sufficient. Search for the
    missing fact before answering."
  - answer: "Guidance for this step: the information so far is sufficient. Give your final answer now
    instead of searching again."
- Shuffled guidance: the correct guidance texts permuted over the decisive states of the same
  (policy, layer, source) cell. This keeps how often each text appears and removes the state
  information.
- Guidance is inserted exactly as SEED's teacher prompt (`chv.scorer.skill_prompt`), only at h. The
  continuation runs without guidance.

Conditions executed in C:
- Decisive states: none / correct / shuffled.
- Near-tie states: none.

Outcomes, all on independent samples:
1. **Selection gain**: mean over states of [decisive] x (V_B(type chosen by A) - V_C(none)). Selection
   uses the A half and evaluation uses B, so the same samples are never used for both.
2. **Guidance gain**: on decisive states, V_C(correct) - V_C(shuffled). Also reported: correct - none.
3. **Behaviour shift**: on decisive states, the share of next actions whose type matches the A-half
   choice, under correct vs shuffled vs none.
4. Diagnostics, with no decision attached:
   - the split-half correlation of D_A and D_B;
   - the sign agreement on decisive states;
   - the mean D (the average "search more" value);
   - the forced share;
   - the non-cross-fitted oracle.

Uncertainty: bootstrap over questions (L0 and L1 of one question resampled together), B = 10,000, 95%
CIs.
- **Primary cell** (Amendment 2): pi_0, L1, NQ and HotpotQA pooled.
  - All pi_0 L1 states of the 300 formal questions, planned 300 (one per question; unavailable ones are
    recorded and not replaced). No state is selected or dropped by its labels or returns.
  - Pooling: every state has equal weight, so the two sources are weighted by their L1 state counts
    (planned 150 : 150).
  - Removing L0 is not by itself a guarantee of more power; the sample size above is fixed in advance
    and not extended after the run.
- Secondary cells: pi_0 L0, L0 and L1 pooled, each source (NQ and HotpotQA always reported
  separately), and the grpo_s29 states.

Decision for 1b (frozen with Amendment 2; not changed after the formal results):
- Gates, F1, primary cell: the 95% CI lower bounds of both
  - the selection gain, and
  - the guidance gain (correct - shuffled)

  are > 0.
- **Contrast sufficiency**: correct vs shuffled carries state information only if the primary cell has
  at least 30 decisive states and each label (search, answer) is at least 10% of them. If not, the
  guidance gate is reported as not evaluable ("insufficient contrast"), 1b does not start, and the
  primary cell is not replaced.
- Reported with the gates, not gated:
  - the label shares over all primary states (search / answer / near-tie);
  - the share of decisive states whose shuffled text differs from the correct one;
  - correct - none. A positive correct - shuffled can come from shuffled guidance being harmful, so it
    does not alone show that correct guidance helps;
  - correct - shuffled on the decisive states whose shuffled text differs (auxiliary subset). The gate
    uses all decisive states, including those whose shuffled text equals the correct one.
- If the gates hold only in secondary cells, the result is reported and the next step is decided with
  the user.
- If the guidance shifts behaviour but not return, the guidance content (not the channel) is the
  problem.
- If it shifts neither, a 1.7B policy does not follow such guidance. The language channel is then not
  supported at this scale.

### Amendment 2 (2026-10-19, before the formal 1a run)

This is a design revision prompted by the smoke-test results.
- The smoke test (job 6404070; 5 NQ + 5 HotpotQA questions, 20 states per policy) was run to check the
  code. Its outputs, including F1 values and the action-type labels, were inspected.
- It showed that the pi_0 L0 labels hardly vary: forced answers at L0 are closed-book and get F1 about
  0.004, so all 7 decisive pi_0 L0 states were labelled "search". The shuffled guidance then equals the
  correct guidance, and the correct-vs-shuffled control degenerates.
- So, with the current model, sample and prompt protocol, L0 provides almost no state-conditional
  contrast. This is not a claim that L0 can never test it.
- Revision: the primary cell moves from pi_0 L0+L1 pooled to pi_0 L1. Contrast sufficiency, the label
  and shuffled-differs shares, correct - none and the auxiliary subset were added as above.
- The smoke questions and all their states are excluded from the formal analysis (the formal run
  starts at question 6 of each source; `chv/scripts/cf_1a.py` asserts there is no overlap).

## Step 1a-L0 (confirmation, fixed 2026-10-20 before its run)

Why: step 1a failed its primary gate (pi_0 L1). In secondary cells, pi_0 L0 showed correct - none
+0.063 [+0.035, +0.092] and correct - shuffled +0.053 [+0.022, +0.085] (F1). This step checks that
signal once on new questions, and asks whether it needs the state-specific label or whether one fixed
search text for every question gives the same gain.

Data:
- New pool `cf_l0_confirm`: 500 NQ + 500 HotpotQA, drawn from `splits_cf.json` train (seed 2028).
  - Group-1-drawn questions are excluded.
  - The pool is removed from train (`splits_cf_l0.json`).
  - It does not touch `cf_actor_dev`, `confirm_panels.json` or the v2 pools.
- No step-1a question or state is reused.

Measurement: as in step 1a, for pi_0 at L0 only (no L1, no grpo_s29).
- Type-forced A / B halves of 6 repetitions per type; the concrete query or answer is re-sampled each
  time.
- Decisive if |D_A| >= 0.2 (F1); shuffled guidance is permuted within source.
- C conditions, 8 executions each:
  - none: all states;
  - fixed: the search text of step 1a, identical for every question, at all states;
  - correct and shuffled: decisive states.

Primary analysis (F1; cell pi_0 | L0 | NQ+HotpotQA; decisive states, each with equal weight; bootstrap
over questions, B = 10,000, 95% CI):
- G1 = correct - none;
- G2 = correct - fixed.

The fixed text equals the correct text on every search-labelled state.
- Paired evaluation: on those states, "correct" reuses the same 8 "fixed" executions. These are
  independent of the A half that built the label, so their G2 difference is exactly 0, and every
  decisive state stays in the denominator. This avoids independent sampling noise from identical
  interventions swamping the few answer-labelled states. (Shuffled executions are always independent,
  as in step 1a.)
- G2 therefore measures only what the state-specific label adds, through the answer-labelled states
  (about 4% of states, about 40 expected; not a power guarantee).
- The sample is fixed at 1,000 questions and not extended after the run. A G2 CI that includes 0 means
  "the extra gain from conditioning is not established". It is not evidence of equivalence.

Reported, not gated:
- correct - shuffled;
- fixed - none, on decisive states and on all states;
- correct - fixed on the answer-labelled states;
- the label shares;
- selection gain;
- the behaviour match;
- every per-source cell;
- the EM versions.

Decision (`type_value.l0_confirm_decision`, frozen):

| Result | Next step |
|---|---|
| G1 and G2 lower bounds > 0 | 1b on this L0 distribution: can training retain it? |
| G1 > 0, G2 not | Guidance helps but is not separated from the fixed search text. Internalising generic guidance can be tested; the gain is not attributed to counterfactual conditioning |
| G1 not > 0 | Not replicated: stop this action-type guidance variant. Keep the result that label selection has value |

Fixed wording of the results:
- If G1 passes and G2 does not, the report says: "correct guidance has a gain over no guidance, but
  state conditioning has not been shown to beat the fixed search text".
- The main conclusion is limited to the decisive L0 states as judged by the A half.

Not changed after the run. Cost: about 30 min on one H200 or H100 (`chv/ice/cf_l0_confirm.sbatch`).

## Step 1b (conditional): is the guided behaviour retained by training?
- 30 updates, otherwise the Group-1 recipe. Training forks are decisive states from `cf_actor_dev`-
  disjoint training questions, measured as in 1a with the current Actor.
- Teacher = current Actor with guidance at the fork state only.
- Arms:
  1. Group-1 gated OPD loss, lambda = 0.01, correct guidance (the old channel).
  2. Signed term, lambda*, correct guidance.
  3. Signed term, lambda*, shuffled guidance.
  4. GRPO with a matched environment-step budget.

  3 seeds each.
- Signed term: on the response tokens of the Actor's own step at a fork state,
  A_tok = A_ep + lambda * clip(l_guided - l_plain, -1, 1). Here l = log pi_old(token | context, prefix),
  and the PPO-clip objective and KL are as in Group 1.
- lambda* is calibrated once on a 3-update pilot of arm 2. The rule is: the median of
  |lambda* x clip(...)| equals 0.25 x the median |A_ep| over groups with unequal returns. Arms 2 and 3
  use the same lambda*.
- Outcomes, without guidance, on held-out decisive states:
  - mechanism: the share of next actions of the correct type;
  - executed return at those states;
  - Actor-dev EM / F1.

  Near-tie states are reported separately.
- A 3/3-seed same-sign result for arm 2 vs arm 3 is a condition to continue, not evidence that the
  effect exists.

## Step 2 (conditional): does counterfactual training make the writer produce better guidance?
- Writer = pi_0 + LoRA.
  - Input: state h plus the contrast table (A-half results; answer strings masked as `[ANSWER_k]`).
  - Output: guidance of at most 64 tokens.
  - Guidance containing a sibling answer, a continuation answer or a gold alias is discarded.
- Decision types: search vs answer, query rewriting, second-entity retrieval, evidence checks. Natural
  sibling queries are taken from the action-value bank.
- Reward: executed gain, i.e. the return of the next step sampled with the guidance minus without it,
  with continuations independent of the writer's input.
- A cheaper candidate-reranking proxy may replace it only if, within the same state, its ranking of
  different guidance texts predicts their executed-gain ranking. Pooling across states measures state
  difficulty, so it is not used.
- Comparisons on held-out states (`v2_confirm`, opened once):
  - CHV writer vs the initial writer with the same input;
  - CHV writer vs an SFT writer trained on the same tables.

  Also reported: how much of the label-guidance gap from 1a is closed. 3 writer seeds (17 / 29 / 43).

## Step 3 (conditional): does the writer improvement become Actor gain?
- Arms:
  1. GRPO with a matched environment-step budget;
  2. direct branch training: a step-level preference loss on the best/worst sibling pair, forced
     siblings included;
  3. initial writer;
  4. SFT writer;
  5. CHV writer.
- 5 Actor seeds, 100 updates.
- Seed mapping, fixed now: Actor seeds 17 / 29 / 43 / 59 / 71 use writer seeds 17 / 29 / 43 / 17 / 29.
  No writer is selected using confirmation results.
- Development uses `cf_actor_dev`. The final evaluation is run once on `confirm_panels.json`, and the
  old panels are reported alongside.
- Uncertainty: paired seed-level interval (n = 5), with the question bootstrap next to it.
- From Group-1 seed variance, 5 seeds resolve roughly 2.5 EM. This is a budget estimate, not a
  detection limit; conclusions follow the observed paired differences and intervals.
- "CHV writer > SFT writer" and "CHV writer > direct branch training" are separate conclusions and are
  reported separately.
