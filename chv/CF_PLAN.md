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
- `cf_actor_dev`, first 150 NQ + 150 HotpotQA questions.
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
- **Primary cell**: pi_0, L0 and L1 pooled, NQ and HotpotQA pooled.
- Secondary cells: each layer, each source (NQ and HotpotQA always reported separately), and the
  grpo_s29 states.

Decision for 1b:
- Proceed if, in the primary cell, the 95% CIs of both the selection gain and the guidance gain
  (correct - shuffled) exclude 0 on the positive side.
- If this holds only in secondary cells, the result is reported and the next step is decided with the
  user.
- If the guidance shifts behaviour but not return, the guidance content (not the channel) is the
  problem.
- If it shifts neither, a 1.7B policy does not follow such guidance. The language channel is then not
  supported at this scale.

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
