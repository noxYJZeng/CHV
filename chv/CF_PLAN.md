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

## Step 1b: is the guided L0 behaviour retained by training? (frozen 2026-10-20, before any 1b run)

Amendment 3 (before 1b started).
- **Why:** step 1a-L0 confirmed, on decisive L0 states, both correct - none and correct - fixed search
  text (CF_L0_RESULTS.md). The question is now whether training retains two things:
  - the generic part of the gain, which the fixed text also gives;
  - the state-specific part.

  Correct vs shuffled cannot separate these two, so the shuffled arm is replaced by a fixed-text arm.
  There are still 4 arms and no extra runs.
- **Distribution:** L0 (episode start), not the earlier "fork states measured with the current Actor".

Data and labels:
- Training pool `cf_1b_train`:
  - 1000 NQ + 1000 HotpotQA from the train pool of `splits_cf_l0.json` (seed 2029);
  - Group-1-drawn questions excluded;
  - removed from train (`splits_cf_1b.json`).
- Labels: pi_0 type values at L0 with the A-half protocol (6 type-forced repetitions per type). Decisive if
  |D| >= 0.2, labelled by the sign of D. Measured once, before training, with pi_0 (not re-measured with
  the current Actor; 30 updates move the policy little, and every arm sees the same labels).
- All arms train on the whole pool with the same per-seed question order. Only decisive questions get a
  teacher prompt.

Arms (3 seeds each: 17 / 29 / 43; 30 updates; otherwise the Group-1 recipe):

| Arm | Loss on guided rows | Guidance text | Purpose |
|---|---|---|---|
| grpo | none (GRPO only) | none | overall value of adding guidance |
| fixed | signed term, lambda* | the search text at every decisive state | the generic search-hint gain |
| cond | signed term, lambda* | the state's label text | main arm |
| gated | Group-1 gated OPD, coefficient 0.01 | the state's label text | is the old auxiliary weight enough? |

- fixed and cond use the same training states, the same position, the same mask and the same lambda*.
  The only difference is which text the teacher sees.
- Guided rows are the L0 step (first turn) of each decisive question's episodes. The teacher is the
  current Actor with the guidance inserted as SEED's teacher prompt (`skill_prompt`). The labels and the
  guidance enter only the training teacher; Actor sampling and all evaluation are without guidance.
- Signed term, on the guided rows' response tokens:
  A_tok = A_ep + lambda* x clip(l_guided - l_plain, -1, 1), with l = log pi_old(token | context). PPO-clip,
  the KL term and everything else are as in Group 1. There is no OPD loss in the signed arms.
- lambda* is computed by one rule, before training, on 3 collection rounds of pi_0 with correct guidance
  (pilot seed 5, no update): median |lambda* x clip(...)| over guided tokens = 0.25 x median |A_ep| over
  episodes in groups with unequal scores. fixed uses the same number.
- **Compute match:**
  - grpo has the same updates, questions and environment-step schedule.
  - The extra teacher forward passes are not matched.
  - The label rollouts are a one-time cost shared by all guided arms and are also not matched: 2,000
    questions x 12 type-forced episodes. This is reported.

Evaluation (no guidance), per trained Actor and once for pi_0:
- Held-out: the 1,000 cf_l0_confirm L0 states with their A-half labels from step 1a-L0 (418 decisive,
  47 answer-labelled). 8 executions each of the natural next action, then continued to the end.
  Recorded: match with the label, search share, F1, EM.
- cf_actor_dev (2,000 questions), greedy: EM and F1.

Primary mechanism comparison: cond - fixed, match rate on the answer-labelled held-out states. Per
state, take the seed mean of each arm, then bootstrap over states (B = 10,000); per-seed differences pair
equal seeds.
- Always reported with it:
  - the match rate over all decisive states;
  - the search-labelled states;
  - near-tie states;
  - F1 and EM on each subset;
  - dev EM / F1;
  - every comparison in `chv/cf_1b_analysis.py`: cond - grpo, fixed - grpo, cond - gated, gated - grpo,
    and each arm - pi0.
- An overall match rate alone cannot count as success: "always search" would score 371/418 on decisive
  states.

Frozen rule for expanding to a writer trial (`cf_1b_analysis.decision`). All three must hold:
1. the primary comparison's 95% CI lower bound is > 0;
2. all 3 seed differences are > 0;
3. cond - fixed on the match rate over all decisive states is > 0 (point estimate; this guards against
   gaining the answer-labelled states by losing the search-labelled ones).

A mechanism improvement supports a writer trial. It is not a task-performance gain. EM / F1 are always
reported alongside.

Scale: if neither method acts on non-decisive states, the 1a-L0 effects over all 1,000 questions are
- guidance vs none: about 0.053 x 418/1000 = +2.2 F1 points;
- conditional vs fixed: about 0.017 x 0.418 = +0.7 F1 points.

This is not an upper bound on a training effect, but a short run should not be expected to give a 2-3
point EM gain.

Not decided in advance: the full writer and large Actor runs. Expansion follows the rule above only.

Cost:
- prep (labels, pi_0 evaluation, calibration): about 1-2 GPU-h;
- 12 runs of about 1 GPU-h of training plus evaluation;
- 4 jobs (one per arm, 3 seeds in turn), at most 8 GPU-h each, two at a time.

## Amendment 4 (2026-10-22, after 1b; fixed before any of its runs)

- **Why:** in 1b the frozen lambda* rule divided by the median |clip(delta)| over guided tokens. That median
  is about 8e-5 (most guided tokens hardly change with the guidance), so lambda* = 1640. The rule did not
  bound the tail, which was a design omission. The signed term was no longer an auxiliary term: both signed
  arms collapsed, and 1b did not answer its mechanism question (CF_1B_RESULTS.md). The 1b results and the
  1b decision stay as recorded.
- **What stays open:** whether a stable training run retains the conditional gain at L0.
- **Not done now:** a larger gated coefficient. The gated term is a non-negative gated NLL toward the
  teacher, not a signed advantage, so raising its coefficient need not bring back the answer behaviour. No
  writer training.
- Order: 4a and 4b first (they may run at the same time); 4c only if both allow it and the user agrees.

### 4a: do the old labels still hold for the trained policy? (diagnosis)

The labels were measured with pi_0. Training improves search, so the better action type of a question may
change. Retaining "answer" is only a sensible target where answering is still better for the trained
policy. Remembering pi_0's old preference is not a success criterion.

- States: the answer-labelled L0 states, 93 of cf_1b_train (training targets) and 47 held-out of
  cf_l0_confirm (the 1b evaluation states).
- Policies: the three 1b grpo Actors (seeds 17 / 29 / 43, final), and pi_0 re-measured with fresh
  repetitions. The fresh pi_0 measurement separates a change from training from regression to the mean,
  since the states were selected on pi_0's A half.
- Protocol as in step 1a: 6 type-forced repetitions per type and state, the content re-sampled within the
  type, each policy continuing its own episode; temperature 1, seed 600,000. F1.
- D_ans = V_answer - V_search per state; for grpo the mean over the 3 seeds per state. Bootstrap over
  states (B = 10,000).
- Frozen outcome per subset, on grpo D_ans:
  - retained: 95% CI lower bound > 0;
  - vanished: point estimate <= 0;
  - weakened: otherwise.

  Overall: retained only if both subsets are retained; vanished if either is vanished; otherwise weakened.
- Reported with it: pi_0 fresh D_ans, grpo - pi_0 (paired by state), per seed, per source, the shares with
  D_ans >= 0.2 / <= -0.2, the natural answer share of each policy at these states.
- **Use:** only "retained" lets 4c keep the 1b labels as its training target. Otherwise the target is
  updated (for example labels measured with the current policy) and decided with the user. This is a
  mechanism diagnosis; the step-1a-L0 confirmation stands as recorded.
- Code: `chv/scripts/cf_4.py relabel`, `chv/cf_4_analysis.relabel_report`; job `chv/ice/cf_4_relabel.sbatch`.

### 4b: short stability pilot with a fixed, bounded signed term

- A_tok = A_ep + 0.1 x clip(sg[delta], -1, 1) on the guided rows' response tokens, so the auxiliary
  advantage is at most 0.1 in absolute value. lambda = 0.1 is an engineering setting, fixed; there is no
  automatic scaling by the inverse of a median or a quantile. Whether anything is learned at this scale is
  for the experiment to show.
- Arms cond and fixed (as in 1b, same labels, rows, mask and lambda); seed 17; 5 updates; cf_1b_train.
  Everything else as in 1b. No evaluation.
- Logged per update (`--cf_diag 1`):
  - the gradient norms of the GRPO part and of the signed part separately (first minibatch, before its
    step, ratio = 1, no KL, before clipping), their cosine, and the total clipped-step norm;
  - at the action-type decision token (the response token that covers the first letter of the first
    `<search>` / `<answer>` tag; `chv/cf_diag.py`): delta's direction and size, split by guided type and
    by the chosen type, against delta on the other tokens, and the share of the signed term's mass at the
    decision token;
  - whether the decision token is located and inside the guided row's mask;
  - valid-action rate, KL, turns, train EM / F1.
- Frozen stability rule (`chv/cf_4_analysis.pilot_report`), per arm, all must hold:
  - S1: the valid-action rate at every update 1-4 is >= the update-0 rate - 0.05;
  - S2: mean turns at every update 1-4 is <= the update-0 turns + 0.5;
  - S3: train EM, mean of updates 3-4, is >= mean of updates 0-1 - 0.05;
  - S4: median over updates of |grad signed| / |grad GRPO| is <= 1 (the term stays auxiliary);
  - S5: the decision token is located in >= 95% of guided rows with a valid action;
  - S6: at the decision token, delta points to the guided type (> 0 if the sampled action has the guided
    type, < 0 otherwise) in > 50% of rows with |delta| > 1e-3, for each guided type the arm uses (cond:
    answer and search; fixed: search), with >= 20 such rows each.

  stability_passed = both arms stable. Update 0 is collected with pi_0 and equals the 1b grpo_s17 batch.
- A failure is reported with the diagnostics; any change of lambda or of the mask is a new amendment.
- Code: `chv/scripts/cf_4.py pilot`; job `chv/ice/cf_4_pilot.sbatch`.

### 4c (only after 4a = retained and 4b = stability_passed, and the user's go)

- cond vs fixed, lambda = 0.1, 3 seeds (17 / 29 / 43), 30 updates; otherwise as in 1b. The four-arm matrix
  is not re-run.
- Evaluation without guidance as in 1b. Primary: cond - fixed, match rate on the answer-labelled held-out
  states, with the 1b expansion rule (`cf_1b_analysis.decision`). Always reported alongside: action
  choice on all subsets and true F1 / EM, held-out and dev.
- The 1b grpo runs are reused as the reference only because data (cf_1b_train, question order per
  seed), optimisation settings and the evaluation are identical, and the grpo code path is unchanged
  (Amendment 4 only adds logging). If any of this changes, a matched grpo baseline is run.
- No writer training.

#### 4c go (user, 2026-10-22, after 4a = retained and 4b = stable)

- Run as frozen above: lambda = 0.1, 3 seeds, 30 updates. The coefficient and the sample distribution are not
  changed on the basis of the 5-update curves.
- **S1-S6 across all 30 updates.** Every 4c run logs the 4b diagnostics, and `pilot_report` is applied to all
  30 updates (S1 / S2 at every update, S3 on the last 2 vs the first 2).
  - A failing run is reported with its diagnostics.
  - These checks do not enter the expansion decision.
- **Adapter record.** Each evaluation records the adapter path, the vLLM LoRA ids in that engine, and the
  adapter's sha256.
- **Reported, not gated: the no-guidance decision-token probability.**
  - Context: the L0 prompt + "<", which is how 99.7% of pi_0's no-guidance L0 responses start.
  - Measured: the next-token probability of "answer" and "search", for pi_0, the 1b grpo Actors and the 4c
    Actors, at all 1,000 held-out states. One engine is used, with one LoRA id per adapter.
  - Reported: p_answer / (p_answer + p_search) and the log-odds, compared as in 1b (cond - fixed etc., by
    subset).
  - Purpose: to tell "the probability moved but the sampled action did not change yet" from "nothing was
    learned".
- **Wording of the outcome:**
  - **If the frozen rule fails:** this bounded signed-term version showed no retention gain on the current data
    and training budget. No wider claim.
  - **If it passes:** there is a basis for the next step (a writer trial). It is not a task gain.
- Code: `chv/ice/cf_4c_arm.sbatch` (ARM = cond / fixed), `chv/ice/cf_4c_final.sbatch`
  (`cf_4 probs`, `cf_4 analyze4c`).

## Amendment 5 (2026-10-23, after 4c; fixed before its runs): supervision at the decision position

### Why

- 4c ends under its frozen rule (CF_4C_RESULTS.md). What 4c showed:
  - training was stable, and the signal sat at the right position;
  - the old labels still have value on average (4a);
  - but the conditional term did not produce the expected state-specific change, not even in the no-guidance
    probability.
- So that failure is no longer read as "too few samples to see a learned change". lambda of the signed term
  is not tuned further.
- **Mechanism to test:** the signed term mainly gives a negative advantage to the sampled search tag. At one
  softmax position, the update this gives the answer logit is proportional to p_answer, which is about e^-12
  after training. So recovery is possible in principle but slow against the steady push of GRPO.
- Distribution matching gives direct positive supervision for answer whenever the teacher gives it mass, even
  if the student never samples it. Forward-KL distillation is an existing method. What is tested here is
  whether it solves this transfer problem.

### Loss

L = L_GRPO + beta x mean over h of D(h), where:
- h ranges over the 842 decisive L0 training states of cf_1b_train (1b labels; 93 answer, 749 search);
- every state is used once per update, split into one chunk per minibatch;
- the decision position is the plain L0 prompt + "<" (99.7% of pi_0's no-guidance L0 responses start with
  "<"; the next token is the search or answer tag).

| Arm | D(h) | Question |
|---|---|---|
| distill_correct | KL(sg[q_s(. \| h)] \|\| p_theta(. \| h)) over the full vocabulary; q_s = frozen pi_0 with the state's label guidance in the prompt | can the language guidance be learned? |
| distill_fixed | the same, with the search guidance at every state | is a conditional difference learned (vs distill_correct)? |
| label | -log p_theta(label tag \| h) | can the same counterfactual information be learned directly? |

- The student always reads the plain context.
- The teacher is frozen pi_0 (all adapters off), which 1a-L0 showed uses the guidance. Its distribution is
  computed once and stored in float32.
- **beta = 1.0, fixed.** This is an engineering choice: D is in nats per state and averaged over states, at unit
  weight. It is not calibrated from the inverse of a near-zero quantity.
- Everything else is as in 1b / 4c: GRPO on the whole pool, seed 17, 30 updates, grad clip 1.0. There are no
  guided rows and no signed term.
- Logged per update: D and the answer-tag share p_answer / (p_answer + p_search) at the training states, split
  by label; GRPO vs D gradient norms (first minibatch, before the step); valid-action rate, turns, KL, train EM.

### Fit check (one seed; not a three-seed experiment)

**Frozen rule `channel_established`** (`chv/cf_5_analysis.fit_report`), for distill_correct and for label. All
four must hold:
- F1: final answer-tag share on the 93 answer-labelled training states >= 0.5 x the teacher's share there
  (label arm: >= 0.5);
- F2: that share is >= distill_fixed's final share + 0.2;
- F3: final answer-tag share on the 749 search-labelled training states <= 0.1 (it does not answer
  everywhere);
- F4: S1-S3 of Amendment 4 hold over all 30 updates.

Training-set fit only shows that the optimisation channel works. It is not a generalisation gain.

**Reported, not gated** (single seed; bootstrap over states only):
- held-out (the 1,000 cf_l0_confirm states, no guidance): action choice (match by subset), F1 / EM;
- dev EM / F1;
- the no-guidance decision-token probability;
- the adapter path, ids and sha256;
- comparisons: distill_correct - distill_fixed, label - distill_fixed, distill_correct - label, each - grpo_s17
  (1b), distill_correct - cond_s17 (4c), - pi_0. The references are reused: same seed, data, settings and
  evaluation.

### Use

- If the channel is established with the correct label guidance, the next step swaps the label guidance for
  writer-generated skills. That cleanly tests whether counterfactual training improves the writer.
- Neither that step, nor three seeds, nor longer training is decided now.
- No writer training.
- Code: `chv/stage2/trainer.py` (cf_distill, cf_label, cf_beta), `chv/cf_5_analysis.py`,
  `chv/ice/cf_5_arm.sbatch`, `chv/ice/cf_5_final.sbatch`.

## Amendment 6 (2026-10-23, after Amendment 5; fixed before its run): routing vs execution diagnosis

### Why
- In Amendment 5, distill_correct learned the conditional choice on the training states, and it partly carried
  over to held-out states (answer-state match +0.26 vs distill_fixed). But return fell: dev EM was -3.2 vs
  distill_fixed and -4.75 vs grpo.
- Converted to state equivalents on the held-out states, relative to distill_fixed:
  - about +12.4 correct choices on the 47 answer states;
  - about -21.1 correct choices on the 371 search states;
  - near-tie states also answer more.
  So the recall gain on the answer states does not by itself mean better decisions.
- Two explanations need different fixes:
  - (a) the decision term damaged content generation (the gradient was 7-11x GRPO's; training return was lower);
  - (b) the state selection is not accurate enough.
- 4a measured the value of answering directly for the grpo Actors, not distill_correct's answer quality.
- This is a mechanism diagnosis on data already opened (cf_l0_confirm held-out states). It is not a new
  independent confirmation.

### Design (one job, no training)
- Executors: grpo_s17 (1b), distill_correct_s17 and distill_fixed_s17 (Amendment 5).
- States, from cf_l0_confirm:
  - all 47 answer-labelled decisive states;
  - 150 of the 371 search-labelled decisive states and 150 of the 582 near-tie states. These are drawn now,
    without replacement and sorted by qid, with numpy default_rng(6006), before any measurement.
- Per executor and state: 6 type-forced repetitions per type (answer, search), with the step-1a protocol. The
  executor writes the content of the forced action and continues the episode itself, at temperature 1.
  - Measurement seed 700000, the same for all executors.
  - V_e(t, s) = mean F1 over repetitions where the type was really taken; EM is also reported.
- Routers: p_r(s) = the no-guidance answer share at the decision token, p_answer / (p_answer + p_search) after
  the L0 prompt + "<". These are the existing probability files of Amendment 5 / 4c, not re-measured.
- Value of router r under executor e: R(e, r) = mean over states of p_r(s) V_e(answer, s) + (1 - p_r(s)) V_e(search, s).
  - Population: the 1,000 held-out states, with stratum weights 47 / 371 / 582. Each stratum's mean is taken
    over its measured states.
  - Uncertainty: paired, stratified bootstrap over states (resampled within strata), B = 10,000.
  - States with a non-finite V for any executor are dropped for all executors.

### Frozen reading
Two primary quantities, both distill_correct (dc) vs distill_fixed (df), on the weighted population, F1:

1. Routing value with the common grpo executor: ROUTE = R(grpo, dc) - R(grpo, df).
   - positive: 95% CI lower bound > 0;
   - not positive: point estimate <= 0;
   - otherwise unclear.
2. Execution under a common router: EXEC = R(dc, dc) - R(df, dc), i.e. the dc executor vs the df executor,
   both routed by dc.
   - damaged: 95% CI upper bound < 0;
   - not damaged: point estimate >= 0;
   - otherwise unclear.

| ROUTE | EXEC | Reading |
|---|---|---|
| positive | damaged | Decision training probably damaged content generation. The next fix lowers the distillation strength or adds a capability-retention constraint. |
| not positive | any | State selection is not accurate enough; lowering beta alone may not fix it. EXEC is reported separately. |
| other combinations | | Reported as they are, with no fix implied. |

Reported, not gated:
- R for every executor x router, including routers grpo, label (the A-half label, search on near-ties),
  always-search, always-answer, and greedy versions (answer iff p > 0.5), per stratum and weighted;
- the self total R(dc, dc) - R(df, df) and its split into routing and execution terms;
- executor differences per type and stratum (dc - df, dc - grpo, df - grpo);
- the self-consistency check: R(e, e) per stratum vs the observed held-out F1 of the Amendment 5 evaluations;
- EM versions;
- the adapter paths, ids and sha256.

Not a seed-robustness result (one seed per Actor). No training, no writer, no new beta.
- Code: `chv/cf_6_analysis.py`, `chv/scripts/cf_6.py`, `chv/ice/cf_6.sbatch`.

## Amendment 7 (2026-10-24, after Amendment 6; fixed before its run): router with a frozen executor

### Why
- Amendment 6 showed both problems: selection (common grpo executor: dc routing -0.013 F1 vs df) and execution
  damage (dc routing fixed: dc executor -0.040 vs df). Fixing only one leaves no net gain.
- The joint distillation configuration is stopped; writer work stays deferred. No more beta sweeps.
- This step is the direct-supervision baseline that CHV needs. It is not a contribution of the CHV writer.
- The "execution damage about 3x the routing loss" description holds for one seed and this decomposition only.

### Design
- Executor: grpo_s17 (1b), frozen. It writes the content and continues every episode. The router has its own
  parameters and cannot update the executor.
- Router: a linear head on frozen executor features. The features are the hidden state of pi_0 + grpo_s17 LoRA
  at the decision position (L0 prompt + "<"), from layer 14, 21 or 28 (standardised). The router decides
  answer vs search at L0; the executor then takes the forced type.
- New pools: carved from the train pool of `splits_cf_1b.json`, Group-1-drawn questions excluded, each removed
  from train (`splits_cf_7.json`). No trained Actor has seen them. (grpo_s17 was trained on cf_1b_train, so D
  measured there could be biased by training on those questions.)
  - cf_route_train: 1000 NQ + 1000 HotpotQA, seed 2030;
  - cf_route_calib: 500 + 500, seed 2031;
  - cf_route_confirm: 1000 + 1000, seed 2032.
- Values: at the L0 state of every question, D(h) = V(answer) - V(search). Each V is the mean F1 of 6
  type-forced repetitions by the frozen executor, at temperature 1, with the step-1a protocol. Measurement seeds
  are 710000 / 720000 / 730000. pi_0 labels are not used as the target.
- Loss: weighted logistic, label 1[D > 0], weight |D|. A wrong choice costs in proportion to |D|. Every
  training state is used, near-ties included (their weight is small because |D| is small).
- Selection:
  - (layer, L2 lambda in {1e-4, ..., 1}): 5-fold CV on cf_route_train, held-out weighted log-loss;
  - threshold tau (0.05 ... 0.95): maximises the calibration gain, with ties going to the larger tau;
  - if no tau has calibration gain > 0, the router is always-search.
- The router file and its sha256 are written before the confirmation values are read. The confirmation pool
  is analysed once.

### Frozen rule
- Primary: on cf_route_confirm (2,000 new questions), the gain over always-search
  G = mean of 1[route = answer] x D(h), in F1, with a 95% bootstrap CI over questions (B = 10,000).
  - CI lower bound > 0: a positive-gain choice was learned with the frozen executor. This gives a clean platform
    to test whether writer-generated skills add value.
  - Otherwise: no net gain was shown, and the L0 search/answer branch ends (no more joint distillation or beta
    sweeps). The wording distinguishes point > 0 from point <= 0.
- Reported, not gated:
  - EM version;
  - answer share and mean turns (router vs always-search);
  - by source;
  - tau = 0.5;
  - always-answer;
  - a split-half outcome-label reference (route by the first 3 repetitions, score on the last 3) next to the
    router scored on the same half;
  - CV table;
  - calibration gain (in-sample for tau);
  - the dev check on the Amendment 6 held-out sample (opened data; stratified weights 47 / 371 / 582; label
    router reference);
  - executor adapter, ids, sha256; type_ok counts.
- One executor seed. The CIs are over questions only.
- Code: `chv/cf_7_route.py`, `chv/scripts/cf_7.py`, `chv/ice/cf_7.sbatch`.

## Closure of the L0 search/answer branch (2026-10-24, user decision after Amendment 7)

The L0 search/answer branch is formally closed. There will be no further router models, no beta sweeps and no
writer trials on this branch. The Amendment 7 stopping rule made the decision.

Precise meaning of the Amendment 7 result: with this frozen executor (grpo_s17), these features (layers 14 / 21
/ 28 at the decision position), a linear head, the weighted logistic loss and this data budget, no deployable
positive-gain selection rule was found.
- The outcome-label reference still gains about +0.020 F1 on new questions, so there is selection room at the
  level of outcomes.
- The CV log-loss improved over a constant predictor (0.267 vs 0.310). This did not turn into a positive-gain
  action choice.
- The frozen router is the same policy as always-search. So the gain is exactly zero, and [0, 0] reflects that
  identity. It does not mean that every other selection method is equivalent to the baseline.
- lambda was chosen at the edge of the grid. This is a limitation, but it does not overturn the frozen stopping
  decision.

Evidence for the CHV project as it stands:

| Link | Current evidence |
|---|---|
| Can correct training-time guidance improve pi_0's execution? | Yes, on the specified L0 states (1a-L0) |
| Can guidance be trained into the Actor? | Distribution distillation gave partial behaviour transfer, on one seed (A5) |
| Does the behaviour transfer improve task return? | Not in the current version; execution damage and selection spill-over appeared (A5, A6) |
| Can direct counterfactual supervision learn a gainful router? | Not with the current linear scheme (A7) |
| Is a new same-state counterfactual writer effective? | Not yet tested |

The scope returns to the writer. The next step is to redesign the CHV writer experiment. No new GPU job is
submitted until that design is fixed.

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
