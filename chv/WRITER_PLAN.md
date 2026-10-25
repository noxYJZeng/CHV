# CHV writer experiment (W0 frozen 2026-10-24, before its run, NOT passed; W1 / W2 not frozen; revision 2026-10-25)

Supersedes the old Step 2 / Step 3 sections of chv/CF_PLAN.md for the writer line. The L0 search/answer branch
is closed (CF_PLAN.md, "Closure").

## Hypothesis
At decision states with a retrieval observation, the outcomes of contrasting branches at the same state can
train a writer. The writer produces local skills that improve query rewriting, evidence checking or the next
operation. The gain holds in independent continuations by a frozen executor, and it exceeds an SFT writer with
the same information input.

This differs from the failed L1 "search or answer" guidance of step 1a, so the evidence is built again. Actor
distillation comes later and is not part of this plan.

## Positioning: the A table is privileged information
- In this design the writer reads the A table of the current question, also at confirmation. Its returns are
  F1 against the gold answer. That is information not available when actually answering, not just a few extra
  probes.
- This round tests one thing: given counterfactual outcomes, can a writer turn them into effective local
  training guidance?
- A W2 success must not be described as:
  - a deployable gain;
  - cross-question experience transfer;
  - an improvement of an Actor without guidance.
  Whether this privileged information becomes a deployment-time gain is tested only by later Actor training.
- The A table may give candidate actions and return statistics. It masks:
  - final answers;
  - gold answers;
  - answer information that appears only after the fork (continuation answers).
  Evidence already visible in the current retrieval observation may stay.

## Fixed choices (user decision 2026-10-24)

| Choice | Decision | Reason |
|---|---|---|
| Executor | Group-1 grpo s17, 100 updates (`runs/stage2_grpo_s17/final/actor` = `update_100`, sha256 6dbe154bac76f136...) | It already searches more than once naturally (2.87 turns), so local guidance on query rewriting or extra retrieval can be tested. Frozen with its hash, the retriever (E5, top-3, the existing index) and the continuation budget (max 4 turns, history 4, temperature 1) |
| SFT target | the local Qwen3-8B reads the same training state and A table and writes a local skill | Imitating the best-sibling template is too close to D-text and does not represent a normally trained writer |
| Primary layer | L1 only | It fixes the distribution of states with exactly one retrieval observation. L2+ is left out of this round, to avoid layer weighting and state-distribution differences |

SFT and CHV writers share the same SFT start. CHV then trains on executed gain; the SFT control continues with
SFT. Training budgets and stopping are fixed in advance, and the cost of each is reported. So the comparison
asks whether counterfactual training improves the writer.

## W0 (frozen): can the executor use guidance built directly from the same branch results?
No writer and no training. Code: `chv/w0.py`, `chv/scripts/w0.py`, `chv/ice/w0.sbatch`.

- **States:** every v2_reserve question (1,000; never opened before).
  - The L1 state is the state after the first retrieval of a natural executor rollout whose first action is a
    search, trying up to 4 rollouts (seed 790000).
  - Questions without an L1 state are recorded, not replaced.
  - The predefined state set = all available L1 states. Every comparison covers all of them; no post-hoc
    selection of states.
- **Branches:**
  - K = 8 natural siblings per state (seed 800000; no forcing: the executor searches and answers naturally,
    and the type mix is reported);
  - an A half (R = 8 continuations) and a disjoint B half (R = 8), with `chv/fork.py`;
  - return = F1 of the final answer; EM is secondary.
- **D-act** (reference for using the branch results directly): the valid sibling with the best A-half mean F1
  (ties -> the first), scored on its B continuations only. The successful A trajectory is never reused.
- **D-text:** a fixed template from that best A-half sibling.
  - best = search: `In trials from this state, searching for "<query>" led to better results than the
    alternatives.`
  - best = answer: `In trials from this state, answering now from the retrieved evidence led to better results
    than searching again.` (no answer is shown)
  - If the query contains a gold alias or a continuation answer that is not already in the visible state, or
    if no valid sibling exists, the generic text is used instead and counted.
- **Generic text (fixed):** `Before acting, check whether the retrieved documents directly support an answer; if
  a needed fact is missing, search for that specific fact.`
- **Shuffled D-text:** the D-text of another state of the same data source (a permutation plus a cyclic shift;
  seed 8008).
- **Execution:** 8 executions per state and condition (none, D-text, generic, shuffled).
  - The next action is sampled with the guidance inserted as SEED's teacher prompt, then the episode continues
    without guidance.
  - Seed 810000, the same for all conditions and disjoint from the A and B seeds.
- **Frozen rule** (F1 executed gain, all predefined L1 states, bootstrap over states, B = 10,000). W0 passes only
  if both hold:
  - D-text - none: 95% CI lower bound > 0;
  - D-text - generic: 95% CI lower bound > 0.
  - Diagnostics (not gated): correct - shuffled and the other comparisons (D-act - none, generic - none,
    shuffled - none, D-act - D-text), by best type and by source; EM; next-action type shares; sibling type mix;
    A/B split-half correlation; leak counts.
- **Reading:**
  - Pass: the executor can use concrete action guidance built from the branch results. D-text contains the best
    query, so this does not show that it can use abstract skills.
  - Fail: stop before writer training.

## Revision of the investment decision (user decision 2026-10-25)
W0 stays failed under its frozen rule. This revision is NOT an approval of the original W1. It replaces the rule
"the template must pass W0 before any writer training" with one small exploratory writer trial (X1 below).

Reasons:
- Requiring the hand-written template to pass first was too strong. The template is not an upper bound on a
  trained writer.
- The replay showed that the executor takes up a query written in the guidance: 73% of search executions use the
  target query, against about 51% for natural siblings.
- On best-search states, choosing the query content among the existing candidates has value supported by
  independent continuations: within-type selection +0.059 [+0.047, +0.072], selected on A and scored on B.
- Whether training can combine the two is worth testing directly. There is no evidence yet that it will succeed.
- No further significance tests of hand-written templates.

Scope:
- training and development data only;
- v2_confirm stays sealed;
- the A table remains privileged feedback, so no deployable gain is claimed.

## X1: exploratory writer trial (DRAFT, not frozen; no GPU until frozen)
- **Goal:** distil local retrieval advice that mainly improves the query content. The executor generates its
  action naturally from the advice (as in W0: the advice is SEED's teacher prompt for the next action only).
- **Arms:** all from one common SFT start S0.
  - CHV: S0 + GRPO on executed gain;
  - SFT-continue: S0 + more SFT at a matched budget;
  - references: S0, none and the existing D-text.
- **Reward and criterion:** F1 of independent executions by the frozen executor. Search share, target-query match
  and leak counts are mechanism diagnostics only.
- **Budget:** fixed and small, decided in advance, with the cost of each arm reported.
- Details: see the proposal in the chat of 2026-10-25; they are fixed here once decided.

## W1 (original; not started, superseded for now by X1)
- Writer = pi_0 + LoRA. Input: L1 state + masked A table. Output: a skill of at most 64 tokens.
- Leak filter: sibling answers, continuation answers and gold aliases.
- Arms:
  - initial writer;
  - SFT writer (8B targets);
  - CHV writer (from the same SFT start, GRPO on executed gain with continuations independent of its input).
- 3 writer seeds (17 / 29 / 43). Training states from v2_writer_train; development on the W0 states.
- Budgets, stopping and cost reporting are fixed before training.

## W2 (not frozen): confirmation once on v2_confirm (1,200 questions, never opened)
- Primary metric: F1 of independent continuations; EM secondary.
- Each of the 3 training seeds is reported separately. The question bootstrap does not cover the training-seed
  uncertainty.
- At least two separate judgments:
  1. CHV > SFT and CHV > no guidance: counterfactual training improved the writer and gives a real execution
     gain.
  2. Does the writer add value relative to D-text and D-act? If it is lower and has no cost advantage, this
     round has not shown that a writer is worth introducing.
