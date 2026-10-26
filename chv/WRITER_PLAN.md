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
- The replay showed that the executor can take up a query written in the guidance: 73% of its search executions
  use the target query. This does not show a net uplift from the guidance:
  - natural siblings match about 51% of their searches, but the two sets of search executions have different
    compositions;
  - over all executions the match is 43.5% under D-text against 47.5% for natural siblings.
- On best-search states, choosing the query content among the existing candidates has value supported by
  independent continuations: within-type selection +0.059 [+0.047, +0.072], selected on A and scored on B.
- X1 tests directly whether training can improve this. There is no evidence yet that it will succeed.
- No further significance tests of hand-written templates.

Scope:
- training and development data only;
- v2_confirm stays sealed;
- the A table remains privileged feedback, so no deployable gain is claimed.

## X1: exploratory writer trial (frozen 2026-10-25, before implementation; single seed, development only)
Code: `chv/x1.py`, `chv/scripts/x1.py`, `chv/ice/x1.sbatch`. One submission is authorised. Confirmation on
v2_confirm is outside this authorisation.

### Models: writer and executor are separate adapters
- **Executor:** always the W0 executor, frozen.
  - Adapter: Group-1 grpo s17 update 100 (`runs/stage2_grpo_s17/final/actor`, sha256 6dbe154bac76f136...).
  - It is loaded only into vLLM, with a fixed LoRA id, and never into a trainable model.
  - Its sha256 is checked before and after every phase.
- **Writer:** a separate LoRA (r 16, alpha 32, all-linear) on the base pi_0 (`$PI0`).
  - S0 = this adapter initialised fresh (B = 0, i.e. pi_0) and trained by SFT.
  - Both CHV and SFT-continue start from a copy of S0. The KL reference of CHV is the frozen S0 adapter on its
    own frozen copy of pi_0.
  - The sha256 of every writer adapter is recorded.

### Data
- **Training:** the first 500 questions of each data source of v2_writer_train in pool order (1,000 questions).
  - L1 states use the W0 procedure (up to 4 natural rollouts; seed 830000). Unavailable questions are recorded,
    not replaced.
  - A table: K = 8 natural siblings, A half R = 8 continuations each (seed 840000); no B half.
- **Development:** the 1,000 W0 states (v2_reserve; already opened), with their W0 A tables (A half only).
  - The existing W0 executions under none and D-text are reused.
  - D-act stays a privileged reference.

### Masked A table (writer input, also for the 8B annotator)
- All answer siblings are merged into one row "answer now", with the total count and the count-weighted mean
  F1 (the mean over all their A continuations). The answer text is never shown.
- Search siblings are aggregated by deduplicated query (case and whitespace normalised; shown in its first raw
  form), with count and count-weighted mean F1.
- A query that contains a gold alias or a continuation answer not visible in the current state is not shown.
  Such queries are merged into one row "search (query hidden)".
- Invalid siblings are left out; their count is recorded.
- Rows are sorted by mean F1 (descending), ties by count.
- The writer input also contains the question and the current L1 state (the first search and its retrieved
  documents, as the executor sees them).
- The writer outputs JSON `{"advice": "..."}`; the advice has at most 64 tokens (pi_0 tokenizer).

### Leak filter and fallback
- The filter covers gold aliases, sibling answers and all continuation answers.
- A string counts as a leak only if it appears in the advice and is NOT visible in the current state. Answer
  strings or entities already visible in the retrieved documents are not leaks.
- **Training:** an advice that fails parsing, exceeds 64 tokens or leaks gets reward 0 (the minimum F1) and is
  not executed.
- **Evaluation:** such an advice is replaced by no guidance. Every state stays in the primary metric, and the
  fallback share is reported. This is a privileged pipeline.

### S0 (common SFT start)
- **Targets:** the local Qwen3-8B (vLLM, temperature 0, thinking off) reads the same writer input on each
  training state and writes an advice.
  - Targets that fail parsing, exceed 64 tokens or leak are dropped and counted.
- **SFT:** loss = token NLL of the target JSON plus the end-of-turn token. 2 epochs, 32 states per update (micro
  batch 4), AdamW lr 1e-4, grad clip 1.0, seed 17 (one permutation per epoch).

### CHV (from S0)
- **Schedule:** 40 updates, 32 states each.
  - The training states follow a fixed state schedule (concatenated seed-17 permutations), shared with
    SFT-continue.
  - M = 4 advices per state (temperature 1, at most 96 new tokens), so CHV has 40 x 32 x 4 x 4 = 20,480
    executions for its rewards.
- **Paired executor seeds:** each of the E = 4 executions of an advice uses a per-request seed fixed by
  (update, state slot, execution).
  - All 4 advices of one state share the same 4 seeds, for the first action and for every continuation step.
  - These seeds are disjoint from the A-table seeds and the development seeds.
- **Duplicate advices:** identical advice texts within a group are executed once and their results reused.
- **Execution:** the advice is SEED's teacher prompt for the next action only (as in W0). The episode then
  continues without guidance, up to 4 turns, temperature 1, retriever E5 top-3.
- **Reward:** mean F1 of the 4 executions.
  - Advantage = (r - mean) / (std + 1e-6) within the 4 advices of one state.
  - A common no-guidance baseline would cancel in this centring, so none is generated.
- **Loss:** one on-policy GRPO step per update (ratio 1), plus k3 KL to S0 with coefficient 0.01. AdamW lr 2e-5,
  grad clip 1.0, micro batch 4.
- **Logged per update:**
  - every execution return;
  - group reward variance;
  - zero-advantage group share;
  - duplicate, leak and parse counts;
  - wall time.

### SFT-continue (from S0)
- 40 updates over the same state schedule (32 states per update).
- The loss uses the 8B targets of those states; states without a kept target add nothing and are counted.
- Same SFT optimiser settings as S0 (lr 1e-4).
- This matches update and state counts. It is NOT a compute match.

### Development evaluation
- Arms: S0, CHV update 40 and SFT-continue update 40 (final checkpoints only; no checkpoint selection).
- Each writer writes one greedy advice per W0 state; leaks or parse failures fall back to no guidance.
- **Executions:** they reuse the W0 per-request seed list.
  - The job list is identical to W0 (1,000 states x 8, same order).
  - The first action uses request seed 810000 x 1,000,003 + job index.
  - Continuations follow W0's scheme (step seed 810002 + step, then the index within the active batch), as in
    W0's own conditions.
  - The executed responses, actions and queries are saved.
- **Primary analysis:** F1 over all 1,000 states, bootstrap over questions (B = 10,000); EM secondary.
  - Comparisons: CHV - none, CHV - SFT-continue, CHV - S0, CHV - D-text, SFT-continue - none, S0 - none, D-act -
    CHV.
  - Best-type subsets are diagnostics only.
- **Diagnostics:**
  - search share;
  - target-query match (best A query of W0) over all and over search executions;
  - share of executed queries that equal any A-table query;
  - fallback share;
  - advice length.
- **Cost:** wall time and GPU-h per phase, attributed to shared, S0, CHV, SFT-continue and evaluation.

### Rule for the next step (fixed in advance; not confirmatory)
- If the 95% CI lower bounds of both CHV - none and CHV - SFT-continue are > 0 on development, a frozen
  confirmation design (3 seeds, v2_confirm) is drafted for user approval.
- Otherwise X1 stops at its budget and is reported.
- Development intervals inform only this decision. They are not confirmatory evidence, and the run is a single
  writer seed.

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
