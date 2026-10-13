# Preregistration amendments (Stage 1)

## Amendment 1 — 2026-10-12: sibling return = token F1 instead of exact match

**Change.** Sibling returns G used for (a) the CHV writer reward and (b) hindsight alignment (HA) are the
mean token F1 of the continuations' final answers against the gold answers, instead of mean exact match.
F1 uses the same answer normalization as SEED's / Search-R1's EM, and the max over gold answers.
Everything else is unchanged: K, R = 16, banks, splits, seeds, scorer, writers, the 0.08 threshold, the
equivalence margin and the decision rule. The likelihood-gain baseline keeps SEED's own EM-based
success gate, since that is SEED's reward definition.

**Why.** The R pilot met no preregistered reliability criterion under EM (split-half agreement 0.75 / 0.80 /
0.77 and coverage 0.28 / 0.38 / 0.42 for R = 4 / 8 / 16; 34 of 64 states had all-tied returns), so R = 16 was
used and marked "reliability insufficient". On the dev bank (128 states, halves of 8 continuations):

| Return | States with unequal returns | Split-half agreement | Coverage |
| --- | --- | --- | --- |
| EM (preregistered) | 45.3% | 0.823 | 0.391 |
| F1 (amended) | 69.5% | 0.796 | 0.641 |

F1 raises the number of usable states by about half and meets the coverage criterion. Agreement is just
below 0.8 at halves of 8; the HA labels use all 16 continuations.

**When.** Before any writer was trained and before any HA (or any writer output) on the audit bank was
computed. The audit bank was built with EM and F1 both recoverable (continuation answers are stored).

**Disclosure.** While summarizing the banks, the number of audit states with unequal EM returns (129 of 300)
was printed. No writer, skill or HA quantity on the audit bank was computed or seen. The decision above used
dev-bank numbers only.

**Consequence for the decision rule.** "Practical equivalence" still requires audit split-half reliability
≥ 0.8 and coverage ≥ 0.5, now computed with F1 returns.
