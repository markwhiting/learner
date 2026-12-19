# 0034 — Plan 06b1 calls: the local output head is not landed; the policy's two-step habit is next

- **Date:** 2026-12-19
- **Status:** accepted in part (2026-12-20, user: call 1, as summarised in 0036); the other calls remain the agent's
- **Decided by:** agent proposal, under the user's standing instruction to keep moving and label design calls. The order of work it follows is the user's (0032 as confirmed in 0033).
- **Resolves:** the choices of `docs/plans/2026-12-19-06b1-what-a-click-does.md`; part of Q35

## Context

The user confirmed working first on the predictor learning what a click does, then on the policy learning "move onto it, then press", then on interest signals again (0033). Plan 06b1 measured the first (`docs/research/2026-12-19-what-a-click-does.md`).

## Decision

**Agent's calls:**

1. **The local output head is not landed, with or without the colour under the cursor.** In lives that behave it brings clicks that respond from about 0.80 to about 0.55 of "nothing changes" after 87,500 scripted steps, and the probe part from 0.32–0.37 to 0.29–0.35. Three of twenty such lives predict fresh worlds badly (none of four with the landed predictor), and the cause was not found. A mechanism with an unexplained failure of that size is not offered to the search (0018), even switched off by default.
2. **The predictor step is closed as "form found, not yet usable".** What a click does is learnable by a local head given the colour under the cursor; the remaining obstacles are the shared state the head reads through and a wide-view head that does not generalise. Both belong to Q35 and Q36, not to more tuning of this head.
3. **Work moves to the policy's two-step habit** (the second step of 0032), using a privileged reward as a diagnostic only.
4. **"Carries over badly" is counted, not averaged away.** A life whose probe part is above 0.5 is reported as a failure and left out of ranges, with the count shown beside them.

**Correction before confirmation (2026-12-19):** call 1 gave the failures as a reason. Later long lives show the landed predictor fails at a rate these counts cannot tell from the local head's (3 of 36 against 3 of 20; see the note's correction). Call 1 stands on the other grounds: the gain is modest, comes only in lives four times the usual length, and needs an explorer that already clicks. The carry-over failure is a property of long lives in general and is recorded under Q35.

## Alternatives considered

- **Land the head as an optional gene, off at the centre.** Bit-identical when off, so harmless to current lives; rejected because the search would be handed a setting that fails one life in seven for a reason nobody can state.
- **Keep hunting the failure before moving on.** It may be the wide-view head's fault and so worth a plan of its own; it does not block the policy question.

## Consequences

- Experiment code stays on branch `diag/06b1-experiments`.
- Q35 gains the anatomy of a click, the offline ceiling and the failure mode.
