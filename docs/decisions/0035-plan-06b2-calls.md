# 0035 — Plan 06b2 calls: no signal is landed at the longer length either; what limits them is the predictor and the state

- **Date:** 2026-12-19
- **Status:** accepted in part (2026-12-20, user: call 3, as summarised in 0036); the other calls remain the agent's
- **Decided by:** agent proposal, under the user's standing instruction to keep moving and label design calls. The order of work it completes is the user's (0033).
- **Resolves:** the choices of `docs/plans/2026-12-19-06b2-the-policys-habit.md`; parts of Q31 and Q36

## Context

0033 set the order: the predictor learning what a click does (Plan 06b1, 0034), the policy learning "move onto it, then press", then the interest signals again. Plan 06b2 did the last two (`docs/research/2026-12-19-can-the-policy-learn-a-habit.md`).

## Decision

**Agent's calls:**

1. **No interest signal is landed.** At 100,000 steps expected surprise, novelty, both, and the built-in curiosity all end behind a learner with no reward, overall and on eventful transitions.
2. **Multi-step credit is not built now.** A reward paid every step for ending on a thing, which needs no credit across steps, is not learned in 25,000 steps and not held in 100,000. The first obstacle is elsewhere.
3. **Trials of anything that acts through the policy run at 100,000 steps or more.** At 25,000 a directly paid reward leaves no trace on behaviour, so a shorter trial cannot tell a good drive from a bad one. Plan 06b's signal results are kept, with that caveat.
4. **The reference for long lives is the no-reward learner at the same length:** 0.63–0.66 on the random part, 0.35–0.36 on the probe part, 0.92–0.93 on eventful transitions at 100,000 steps (three lives of four; the fourth carried over badly).
5. **The next work is not chosen here.** The order the user confirmed is complete, and the candidates differ in kind. They are put to the user as a question.

## Alternatives considered

- **Build multi-step credit anyway** (the plan's original second step): cheap to try, but the measurements say it is not what is missing.
- **Tune the signals further:** the scripted explorer and the paid policy both show that better behaviour would not raise the score.

## Consequences

- Q31 stays open with a sharper statement: no drive can clear 0029's bar until clicking more makes prediction better, which it does not with the present predictor.
- Experiment code stays on branch `diag/06b2-experiments`.
