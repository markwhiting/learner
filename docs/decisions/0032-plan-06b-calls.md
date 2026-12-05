# 0032 — Plan 06b calls: no interest signal is landed; the predictor and the policy's credit come first

- **Date:** 2026-12-05
- **Status:** accepted (2026-12-05, user; see 0033)
- **Decided by:** agent proposal. The user confirmed it on 2026-12-05 from a plain-words summary in a question block (the summary and the answers are quoted in 0033). The details below were written by an agent and were confirmed as summarised, not line by line. The instruction to start the interest-signal work is the user's (2026-12-05: "go ahead." to the agent's recommendation to start Plan 06b with Q36 in scope).
- **Resolves:** the choices of `docs/plans/2026-12-05-06b-interest-signals.md`; parts of Q31, Q35 and Q36

## Context

0029 (user) keeps the drive intrinsic, as interest without ground truth, and makes prediction on fresh worlds the first competence. Its bar for an interest signal is an agent's call: the signal's learner predicts fresh worlds better than a random-policy learner at equal compute, above all on transitions random play rarely reaches. 0031 (proposed) set the reference: a random explorer with the close-up's surround, 0.67–0.69 on the random part and 0.37–0.39 on the probe part.

Plan 06b measured two interest signals against that, and first measured how much any behaviour could gain (`docs/research/2026-12-05-interest-signals-and-what-limits-them.md`).

## Decision

**Agent's calls (not yet confirmed):**

- **No interest signal is landed and none is proposed as a gene.** "More surprising than I expected" was worse than the random explorer in four lives of four; "not seen lately" and the two together were level with it or slightly behind. 0029's first candidate has now failed its bar twice, with the old predictor and the better one.
- **Nothing else from this plan is landed.** A loss that makes the state say what it sees, and a local output head for the close-up, were built as experiments and measured. Neither earned a place: the first improves readouts and not prediction, the second gains 0.01–0.02 at equal compute and only with eventful data. The code is on branch `diag/06b-experiments`.
- **The bar of 0029 is kept, and read on the eventful transitions.** Its wording already says "above all on transitions random play rarely reaches". On the overall score a privileged scripted explorer gains 0.02–0.04 on the probe part and loses on the random part, so the overall score cannot separate a good signal from a harmless one. A signal is judged by the fresh-world score on clicks that respond, reveals, navigations, widget changes and room switches, at equal compute, provided the overall score is no worse than the random explorer's.
- **Every comparison of interest signals carries the ceiling arm:** the scripted explorer with the same predictor. If the ceiling does not beat random on what the signal is judged by, the comparison is not run.
- **Order of work (proposal for the next plan):**
  1. The predictor learns what an action does in place (a click recolouring a shape), with eventful data supplied by the scripted explorer as a diagnostic. The local head is the starting point.
  2. The policy learns a two-step habit ("move onto it, then press") from a direct, privileged reward, as a diagnostic of its credit rule. Multi-step credit (v2 spec §4) is the candidate.
  3. Only then interest signals again, on the reading of the bar above.
- **Privileged explorers and rewards stay diagnostics.** They bound what behaviour and the policy can do. None is an input, a reward or a curriculum for a learner that counts (invariant 2, 0029).

**For the user (not decided here):** the fresh-world test weights each transition by its pixel error, so rare events count for little in the overall score (clicks that respond are 5% of the close-up's error). Whether the first metric of 0029 should weight eventful transitions more is a change to the evaluator (0020's rule) and to what the user accepted. The reading above avoids changing the metric: it reports the eventful group beside the overall score.

## Evidence

Offline, four seeds, 25,000 steps, CPU widths (the note):

- **Ceiling on behaviour:** scripted explorer 82–95 things responding per 1,000 steps against 5–10; probe part 0.35–0.38 against 0.37–0.39; random part 0.71–0.74 against 0.67–0.69.
- **Signals:** expected surprise 0.74–0.93 and 0.45–0.67; novelty 0.68–0.75 and 0.39–0.45; both 0.68–0.73 and 0.38–0.42. None makes more things respond than random play.
- **State loss:** cursor position reads out in four lives of four (R² 0.93–0.98), room accuracy 0.55–0.69 from 0.54–0.56; prediction unchanged; 10% more compute.
- **Local head:** clicks that respond 0.56–0.73 against 0.64–0.86 under the scripted explorer; level or worse under random.
- **Direct reward:** two lives of four learn to sit on the taskbar and switch rooms; none learns to click things.

## Alternatives considered

- **Tuning the signals** (weights, memory size, the summary novelty compares). With the ceiling at 0.02–0.04, no setting could have shown a gain the seeds would not hide.
- **Landing novelty as a gene with its centre at off,** since it does no harm. 0018 lets the search find what helps; a gene that cannot help on the search's metric costs the search lives for nothing. Kept on the branch.
- **Landing the state loss** because it answers part of Q36. It costs 10% of every step and nothing measured uses what it provides. It becomes worth landing if it makes the wide-view shift of 0031 fire in the right room; that is untested.
- **Changing the metric to weight events,** by the agent. That redefines what the user accepted and is the user's to decide.
- **Controllability as the next signal** (v2 spec §4). It pays when the predictor predicts an action's effect better than no action's, and the predictor does not yet predict a click's effect at all.

## Consequences

- Nothing is live and nothing in `packages/` changes on `main`.
- Plan 06b closes without an interest signal. Q31 stays open, with a sharper bar and two preconditions.
- The next plan is predictor and policy work under diagnostics, not a drive. A learner with no working drive remains the state of the project, and the random explorer remains the reference.
- 0030 and 0031 are still proposed, and this decision builds on both.
