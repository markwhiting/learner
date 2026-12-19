# 0036 — The user confirms two calls of 0034 and 0035, and puts the predictor first

- **Date:** 2026-12-20
- **Status:** accepted
- **Decided by:** user (2026-12-20, answering two questions in a question block). The wording of each question is the agent's and is quoted so that what was confirmed is on record.
- **Resolves:** the confirmation of 0034 call 1 and 0035 call 3; the question 0035 left for the user (what to work on next)

## Context

The order of work set in 0033 was complete (Plans 06b1 and 06b2). 0034 and 0035 were agent proposals. The agent summarised the state and asked.

## Decision

**User's, by choosing an option for each question:**

1. **The predictor comes first.** Asked: "The three steps you confirmed are done: the predictor still does not learn what a click does well enough to land a fix, the policy rarely learns to move onto things, and every interest signal ends behind a learner with no reward. What should I work on next?" Answer: "Fix the predictor first", described as "Work on why about 1 long life in 12 predicts its own world well but fresh worlds badly, and why the wide view never beats 'nothing changes'. Until clicking more makes prediction better, no interest signal can win on this test." Offered and not chosen: fixing what the policy can see; rethinking the test; pausing the research line.
2. **Both calls confirmed.** Asked: "First: do NOT add the new local output head to the learner (it improves clicks from about 0.80 to 0.55 of 'nothing changes', but only in lives four times the usual length with a scripted explorer). Second: any future trial of a drive or reward runs for 100,000 steps or more, because at 25,000 steps even a directly paid reward leaves no trace on behaviour. Confirm both?" Answer: "Confirm both".

**What follows directly:**
- What the user confirmed is those two calls as summarised. The other calls and details of 0034 and 0035 remain the agent's wording.
- The next plan takes up the carry-over failure of long lives and the wide view (Q35).

## Alternatives considered

Listed under 1 above.

## Consequences

- 0034 and 0035 are marked accepted with a pointer here.
