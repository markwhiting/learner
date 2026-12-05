# 0033 — The user confirms 0030, 0031 and 0032; the fresh-world score is reported two ways

- **Date:** 2026-12-05
- **Status:** accepted
- **Decided by:** user (2026-12-05, answering four questions in a question block). The wording of each question is the agent's and is quoted below so that what was confirmed is on record.
- **Resolves:** the confirmation of 0030, 0031 and 0032; the question 0032 left for the user (how eventful transitions count in the first metric)

## Context

0030, 0031 and 0032 were agent proposals. The agent had asked for their confirmation by number only, and the user said so: "I have no idea what those decisions are." The agent then summarised each in plain words and asked.

## Decision

**User's, by choosing an option for each question:**

1. **0030 confirmed.** Asked: "the test: score every learner on a fixed set of 5,120 screen transitions in worlds it never lived in (a quarter from random actions, three quarters from a script that clicks on things), as its prediction error divided by the error of assuming nothing changes. Confirm?" Answer: "Confirm".
2. **0031 confirmed.** Asked: "two optional predictor fixes, off by default: (a) when the cursor moves, the close-up fills the newly visible strip from the wide view instead of black (score 0.64–0.82 improved to 0.37–0.39); (b) a gain that reaches the same score in a tenth of the life. Confirm they stay in the code as options the search can switch on?" Answer: "Confirm".
3. **0032 confirmed, and the next work started.** Asked: "after no interest signal beat acting at random: land none of them, judge future signals on eventful moments (clicks that respond, reveals, room switches) rather than only the overall score, and work next on (1) the predictor learning what a click does, then (2) the policy learning 'move onto it, then press', before trying interest signals again. Confirm, and should I start that work?" Answer: "Confirm and start".
4. **The metric: report both.** Asked: "The test counts each transition by how many pixels change, so cursor moves and scrolling dominate and a click that makes something respond is only about 5% of the score. Should the main score give eventful moments more weight?" Answer: "Report both", described as "Keep the overall score as it is and always show the eventful-moments score beside it. No change to what you accepted."

**What follows directly:**
- The fresh-world test v1 is unchanged. Every result quotes the overall score and the score on eventful transitions together.
- What the user confirmed is each decision as summarised above. Details in 0030 to 0032 beyond those summaries remain the agent's wording.

## Alternatives considered

- **Weighting events more in the main score** (offered, not chosen): a new version of the test, with earlier numbers no longer comparable.
- **Keeping only the overall score** (offered, not chosen).

## Consequences

- The next plan (what a click does, then credit over more than one step) starts, under 0032's order of work.
- Later confirmations are asked with the content restated in plain words, not by number.
