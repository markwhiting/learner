# Plan 06b — Interest signals

## In plain terms

The user's ruling (0029) is that the learner is driven by interest: "that was a surprising experience, lets try it more", with no judged outcome. Plans 06a and 06a1 built the test (prediction on fresh worlds) and a predictor good enough to make the question fair. This plan asked which interest signal makes a learner predict fresh worlds better than one that acts at random.

The answer so far is none, and the plan found why before finding which:

- **Behaviour hardly moves the score.** An explorer scripted to click on things makes ten times as many things respond, and its learner scores about the same.
- **The predictor does not learn what a click does,** so more clicks buy little.
- **The policy cannot learn "move onto it, then press"** even when paid directly for it.

Nothing is landed. The code is on a branch, the measurements are in the note, and the next plan works on the two limits.

**Goal:** an interest signal that clears 0029's bar, entered as a gene whose centre is off (0018, 0021); or, failing that, a measured account of what stands in the way. The second is what this plan delivers.

**Spec and decisions:** 0029 (user) sets the direction and, as an agent's call, the bar. 0030 and 0031 (proposed) give the test and the reference. 0032 (agent's calls, proposed) records the calls made here. Everything is a research agent's design change (AGENTS.md invariant 5). The scripted explorer and the direct reward use privileged state and are diagnostics only (invariant 2).

## Tasks

- [x] **1. The ceiling on behaviour.** The fresh-world test's prober drives a life for 25%, 50% or 100% of 40-step blocks (`--teacher`). Ten times the events; probe part 0.35–0.38 against 0.37–0.39; random part worse (note §1).
- [x] **2. Is it the state (Q36)?** A loss that makes the state decode what it sees. The cursor reads out in every life and the room a little better; prediction and policy unchanged; 10% more compute (note §2).
- [x] **3. What the policy can learn when paid directly.** A privileged reward for any event: two lives of four learn to sit on the taskbar, none learns to click things (note §3).
- [x] **4. Is it the output head (Q35, in-place change)?** A local convolutional head for the close-up: clicks that respond 0.56–0.73 against 0.64–0.86 with eventful data; level or worse with random data (note §4).
- [x] **5. The signals as drives.** Expected surprise, "not seen lately", both, and both with half the actions uniform. None beats random; expected surprise is worse in four lives of four (note §5).
- [x] **6. Write up.** `docs/research/2026-12-05-interest-signals-and-what-limits-them.md`, decision 0032 (proposed), Q31, Q35, Q36.
- [ ] **7. Land a signal as an optional setting, bit-identical when off.** Not done: none earned it.

## Not in this plan

- **What a click does, learnable** (the predictor, in-place change) and **credit over more than one step** (the policy): the next plan, 0032's order of work.
- **The state loss with the wide-view shift of 0031:** whether a state that says more about the room lets the shift fire in the right one. Untested.
- **Whether the first metric should weight eventful transitions more:** the user's to decide (0032).
- **Lives outside the browser that count** (Plan 06c), **the new search evaluator, genome schema 2 and the calibration restart** (Plan 06d).
