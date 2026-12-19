# Plan 06b2 — The policy's habit, and the signals again

## In plain terms

The second and third steps the user confirmed (0032, 0033): can the policy learn "move onto it, then press", and do the interest signals fare better once that is known?

- **The policy learns from reward only in lives about four times the usual length,** and then rarely: it learns to press at the right moment, seldom to get there.
- **Clicking more does not improve prediction on fresh worlds.**
- **The interest signals, re-run at that length, all end behind no reward.**

Nothing is landed. The order of work confirmed in 0033 is finished; what comes next is a question for the user (0035, proposed).

**Spec and decisions:** 0029 (user), 0030–0033 (accepted), 0034 (proposed). 0035 (agent's calls, proposed) records the calls made here. The diagnostic rewards are privileged and never a design (invariant 2).

## Tasks

- [x] **1. The habit taken apart at 25,000 steps.** No reward shapes behaviour, not even one paid every step for ending on a thing (note §1).
- [x] **2. The same at 100,000 steps.** 3 of 24 paid lives reach the scripted explorer's rate at some point; one holds it (note §2, §3).
- [x] **3. Horizon and forced noise.** No effect (note §3).
- [x] **4. The interest signals at 100,000 steps.** All behind no reward on every part (note §4).
- [ ] **5. Multi-step credit (v2 spec §4).** Not built: one-step credit was not the first obstacle (note §1).

## Result

`docs/research/2026-12-19-can-the-policy-learn-a-habit.md`. Experiment code: branch `diag/06b2-experiments` (not for landing).
