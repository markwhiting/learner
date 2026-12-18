# Plan 06b1 — What a click does

## In plain terms

Plan 06b found that the predictor does not learn what a click does, so richer behaviour buys little. The user confirmed working on that first (0032, 0033). This plan asked what a click does on screen, what form of output head can learn it, and whether that head earns a place in the learner.

- **A click mostly recolours the shape under the cursor.** A small local head that is told the colour under the cursor can learn that; the current fully connected head cannot do it cheaply.
- **In real lives the gain is modest and late,** and about one long life in seven with the local head predicts fresh worlds badly while predicting its own world well.
- **Nothing is landed.** The next step is the second one the user confirmed: the policy learning "move onto it, then press".

**Spec and decisions:** 0029 (user), 0030–0033 (accepted). 0034 (agent's calls, proposed) records the calls made here. Everything is a research agent's design change (invariant 5); the scripted explorer is privileged and a diagnostic only (invariant 2).

## Tasks

- [x] **1. What a click does.** 165 of 216 responding clicks invert the colour of the shape under the cursor; an exact rule leaves 0.16 of the error there (note §1).
- [x] **2. Which head can learn it, offline.** Fully connected 0.88; local with the colour under the cursor 0.43–0.58, 0.24 at exhaustion. Replay priority, batching and step size do not matter (note §2).
- [x] **3. The head in real lives.** Clicks that respond about 0.55 against 0.80 after 87,500 scripted steps; no reliable gain at 25,000 (note §3).
- [x] **4. Stability.** Three of twenty long lives carry over badly; three fixes do not change that; the cause is in the shared layers and is not found (note §4).
- [ ] **5. Land it as an optional setting.** Not done: see 0034.

## Result

`docs/research/2026-12-19-what-a-click-does.md`. Experiment code: branch `diag/06b1-experiments` (not for landing).
