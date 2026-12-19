# What a click does: a local output head learns more of it, and is not landed

**Date:** 2026-12-19 (measurements 2026-12-05 to 2026-12-19)
**Status:** offline measurements by a research agent (AGENTS.md invariant 5) for Plan 06b1 (`docs/plans/2026-12-19-06b1-what-a-click-does.md`). Nothing here is live and nothing is merged into the learner. Every mechanism is an agent's design change, not something a learner discovered. The scripted explorer reads the world's internals and is a diagnostic only (invariant 2).

All scores are prediction error on the fresh-world test v1 (decision 0030) as a share of "nothing changes" (copy-last); lower is better. Following decision 0033, the overall score is always shown with the score on eventful transitions. "Clicks that respond" is the close-up's score on transitions labelled `respond`.

## In plain words

1. **What a click does is simple, and the current output head cannot express it cheaply.** Most clicks that respond (165 of 216 in the test set) invert the colour of the shape under the cursor. A rule that knew this exactly would leave 0.16 of the error in that room. The current head is fully connected, so it must learn the rule separately for every position and colour; a small convolutional head that is told the colour under the cursor can learn it once.
2. **Fitted offline on one life's worth of scripted experience, the form of the head decides the result.** Fully connected: 0.88. Local: 0.48–0.65. Local with the colour under the cursor: 0.43–0.58, and 0.24 when trained to exhaustion (0.53 for the fully connected head). How replay is prioritised, batched or stepped made no difference beyond seed noise.
3. **In real lives the gain is smaller and comes late.** In scripted lives of 87,500 steps, clicks that respond end at 0.33–0.82 with the local head against 0.61–0.91 with the current one (medians about 0.55 and 0.80), and the probe part at 0.29–0.35 against 0.32–0.37. At the usual 25,000 steps there is no reliable gain.
4. **About one long life in seven with the local head carries over badly to fresh worlds.** Three of twenty; none of four with the current head. Three candidate fixes did not change this. It is not a numerical blow-up: the life's error on its own world stays normal and its weights stay small. It is not an artefact of the test starting each trajectory from an empty recurrent state.
5. **Nothing is landed.** The gain is modest, needs four times the usual life and an explorer that already clicks on things, and comes with a failure that is not understood.

## 1. The anatomy of a click

`tools/probe/06b1/respond-anatomy.ts` (branch `diag/06b1-experiments`) on the fresh-world set: 216 `respond` transitions, 165 in the crib, where a click inverts the shape's colour (with the hover lightening, the shown colour is new = 357 − old on a 0–255 scale). Applying the fovea shift exactly leaves 0.98 of the close-up's error on these transitions. "Recolour the same-coloured region under the cursor" leaves 0.16 in the crib and 0.24 overall (toys 0.68, hide-and-seek 0.74). Widget transitions: 0.49.

## 2. Fitting heads offline

The rig (`tools/probe/06b1/export-rig.ts`, `rig.py` to `rig6.py`; PyTorch, analysis only) trains an output head alone on the oracle-shifted close-up and the action, from 25,600 scripted transitions (1,247 `respond`), and scores it on the fresh set.

| Head | Clicks that respond |
|---|---|
| fully connected (the landed form) | 0.88 |
| local, 16 channels | 0.48–0.65 |
| local, 16 channels, colour under the cursor | 0.43–0.58 |
| the same, 40 passes at batch 32 | 0.24 (crib 0.17, against the oracle's 0.16) |
| fully connected, 256 wide, 40 passes | 0.53 |
| object-recolour head (soft same-colour mask × one colour change) | crib 0.36–0.48, no faster |

Replay by loss, batch size, learning rate, Adam's epsilon and plain SGD stayed within seed noise. Decaying the learning rate to a tenth gave 0.36–0.50; decay with four to eight times the replay, 0.30–0.35. Replay by loss helped widgets (0.60–0.72) and slightly hurt moves. With four lives' worth of data: fully connected 0.81, local 0.37–0.38, local with the colour 0.30–0.31.

## 3. Real lives

The local head of Plan 06b §4 with the colour under the cursor added as part of its first layer's bias (`X_LOCAL=16 X_LOCAL_CENTRE=1`). Fixed predictor settings as in Plan 06b (surround on, replay 250 per sleep from the last 2,000, no residual decay, no curiosity reward). Per-life figures are in `2026-12-19-what-a-click-does/runs.json`.

**25,000 steps, four seeds (round 1).**

| Arm | Probe part | Random part | Eventful | Clicks that respond |
|---|---|---|---|---|
| scripted explorer, local 16 + colour | 0.32–0.70 | 0.71–1.46 | 0.78–1.35 | 0.49–1.59 |
| random explorer, local 16 + colour | 0.36–0.41 | 0.66–0.70 | 0.89–0.92 | 0.83–0.92 |
| scripted, local 8 + colour | 0.34–0.35 | 0.72–0.75 | 0.85–0.91 | 0.63–0.89 |
| scripted in 25% of blocks, local 16 + colour | 0.35–0.59 | 0.66–0.97 | 0.88–0.94 | 0.75–0.88 |

The wide ranges in the first and last rows are one life each (seeds 2 and 4) that carried over badly.

**Long scripted lives (rounds 2 and 5), at 87,500 steps.** Round 5 was stopped at 87,500 of 100,000 steps when the session ended; round 2 ran to 100,000 and is quoted at 87,500 to match. Ranges leave out the lives counted in the second column.

| Arm | Lives that carry over badly | Probe part | Random part | Eventful | Clicks that respond |
|---|---|---|---|---|---|
| landed predictor (seeds 1–4) | 0 of 4 | 0.32–0.37 | 0.73–0.84 | 0.82–0.93 | 0.61–0.91 |
| local 16 + colour (seeds 1–8) | 1 of 8 (seed 2: probe 3.17) | 0.29–0.33 | 0.71–0.77 | 0.75–0.93 | 0.47–0.71 |
| the same, last layer at the output layers' rate and colour weights from zero (seeds 1–8) | 1 of 8 (seed 6: probe 0.74) | 0.29–0.35 | 0.72–1.04 | 0.73–0.89 | 0.33–0.82 |
| the same, and 0.1·z into the head (seeds 1–4) | 1 of 4 (seed 1: probe 1.38) | 0.29–0.34 | 0.73–0.79 | 0.75–0.85 | 0.38–0.69 |

A life "carries over badly" when its probe part is above 0.5. In the second fixed arm seed 5 also ends with a random part of 1.04.

## 4. The lives that carry over badly

- **Any change moves which seed fails; none removes the failure.** At 25,000 steps on seed 2 every variant was fine, including the head without the colour input (round 3, probe part 0.34–0.36 against 0.70). Over eight new seeds at 12,500 steps no variant failed, the unchanged head included (round 4, probe part 0.37–0.43 everywhere). At 87,500 steps each variant had one failure, on a different seed.
- **The life itself is healthy.** In the three failures the error on the life's own world is 0.19–0.26, as in the others. Parameter sizes at 25,000 steps (seed 2 against seeds 1 and 3) are not larger.
- **Both views fail, the wide view most on cursor moves** (2.2 to 60 times copy-last), although the local head writes only to the close-up. The fault is in what the shared layers hand the output heads on unfamiliar screens.
- **The test's empty starting state is not the cause.** `tools/probe/06b1/fresh-by-position.ts` rescored seed 2's saved weights (it reproduces the recorded 1.457 and 0.699): the error is even along the 40 transitions, and carrying the recurrent state across trajectories gives 1.454 and 0.691.
- **The landed predictor shows a mild form.** Its wide view on cursor moves is worse than copy-last in every life (1.05–1.50) and one seed in eight reaches 2.0 at 12,500 steps under every head (seed 11). The wide head is fully connected and has never beaten copy-last (Q35); here it does harm.

Not established: why the local head makes the bad case more likely. Twenty long lives against four is thin for the comparison of rates.

## 5. What this says about the limit

The rig reaches 0.30 with the action handed to the head directly and data from four lives. A real life reaches about 0.55 in four times the usual length. The differences are that a life's head reads the action through the shared state layer, sees each click once in a stream dominated by moves, and shares its trunk with a wide-view head that does not generalise. The first plan to take up the wide view (Q35) should measure whether fixing it removes the failures here.

## Correction (2026-12-19, later the same day)

Sections 4 and 5 and point 4 of the summary read as if the local head caused the lives that carry over badly. Plan 06b2's long lives show the landed predictor does it too: of 32 further lives of 100,000 steps with the landed predictor (a random explorer or a policy paid a diagnostic reward), three end with a probe part above 0.5 (0.53, 0.56, 0.59; random part 0.94–0.98), one of them with no reward at all. With the four scripted lives above that is 3 of 36 against 3 of 20 for the local head, which these counts cannot tell apart. What stands: the failure exists in long lives, it is a failure to carry over and not a blow-up, and it is not the test's starting state. What does not stand: that the local head makes it more likely. The reasons not to land the head are then its modest, late gain and its need for an explorer that already clicks.

## Compute

83 lives: 16 of 25,000 steps, 11 of 25,000, 32 of 12,500, 8 of 100,000 and 16 of 87,500, on one Mac at low priority, plus the offline rigs. The local head with 16 channels adds about 12% to a life's compute (Plan 06b §4).
