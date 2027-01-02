# Why some lives predict fresh worlds badly: the cursor arrow, and a mask that keeps it in place

**Date:** 2026-12-22
**Status:** offline measurements by a research agent (AGENTS.md invariant 5) for Plan 06b3 (`docs/plans/2026-12-22-06b3-carry-over.md`), the work the user put first in decision 0036. Nothing is live and nothing is merged into the learner. Sixteen lives per arm; the difference in failure counts is suggestive, not established (§3).

Scores are prediction error on the fresh-world test v1 (0030) as a share of "nothing changes"; lower is better; overall and eventful scores are shown together (0033). All lives are 100,000 steps of a random explorer with no reward, with Plan 06b's fixed settings (surround on, replay 250 per sleep from the last 2,000, no residual decay). Per-life figures: `2026-12-22-the-cursor-arrow-and-carry-over/runs.json`.

## In plain words

1. **The cursor-shift rule alone is worse than "nothing changes" on cursor moves.** It slides the whole close-up, including the cursor's arrow, which in truth always sits at the same place.
2. **The close-up's output head repairs that, and the repair is most of the score.** It does so with a pattern that is nearly fixed per action and barely looks at the screen.
3. **In the lives that carry over badly, that fixed pattern is larger and is wrong for fresh worlds.** Switching the head off makes one such life better.
4. **A learned mask for "what stays put when the view shifts" removes the need for the repair.** Every one of 16 lives learned it, in the shape of the arrow, and the shift rule alone then scores 0.32–0.34 on moves instead of 1.14–1.21.
5. **With the mask no life of 16 failed, against 3 of 16 without.** Healthy lives score the same with and without it. One masked life still drifted to 0.83 on the random part. **This did not repeat: 4 of 16 failed in the next batch (see the correction of 2027-01-01).**
6. **The wide view's head contributes nothing.** Switching it off never worsens the score.

## 1. Taking a failed life apart

Plan 06b2's failing no-reward life (seed 4) and a healthy one (seed 1) were re-run with weights saved; the re-runs reproduced the originals exactly. The saved weights were then scored on the fresh-world set with parts switched off (`tools/probe/06c1/fresh-ablate.ts`). Close-up on random moves, 100,000 steps:

| | Healthy (seed 1) | Failed (seed 4) | Healthy (seed 6) | Failed (seed 7) |
|---|---|---|---|---|
| as saved | 0.24 | 0.93 | 0.18 | 1.36 |
| close-up head off (shift alone) | 1.14 | 1.14 | 1.21 | 1.14 |
| state replaced by zeros | 1.08 | 10.6 | 1.50 | 6.26 |

- The wide head changes the overall score by at most 0.02 when switched off, always for the better. It is worse than copy-last on moves in every life (1.1–2.8).
- Plan 06a1's oracle agrees with the reading: an exact shift scores 0.63 on plain moves, and 0.21 once the arrow is kept in place.

## 2. What the head's output is

`tools/probe/06c1/trunk-stats.ts` splits the close-up head's output on the fresh set into what it would be with the average state (same action) and the remainder. Sizes are root mean square; "nothing changes" errs by 0.13 (random part).

| Life | Output with the average state | State-dependent part |
|---|---|---|
| landed, healthy (seeds 6, 8) | 0.10, 0.12 | 0.03, 0.02 |
| landed, failed (seeds 5, 7) | 0.16, 0.18 | 0.02, 0.03 |
| mask (seeds 1, 4, 6, 7) | 0.06, 0.06, 0.04, 0.04 | 0.02, 0.03, 0.02, 0.02 |

- The head's weights are the same size in healthy and failed lives (root mean square 0.034–0.042), so weight decay on the head was not tried.
- Time spent per room, by window, does not separate failed lives from healthy ones.
- **Hypothesis, not shown:** the fixed pattern holds an average picture of the life's own world, and that is what does not carry over.

## 3. The mask

**Mechanism** (experiment switch `X_OVERLAY=1`, branch `diag/06b2-experiments`): one learned number per close-up cell, 256 in all, starting near zero. Where it is on, the shift takes its source from the wide view's picture of that cell instead of the close-up's, and the prediction keeps the close-up's own cell. Nothing in it names a cursor. It is an architectural prior in the sense of invariant 1 and reads only the learner's declared inputs. Compute: 4,131 CU per 100,000 steps against 4,010 (+3%).

**What it learns:** in all 16 lives, 6–8 cells above one half, in the shape of the arrow.

**Shift alone, with the mask** (three lives): random moves 0.32–0.34, probe moves 0.18–0.19; overall 0.69–0.72 random part, 0.38 probe part. The head adds at most 0.06 beyond that, and in one life subtracts 0.01 on the probe part.

**Lives at 100,000 steps, seeds 1–16 in both arms:**

| | Landed predictor | With the mask |
|---|---|---|
| probe part above 0.5 (carried over badly) | 3 of 16 (seeds 4, 5, 7) | 0 of 16 |
| random part above 0.75 | 5 of 16 (also seeds 11, 16) | 1 of 16 (seed 16, 0.83) |
| random part, the remaining lives | 0.63–0.72 | 0.63–0.74 |
| probe part, the remaining lives | 0.34–0.39 | 0.34–0.39 |
| eventful, the remaining lives | 0.90–0.97 | 0.91–0.95 |
| median, all lives (random / probe / eventful) | 0.67 / 0.37 / 0.93 | 0.67 / 0.36 / 0.93 |

- By chance alone, 0 against 3 of 16 happens about one time in nine (one-sided exact test), and 1 against 5 about one time in twelve. The same seeds that fail without the mask pass with it.
- Among landed-predictor lives with no reward and a random explorer the failure rate here (3 of 16) is higher than the 3 of 36 counted across Plan 06b2's long lives.
- The mask does not remove the unsteadiness. Seed 16 drifts in both arms; five more masked lives end 0.05–0.09 above their own best on the random part (corrected 2026-12-29, see below); two wobbled and recovered (0.74/0.47 at 75,000 steps, 0.85/0.38 at 62,500).
- The mask does nothing for events: clicks that respond stay at 0.87–1.02 on the close-up.

## 4. What is not answered

- Why the head's fixed pattern grows in some lives, and why seed 16 drifts with the mask.
- Whether masked lives fail at longer lengths.
- The wide view still never beats copy-last. Its head could be switched off at no cost in these lives; that was not run as a life.

## Correction, 2026-12-29

§3 first said five masked lives end 0.04–0.08 above their own best. Recomputed from `runs.json`, it is 0.05–0.09, plus seed 16 at 0.14. Compared with the landed predictor this narrows what the mask can be said to do:

| Random part at 100,000 steps against the life's own best | Landed (seeds 5–16, scored every 12,500 steps) | With the mask (seeds 1–16) |
|---|---|---|
| lives ending 0.05 or more above it | 4 of 12 | 6 of 16 |
| size of the rise in those lives | 0.11, 0.21, 0.46, 0.51 | 0.05–0.09 (five), 0.14 |

- **Late drift is about as common with the mask; it is smaller.** The mask limits the damage and does not remove the cause. "Traced to the cursor arrow" describes where the damage shows, not why a life starts to drift.
- Landed seeds 1–4 were scored only twice, so they are left out of this table.
- The 0.75 line on the random part (§3) and the 0.05 line here were chosen after seeing the scores. Only the 0.5 line on the probe part was set beforehand.

## Correction, 2027-01-01: the mask does not prevent the failure

Sixteen whole lives with the mask as built into the learner (`staysPut`; seeds 1–16, otherwise the same runs) finished on 2026-12-30.

| At 100,000 steps | Without the mask | Mask as measured here | Mask as built |
|---|---|---|---|
| probe part above 0.5 (carried over badly) | 3 of 16 | 0 of 16 | **4 of 16** (seeds 3, 9, 11, 14) |

- **There is no longer evidence that the mask prevents the failure.** 0 against 4 of 16 happens by chance about one time in ten, and the built formula differs slightly (0038), so either could explain the gap. The mask as built fails about as often as no mask.
- **§1 and §2 still hold as descriptions:** the close-up head is where the damage shows.
- **The likely cause lies deeper, in the recurrent state.** In the failed lives its units have mostly stopped varying with the screen. In both groups checked, the failures are exactly the lives with the fewest varying units (of 128): 0, 0, 2 and 49 with the mask as built against 59 or more in the rest; 41, 43 and 58 without the mask against 90 or more (13 lives checked). This is an association; a test of the cause is running and will be reported as Plan 06b4. Diagnostics: branch `diag/06b4-late-drift`, `tools/probe/06b4/trunk-alive.ts`.
