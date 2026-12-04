# Interest signals, and what limits them: behaviour hardly moves the fresh-world score

**Date:** 2026-12-05
**Status:** offline measurements by a research agent (AGENTS.md invariant 5) for Plan 06b (`docs/plans/2026-12-05-06b-interest-signals.md`). Nothing here is live and nothing here is merged into the learner. Four seeds per condition: first measurements, not confirmations. Every mechanism is a design change made by an agent, not something a learner discovered.

## In plain words

1. **No interest signal beat acting at random.** "More surprising than I expected" was worse than random in four lives of four. "Not seen lately" (novelty) and the two together ended level with random or slightly behind. None of them learned to click on things.
2. **The reason is not the signals. On this test, behaviour hardly matters.** A scripted explorer that is allowed to see the world's internals, and walks to things and clicks them, makes ten times as many things respond as random play does. Its learner scores 0.35–0.38 on the probe part where the random explorer's scores 0.37–0.39, and is worse on the random part (0.71–0.74 against 0.67–0.69). No signal can do better than the best behaviour, so no signal can clear the bar by more than a few hundredths as things stand.
3. **The limit is the predictor: it does not learn what a click does, even when shown ten times as many.** On clicks that respond, the close-up's error stays at 0.64–0.86 of "nothing changes" under the scripted explorer (0.88–0.90 under random).
4. **Making the state say what it sees works as a readout and changes nothing else.** With a small extra loss the cursor's position reads out of the state in every life (before, in one of two), and the room reads out a little better. Prediction did not improve and the policy learned no more.
5. **An output head that works locally helps a little, and only with eventful data.** A small convolutional head for the close-up brings clicks that respond to 0.56–0.73 under the scripted explorer. Under a random explorer it is level or worse, and at equal compute the overall gain is about 0.01–0.02.
6. **The policy can learn "go there", not "click that".** Rewarded directly for making anything happen (a privileged reward, as a diagnostic only), two lives of four learned to sit on the taskbar and switch rooms. None learned to click on things.

## Method

- **Lives:** `tools/probe/introspect-probe.ts`: the real learner on the CPU backend at CPU widths, the real four-room world, 25,000 steps, seeds 1 to 4. Deterministic.
- **Score:** the fresh-world set v1 of decision 0030, as loss ÷ copy-last (below 1 is better than assuming nothing changes), on its random part and its probe part, and by what the action did.
- **Reference:** the random explorer (`curiosityWeight` 0) with Plan 06a's fixed predictor (`residualDecay` 0, 250 replays per sleep, the last 2,000 steps) and the close-up's surround of 0031 (`foveaSurround` 1). 1,002.5 CU for the life. Every arm is that learner with the named change.
- **Experiment code:** everything but the reference runs on branch `diag/06b-experiments`, switched by environment variables, with no tests and no saved state. The exact commands are in `2026-12-05-interest-signals-and-what-limits-them/batch-r1.sh` to `batch-r4.sh` (the privileged-reward arm without the extra loss was launched by hand: `X_EXT_WEIGHT=1 --curiosityWeight 0 --ext event`).
- **Privileged arms are diagnostics, not designs.** The scripted explorer (§1) reads the world's internals to find things to click. The event reward (§3) pays the policy when the world reports an event. Neither is an input or a reward a learner may have (invariant 2, decision 0029). They are here to bound what behaviour and what the policy could achieve.
- **Behaviour figures** (things responding per 1,000 steps and so on) are means over the last 10,000 steps of a life.

## 1. The ceiling on behaviour: ten times the events, the same score

For a share of 40-step blocks the life's actions come from the fresh-world test's own prober (it walks to something interactive and clicks it); otherwise they are uniform random. The learner learns from whatever happens.

| Explorer | things responding per 1,000 steps | random part | probe part | close-up on clicks that respond | close-up on plain moves |
|---|---|---|---|---|---|
| random (reference) | 5–10 | 0.67–0.69 | 0.37–0.39 | 0.88–0.90 | 0.19–0.21 |
| scripted 25% of blocks | 18–34 | 0.67–0.75 | 0.36–0.40 | 0.86–0.91 | 0.17–0.23 |
| scripted 50% | 39–68 | 0.67–0.70 | 0.36–0.37 | 0.84–0.88 | 0.18–0.20 |
| scripted 100% | 82–95 | 0.71–0.74 | 0.35–0.38 | 0.64–0.86 | 0.18–0.21 |

- **The whole range of behaviour is worth 0.02–0.04 on the probe part,** and the fully scripted explorer pays for it on the random part.
- **Why so little: events are a small part of the test's error and the predictor barely learns them.** Clicks that respond are 5% of the close-up's copy-last error and widget changes 3% (0031's note, §1). Plain moves are 81% and are already at 0.19–0.21 under every explorer.
- **The wide view is at 1.00–1.07 in every arm.** Nothing here beats "nothing changes" on it.

## 2. Is it the state? An extra loss makes the state say what it sees

Q36 found the core's state says little about where the learner is. The extra loss (`X_AUX=0.1`): from the state alone, decode the current close-up and a fixed random 64-number summary of the current wide view. It costs 10% more compute (1,107.6 CU).

Readouts fitted afterwards on the final weights (`readout.ts` beside this note, after `tools/probe/room-readout.ts`):

| | cursor position (R²) | which room (accuracy, chance 0.25) | cursor over something clickable (AUC) |
|---|---|---|---|
| random, before (two lives) | 0.91–0.98 in one, 0.06–0.11 in the other | 0.54–0.56 | 0.81–0.89 |
| random + extra loss | 0.93–0.98 in all four | 0.55–0.69 | 0.80–0.91 |
| scripted + extra loss | | 0.72–0.78 | |

Scores:

| Arm | CU | random part | probe part | close-up on clicks that respond |
|---|---|---|---|---|
| random (reference) | 1,002.5 | 0.67–0.69 | 0.37–0.39 | 0.88–0.90 |
| random + extra loss | 1,107.6 | 0.67–0.81 | 0.39–0.41 | 0.85–0.89 |
| scripted 100% | 1,002.5 | 0.71–0.74 | 0.35–0.38 | 0.64–0.86 |
| scripted + extra loss | 1,107.6 | 0.73–0.81 | 0.35–0.36 | 0.67–0.84 |
| scripted, output layers at full step size (`headLrScale` 1) | 1,002.5 | 0.75–0.89 | 0.35–0.36 | 0.72–0.96 |

- **The state now holds the cursor and more of the room, and prediction is no better.** One random life's wide view went unstable (1.33).
- **"Is the cursor over something clickable" already read out well before** (0.81–0.89). The state was not what kept the policy from clicking.
- **A larger step for the output layers does not help either.** The wide view gets worse (1.06–1.24 on the random part).

## 3. What the policy can learn when paid directly (diagnostic)

The policy is paid 1 whenever the world reports that something responded, navigated, was revealed, a widget changed, or a room switch happened (`--ext event`). This is the easiest version of the policy's problem.

| Life | room switches per 1,000 steps | things responding per 1,000 | share of steps on the taskbar |
|---|---|---|---|
| random (reference) | 0–2 | 5–10 | 0.08–0.14 |
| event reward, seed 1 | 59 | 2 | 0.75 |
| event reward, seed 2 | 199 | 1 | 0.74 |
| event reward, seed 3 | 0 | 16 | 0.04 |
| event reward, seed 4 | 4 | 4 | 0.19 |
| event reward + extra loss, four seeds | 0–5 | 8–13 | 0.12–0.21 |

- **Two lives of four found the one habit that needs no looking: stay on the taskbar and press.** Their prediction suffered for it (0.82 and 1.01 on the random part).
- **No life learned to click on things,** which needs the cursor over a thing first and a press second.
- **With the extra loss on the state, no life learned a habit of either kind.**
- The policy is a linear readout of the state trained by one-step actor-critic. A reward that arrives only when two actions line up is rare under random play (about 1 step in 150), and one-step credit does not reach the move that set it up.

## 4. Is it the output head? A local head for the close-up

The predictor's output layers are fully connected: one weight per output number and hidden unit. A click inverts the colour of the shape under the cursor, wherever the shape is. A fully connected layer has to learn that separately for every position. The local head (`X_LOCAL=C`) is two 3×3 convolutions with C channels over the shifted close-up, conditioned on the predictor's hidden layer, added to the usual prediction.

| Arm | CU | random part | probe part | close-up on clicks that respond |
|---|---|---|---|---|
| scripted 100% | 1,002.5 | 0.71–0.74 | 0.35–0.38 | 0.64–0.86 |
| scripted + local head, 16 channels | 1,260.3 | 0.72–0.94 | 0.33–0.34 | 0.56–0.73 |
| the same at equal compute (step 17,500, ≤1,003 CU) | | | 0.356–0.362 | |
| scripted + local head, 8 channels | 1,079.7 | 0.70–0.84 | 0.34–0.36 | 0.69–0.96 |
| random (reference) | 1,002.5 | 0.67–0.69 | 0.37–0.39 | 0.88–0.90 |
| random + local head, 16 channels | 1,260.3 | 0.66–1.21 | 0.38–0.54 | 0.81–0.87 |
| random + local head, 8 channels | 1,079.7 | 0.67–0.74 | 0.39–0.41 | 0.84–0.87 |

- **With eventful data the local head learns more of what a click does** (0.56–0.73 against 0.64–0.86), and the probe part improves by 0.02–0.04 at 26% more compute. At equal compute the gain is 0.01–0.02.
- **With random data it is level or worse,** and one life of four went unstable.
- It is the only change measured here that moved the eventful transitions, and it needs a behaviour that produces events to do so.

## 5. The interest signals as drives

The reward to the policy is replaced by:

- **Expected surprise** (`X_LP=expected`; 0029's first candidate): a small head predicts the log of the prediction error from the state and the action; the reward is the error's excess over that, clipped to ±1.
- **Not seen lately** (`X_NOV=1`): a fixed random 64-number summary of the wide view is compared with the last 2,048; the reward is the mean distance to the 4 nearest, relative to its running mean, clipped to ±1. It gets bored by construction: a screen seen often is near its own past.
- **Both,** and both with half of all actions uniform (`exploreEpsilon` 0.5, the top of its range).

| Signal | random part | probe part | things responding per 1,000 | close-up on plain moves |
|---|---|---|---|---|
| none: random explorer (reference) | 0.67–0.69 | 0.37–0.39 | 5–10 | 0.19–0.21 |
| expected surprise | 0.74–0.93 | 0.45–0.67 | 0–4 | 0.29–0.58 |
| not seen lately | 0.68–0.75 | 0.39–0.45 | 1–11 | 0.21–0.29 |
| both | 0.68–0.73 | 0.38–0.42 | 2–5 | 0.20–0.25 |
| both, half the actions uniform | 0.69–0.90 | 0.39–0.58 | 2–7 | 0.20–0.48 |
| scripted explorer (ceiling, privileged) | 0.71–0.74 | 0.35–0.38 | 82–95 | 0.18–0.21 |

- **Expected surprise is worse than random in four lives of four.** Its lives narrow: the largest cursor moves fall from 31–32% of steps to 11–25%, three lives spend 29–37% of steps along the screen's edge, and one sits on the taskbar. A narrower life sees fewer kinds of move, and plain moves are most of the score.
- **Novelty stays broad and ends level with random or just behind** (probe part 0.39–0.45). It prefers the largest cursor moves (36–58% of steps against 31–32%), which change the wide view most. It does not click more than random.
- **Together they are the closest to random** (0.68–0.73 and 0.38–0.42), with the cursor flung further still (46–81% of steps at the largest move). **More uniform actions did not help:** two lives of four were worse.
- **No signal made more things respond than random play.** The scripted explorer shows what that would have been worth: about 0.02.

## What this changes

- **The bar of 0029 cannot be cleared on the overall score by any behaviour, with this predictor and this test.** The privileged ceiling is 0.02–0.04 on the probe part and negative on the random part. A comparison of interest signals on the overall score is, for now, a comparison of how little each narrows the life.
- **0029's bar says "above all on transitions random play rarely reaches". That part is where to read it,** and there the predictor is the limit: under the best behaviour, clicks that respond stay at 0.64–0.86 and the wide view at 1.
- **Order of work.** What a click does must be learnable before a drive toward clicks can pay. The local head is the first thing measured that moves it, and only with eventful data, so predictor and behaviour have to improve together.
- **The policy is a second limit, separate from the signal.** Even a direct reward teaches it only a position habit. One-step credit on a linear readout does not learn "move onto it, then press". The v2 design's multi-step credit (spec §4) is the candidate.
- **Q36 is partly answered.** A loss on the state makes it say where the cursor is and more of which room is in front. That alone buys nothing; whether it lets the unlanded wide-view shift of 0031 fire in the right room is untested.
- **Nothing lands in the learner from this plan.**

## What this does not establish

- **Four seeds, one world, CPU widths, 25,000 steps.** A longer life could let a slow signal pay; these lives do not show a trend that way.
- **Each signal is one form with one setting.** The weights, the memory size, the summary and the clip were chosen by arithmetic and not tuned. With the ceiling where it is, tuning could not have shown much.
- **The scripted explorer is one behaviour.** It clicks things. A behaviour that helps the wide view (scrolling in the scrolling room, switching rooms) might have a different ceiling; the wide view's error is mostly scrolling and no arm here learned it.
- **The local head is one design,** measured on top of a predictor without it in mind. Its cost (8–26% more compute) and its instability under random data are not explored.
- **The test weights transitions by their pixel error,** so rare events count for little. Whether the first metric should weight eventful transitions more is a question for the user (a new evaluator version under 0020), not something measured here.
- **The policy diagnostic used one reward and one credit rule.**

## Sources

- Code: branch `diag/06b-experiments` (commit `41a601d`): `packages/learner/src/learner.ts` (`X_AUX`, `X_LP`, `X_NOV`, `X_EXT_WEIGHT`, the forced-action hook), `model.ts` (`X_LOCAL`), `tools/probe/introspect-probe.ts` (`--teacher`, `--ext`). Not merged, not tested.
- Runs: `2026-12-05-interest-signals-and-what-limits-them/runs.json` (68 lives), with the batch scripts, `summ.py` and `readout.ts` as they were run from `.local/06b2/`. Only the reference arm is reproducible from the merged code.
- Earlier notes: `2026-11-19-what-the-predictor-can-learn.md` (the reference, where the error is, Q36), `2026-11-17-task-and-target-introspection.md` §7 (expected surprise).
- Decisions: 0018, 0021, 0029 (the bar), 0030, 0031 (proposed), 0032 (proposed). Spec: `docs/specs/2026-10-22-learner-v2-capabilities-design.md` §4.
