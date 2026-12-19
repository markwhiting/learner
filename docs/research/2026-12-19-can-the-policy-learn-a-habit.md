# Can the policy learn "move onto it, then press"? Rarely, late, and it does not help prediction

**Date:** 2026-12-19
**Status:** offline measurements by a research agent (AGENTS.md invariant 5) for Plan 06b2 (`docs/plans/2026-12-19-06b2-the-policys-habit.md`). Nothing is live and nothing is merged into the learner. The rewards in §1 to §3 read the world's internals: they are diagnostics of what the policy can learn, never a design (invariant 2, decision 0029). Four seeds per arm: first measurements, not confirmations.

Scores are prediction error on the fresh-world test v1 (0030) as a share of "nothing changes"; lower is better; overall and eventful scores are shown together (0033). All lives use the landed predictor with Plan 06b's fixed settings (surround on, replay 250 per sleep from the last 2,000, no residual decay). A "thing" is an element that can respond, the taskbar excluded. Per-life figures: `2026-12-19-can-the-policy-learn-a-habit/runs.json`.

## In plain words

1. **At the usual 25,000 steps a reward does not shape behaviour at all**, even one paid on every step for the simplest half of the habit.
2. **At 100,000 steps it starts to.** Paid directly, about 3 of 24 lives reached the scripted explorer's rate of clicking at some point, and one held it to the end. Nearly every paid life learned to press more when on a thing than off it. What it rarely learns is getting there.
3. **A longer or shorter horizon and less forced random action made no difference.**
4. **A learner that clicks twenty times as often does not predict fresh worlds better.** As in Plan 06b, behaviour hardly moves the score.
5. **The interest signals, re-run at 100,000 steps, all end behind no reward at all.** Given time to shape behaviour, they shape it away from things: none makes a learner click more, and expected surprise and the built-in curiosity park the cursor on the taskbar or the screen edge.
6. **Plan 06b's signal trials were too short to say anything about a signal's effect on behaviour.** Its conclusion that no signal clears the bar stands, now measured at a length where signals do act.

## 1. The habit taken apart, 25,000 steps

Last 10,000 steps of each life. "Gap" is the share of the learner's own steps with a press when the cursor is on a thing, minus the same when it is not.

| Paid for | Share of steps on a thing | Gap | Responses per 1,000 | Random part | Probe part | Eventful |
|---|---|---|---|---|---|---|
| nothing | 0.03–0.05 | −0.05 to +0.04 | 4–12 | 0.67–0.69 | 0.37–0.39 | 0.91–0.92 |
| a response | 0.04–0.07 | +0.04 to +0.18 | 0–15 | 0.67–0.74 | 0.39–0.47 | 0.92–0.94 |
| ending on a thing | 0.04, 0.04, 0.04, 0.14 | −0.10 to +0.02 | 1–6 | 0.69–0.83 | 0.38–0.47 | 0.93–0.94 |
| a response 1, on a thing 0.2 | 0.06–0.09 | +0.07 to +0.20 | 5–15 | 0.68–0.78 | 0.40–0.44 | 0.91–0.94 |

Being paid for ending on a thing has no chain to credit, and three lives of four do not move. So one-step credit is not the first obstacle.

## 2. The same at 100,000 steps

| Paid for | Peak responses per 1,000 in a 10,000-step window, by seed | Last 20,000 steps | Gap at the end | Random part | Probe part | Eventful |
|---|---|---|---|---|---|---|
| nothing | 12, 15, 12, 10 | 6, 13, 9, 5 | 0.00 | 0.63–0.66 (one life 0.98) | 0.35–0.36 (0.56) | 0.92–0.93 (1.14) |
| a response | 42, 9, **114**, 7 | 12, 4, 99, 4 | +0.14 to +0.21 | 0.68–0.76 | 0.36–0.42 | 0.93–0.95 |
| ending on a thing | 10, 22, 7, 22 | 6, 8, 2, 12 | −0.06 to +0.13 | 0.68–0.89 | 0.37–0.49 | 0.94–0.98 |
| a response 1, on a thing 0.2 | **278**, 99, 6, 4 | 227, 61, 2, 2 | +0.03 to +0.36 | 0.68–0.86 | 0.36–0.48 | 0.89–0.97 |

The scripted explorer of Plan 06b makes 82–95 responses per 1,000. Paid for ending on a thing, all four lives raised their share of steps on a thing to 0.10–0.48 in some window after 70,000 steps (reference 0.03–0.10), and none held it: one fell from 0.40 to 0.02.

The life with 227 responses per 1,000 at the end scores 0.74 on the random part and 0.42 on the probe part, behind every reference life that carried over; its eventful score, 0.89, is the best of the round.

## 3. Horizon and forced noise

Paid for a response, 100,000 steps.

| Arm | Peak responses per 1,000, by seed | Last 20,000 steps |
|---|---|---|
| discount 0.97 (default 0.9) | 7, 15, 62, 6 | 3, 3, 24, 5 |
| discount 0.5 | 12, 6, 22, 43 | 6, 2, 13, 10 |
| forced random action 2% (default 10%) | 5, 10, 82, 11 | 3, 6, 11, 3 |
| a response 1, on a thing 0.2, seeds 5–8 | 4, 4, 16, 28 | 4, 1, 12, 3 |

The same seed (3) is the one that climbs in each response-paid arm, which says the outcome depends more on the life's world and start than on these settings. Of 24 paid lives at this length, three passed 80 responses per 1,000 in some window and one ended there.

## 4. The interest signals at 100,000 steps

Settings as Plan 06b's round 4. The reference is the no-reward arm of §2.

| Drive | Random part | Probe part | Eventful | Responses per 1,000, last 20,000 steps | Where it ends up |
|---|---|---|---|---|---|
| none (reference) | 0.63–0.66 (one life 0.98) | 0.35–0.36 (0.56) | 0.92–0.93 (1.14) | 5–13 | everywhere |
| expected surprise | 0.73–1.78 | 0.44–1.22 | 0.96–2.02 | 0 | taskbar 0.29–0.96 of steps |
| novelty | 0.71–1.07 | 0.38–0.51 | 0.93–1.12 | 1–4 | off the taskbar, few presses on things |
| both | 0.69–0.80 | 0.38–0.46 | 0.92–0.95 | 1–8 | as novelty |
| built-in curiosity | 0.77–1.14 | 0.48–2.25 | 0.95–2.00 | 0–2 | screen edge 0.55–0.62 of steps |

Every signal's best life is behind the reference's three ordinary lives on both parts. None beats it on eventful transitions.

## 5. Long lives that carry over badly

Counting a life whose probe part ends above 0.5: among the 32 lives of §2 and §3 (landed predictor, no interest signal), three (0.53, 0.56, 0.59), one of them with no reward. With Plan 06b1's four scripted lives, 3 of 36. This corrects that plan's reading that its local head was the cause (see the correction in its note). The lives driven by signals fail more often (7 of 16), which there goes with parking in one place.

## What this says

- The policy can be shaped by reward, but needs about four times the usual life and then succeeds in a minority of lives and does not hold. Pressing at the right moment is learned; approaching is not. Approaching needs the state to say where things are relative to the cursor, which is Q36.
- Even perfect clicking does not move the fresh-world score, because the predictor does not learn what the clicks do (Plan 06b1) and cursor moves dominate the score.
- So no interest signal can clear 0029's bar with the present predictor and policy, at either length. The signals tried make things worse because the cheapest way to satisfy them is a place, not an interaction.

## Compute

64 lives: 16 of 25,000 steps and 48 of 100,000 (about 4,010 CU each), on one Mac at low priority.
