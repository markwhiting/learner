# 0037 — Plan 06b3 calls: the carry-over failure is the cursor arrow's repair; a stays-put mask is proposed as an optional setting

- **Date:** 2026-12-22
- **Status:** accepted in part (2026-12-29, user: call 2, as recorded in 0038); the other calls remain the agent's
- **Decided by:** agent proposal awaiting confirmation, under the user's standing instruction to keep moving and label design calls. The direction is the user's (0036).
- **Resolves:** the choices of `docs/plans/2026-12-22-06b3-carry-over.md`; part of Q35

## Context

0036 put the predictor first: the lives that predict fresh worlds badly, and the wide view. The measurements are in `docs/research/2026-12-22-the-cursor-arrow-and-carry-over.md`.

## Decision

**Agent's calls, not yet confirmed:**

1. **The working explanation of the failure is the cursor arrow.** The shift rule drags the arrow; the close-up head repairs it with a nearly fixed pattern; in failed lives that pattern is larger and wrong for fresh worlds. Why it grows in some lives is not known.
2. **Propose building the stays-put mask as an optional setting**, off by default and bit-identical when off (0018, 0021), with tests, as with the surround and the shift gain (0031). It is an architectural prior that reads only declared inputs (invariant 1, 2). It costs about 3% compute. It is not built until the user agrees.
3. **The evidence is stated as suggestive.** 0 of 16 masked lives failed against 3 of 16; by chance that happens about one time in nine. Healthy scores do not change.
4. **Weight decay on the head is not tried.** Head weights are the same size in healthy and failed lives.
5. **The wide view's head is left as it is for now.** It contributes nothing in these lives, but switching it off was not run as a life.

## Alternatives considered

- **More seeds before proposing:** would firm the count, at about 95 minutes per 16 lives. Reasonable; the proposal does not depend on it because the mask costs little and does no harm to healthy lives.
- **Fix the arrow in place by hand** (a fixed mask): simpler, but it puts knowledge of the cursor into the design; the learned mask finds it in every life.
- **The local output head** (0034): ruled out by the user in 0036.

## Consequences

- Q35's carry-over part has a cause and a candidate fix; the wide view and the remaining unsteadiness stay open.
- Experiment code stays on branch `diag/06b2-experiments`.

## Correction, 2026-12-29 (before any confirmation)

Call 1 overstates. Late drift is about as common with the mask (6 of 16 lives) as without (4 of 12), but smaller (0.05–0.14 against 0.11–0.51). The arrow's repair is where the damage shows; why a life starts to drift is not known. The proposal in call 2 stands as a limit on the damage, not a cure. See the note's correction section.

## Correction, 2027-01-01

Call 3's count did not repeat. With the mask as built (0038), 4 of 16 lives failed, about the rate without it (3 of 16). The mask is not shown to prevent or limit the failure. `staysPut` stays an optional setting, off by default. The likely cause is a recurrent state that stops varying with the screen, under test as Plan 06b4. See the note's second correction.
