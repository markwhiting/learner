# 0038 — The user agrees: build the stays-put mask as an optional setting, then look for the cause of the late drift

- **Date:** 2026-12-29
- **Status:** accepted
- **Decided by:** user (what to build and the order of work); agent (the design details below, labelled)
- **Resolves:** call 2 of 0037; part of Q35

## Context

The agent reported Plan 06b3, with the correction that the mask limits the damage and does not remove its cause, and recommended in order: build the mask as an optional setting; find the cause of the late drift (a running average of the weights, and separately a learning rate that falls with age); then the wide view; then the postponed plan for lives outside the browser. It asked: "Should I build the mask into the learner as an optional setting, off by default, and then start the late-drift tests?"

The user answered: "lets do it".

## Decision

**User:** build the mask as an optional setting, off by default, and then run the late-drift tests.

**Agent's calls, not yet confirmed:**

1. **The setting is `staysPut` (0 or 1), and it needs `foveaSurround`.** On without the surround, it is refused.
2. **The formula differs slightly from the one measured in Plan 06b3.** The measured one leaked a little of the wide view into the close-up while the shift's gate was closed, so a newborn did not predict exactly "nothing changes" as 0015 requires. The built one does: masked cells leave the shift term altogether. Three saved lives of Plan 06b3 score the same under both to within 0.001 on the overall parts (seeds 1, 7, 16). Whole lives with the built form are the next batch.
3. **It is the first optional mechanism that adds a parameter** (256 numbers before the output layers). The checkpoint version is not raised: a state's saved settings say which form it has, and a state whose setting and parameters disagree is refused.
4. **It is not a gene yet and no live life has it,** as with the surround (0031); that waits for genome schema 2.

## Alternatives considered

- **Landing the measured formula as it was:** breaks the newborn property for no gain.
- **Raising the checkpoint version:** would end every live life for a setting none of them has.

## Consequences

- Without the setting the learner is bit-identical to before (tested on updates, actions and the saved state).
- The wide view and lives outside the browser follow the late drift, unless the user reorders them.
