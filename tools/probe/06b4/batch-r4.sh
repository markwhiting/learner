#!/bin/zsh
# Plan 06b4, round 4: does keeping the GRU from saturating stop lives from freezing and failing? Seeds 1-16, otherwise as A2-ema (round 2), the
# reference (4 of 16 failed: seeds 3, 9, 11, 14). C-gates: normalised sums inside the GRU's nonlinearities. D-input: only the GRU's input normalised.
# Preset test: failed = probe part > 0.5 at 100,000 steps; frozen = few of the 128 units varying (trunk-alive.ts, run with the same X_NORM).
# Runs from the memory-norm worktree; waits for round 3 to end and for mains power.
cd "$(dirname "$0")/../../.."
while pgrep -f '06b4/batch-r3.sh' > /dev/null; do sleep 20; done
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --staysPut 1 --curiosityWeight 0)
run() { name=$1; envs=$2; shift 2
  until pmset -g batt | grep -q "'AC Power'"; do sleep 30; done
  echo "$(date) start $name"
  for seed in {1..16}; do
    env ${=envs} nice -n 15 caffeinate -i npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4n/$name-s$seed.json --dumpParams .local/06b4n/$name-params-s$seed.json > .local/06b4n/$name-s$seed.log 2>&1 &
  done; wait; echo "$(date) end $name" }
run C-gates "X_NORM=gates"
run D-input "X_NORM=input"
