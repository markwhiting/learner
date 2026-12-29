#!/bin/zsh
# Late drift, round 2. The Mac restarted during round 1 (2026-12-29 17:18): A-ema has logs to step 87,500 only, no saved weights, and B never ran.
#   B-lrfall: as in batch-r1.sh, seeds 1-16.   A2-ema: A-ema again in full (same lives, deterministic), for the last checkpoint and the weights.
# Each arm starts only on mains power, and keeps the Mac from idle sleep while it runs.
cd "$(dirname "$0")/../../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --staysPut 1 --curiosityWeight 0)
run() { name=$1; envs=$2; shift 2
  until pmset -g batt | grep -q "'AC Power'"; do sleep 30; done
  echo "$(date) start $name"
  for seed in {1..16}; do
    env ${=envs} nice -n 15 caffeinate -i npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4d/$name-s$seed.json --dumpParams .local/06b4d/$name-params-s$seed.json > .local/06b4d/$name-s$seed.log 2>&1 &
  done; wait; echo "$(date) end $name" }
run B-lrfall "X_LR_T0=25000"
run A2-ema "X_NONE=1" --ema 2000,10000
