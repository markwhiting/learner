#!/bin/zsh
# Late drift, round 3: replication on new seeds 17-32, falling learning rates (B) against the life as it is (A), landed staysPut mask.
# Each arm starts only on mains power, and keeps the Mac from idle sleep while it runs.
cd "$(dirname "$0")/../../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --staysPut 1 --curiosityWeight 0)
run() { name=$1; envs=$2; shift 2
  until pmset -g batt | grep -q "'AC Power'"; do sleep 30; done
  echo "$(date) start $name"
  for seed in {17..32}; do
    env ${=envs} nice -n 15 caffeinate -i npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4d/$name-s$seed.json --dumpParams .local/06b4d/$name-params-s$seed.json > .local/06b4d/$name-s$seed.log 2>&1 &
  done; wait; echo "$(date) end $name" }
run B-lrfall "X_LR_T0=25000"
run A-ema "X_NONE=1" --ema 2000,10000
