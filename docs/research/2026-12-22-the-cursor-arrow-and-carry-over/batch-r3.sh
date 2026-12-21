#!/bin/zsh
# Predictor-first plan, round 3 (100,000 steps, random explorer, no reward): replication on seeds 9-16, the mask (X_OVERLAY=1) against the landed predictor, to firm up the failure rates (round 2: 0 of 8 against 3 of 8).
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06c1/$name-s$seed.json --dumpParams .local/06c1/$name-params-s$seed.json > .local/06c1/$name-s$seed.log 2>&1 &
done }
run M1-overlay "9 10 11 12 13 14 15 16" "X_OVERLAY=1"
run M0-none "9 10 11 12 13 14 15 16" "X_NONE=1"
wait
