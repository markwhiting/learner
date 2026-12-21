#!/bin/zsh
# Predictor-first plan, round 2 (100,000 steps, random explorer, no reward): a learned "stays put" mask for the close-up (X_OVERLAY=1), against the landed predictor on new seeds. Reference for seeds 1-4: I0-none in .local/06b4.
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06c1/$name-s$seed.json --dumpParams .local/06c1/$name-params-s$seed.json > .local/06c1/$name-s$seed.log 2>&1 &
done }
run M1-overlay "1 2 3 4 5 6 7 8" "X_OVERLAY=1"
run M0-none "5 6 7 8" "X_NONE=1"
wait
