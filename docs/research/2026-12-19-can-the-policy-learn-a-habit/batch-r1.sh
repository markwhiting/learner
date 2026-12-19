#!/bin/zsh
# Plan 06b2 round 1: the two-step habit taken apart with privileged diagnostic rewards (never a design, invariant 2). Landed predictor, no curiosity reward.
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4/$name-s$seed.json > .local/06b4/$name-s$seed.log 2>&1 &
done }
S="1 2 3 4"
run H0-none "$S" "X_NONE=1"
run H1-respond "$S" "X_EXT_WEIGHT=1" --ext respond
run H2-over "$S" "X_EXT_WEIGHT=1" --ext over
run H3-shaped "$S" "X_EXT_WEIGHT=1" --ext shaped
wait
