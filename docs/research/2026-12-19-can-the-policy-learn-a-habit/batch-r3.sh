#!/bin/zsh
# Plan 06b2 round 3 (100,000 steps): does a longer horizon or less forced noise make the habit come sooner or more often? Paid for responses only (the whole habit). Plus four new seeds of the shaped reward, to count how often the habit forms.
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 10000 --broad 0 --freshEvery 50000)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4/$name-s$seed.json > .local/06b4/$name-s$seed.log 2>&1 &
done }
S="1 2 3 4"
run J1-respond-g97 "$S" "X_EXT_WEIGHT=1" --ext respond --gamma 0.97
run J2-respond-g50 "$S" "X_EXT_WEIGHT=1" --ext respond --gamma 0.5
run J3-respond-eps02 "$S" "X_EXT_WEIGHT=1" --ext respond --exploreEpsilon 0.02
run J4-shaped "5 6 7 8" "X_EXT_WEIGHT=1" --ext shaped
wait
