#!/bin/zsh
# Plan 06b round 1: the data ceiling. A privileged prober drives the learner's hands for a share of 40-step blocks (the rest uniform random).
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--curiosityWeight 0 --residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1)
run() { name=$1; seeds=$2; shift 2; for seed in ${=seeds}; do
  nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b2/$name-s$seed.json > .local/06b2/$name-s$seed.log 2>&1 &
done }
run T1-teacher100 "1 2 3 4" --teacher 1
run T2-teacher50 "1 2 3 4" --teacher 0.5
run T3-teacher25 "1 2 3 4" --teacher 0.25
run T0-random "1 2 3 4"
wait
