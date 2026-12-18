#!/bin/zsh
# Plan 06b1 round 5: long scripted lives (100,000 steps) for the local head with the two fixes that follow the learner's existing rules (new inputs start at zero; a zero-started output layer trains at the slower rate), all three fixes, and the head as it was on new seeds.
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0 --teacher 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b3/$name-s$seed.json > .local/06b3/$name-s$seed.log 2>&1 &
done }
B="X_LOCAL=16 X_LOCAL_CENTRE=1"
run G1-long-c0slow "1 2 3 4 5 6 7 8" "$B X_LOCAL_SLOW=out X_LOCAL_CENTRE_INIT0=1"
run G2-long-all3 "1 2 3 4" "$B X_LOCAL_SLOW=out X_LOCAL_CENTRE_INIT0=1 X_LOCAL_ZSCALE=0.1"
run G3-long-orig "5 6 7 8" "$B"
wait
