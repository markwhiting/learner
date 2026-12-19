#!/bin/zsh
# Plan 06b2 round 4 (100,000 steps): the interest signals of Plan 06b again, at the length where round 2 showed a reward starts to shape behaviour. Reference: I0-none (round 2). Settings as Plan 06b round 4.
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 10000 --broad 0 --freshEvery 50000)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4/$name-s$seed.json > .local/06b4/$name-s$seed.log 2>&1 &
done }
S="1 2 3 4"
run K1-expected "$S" "X_LP=expected"
run K2-novelty "$S" "X_LP=none X_NOV=1"
run K3-exp-nov "$S" "X_LP=expected X_NOV=1"
run K4-builtin "$S" "X_NONE=1"
wait
