#!/bin/zsh
# Plan 06b round 4: the interest signals as drives. Expected surprise, "not seen lately" novelty, both, and both with half the actions uniform.
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b2/$name-s$seed.json --dumpParams .local/06b2/$name-params-s$seed.json > .local/06b2/$name-s$seed.log 2>&1 &
done }
run S1-expected "1 2 3 4" "X_LP=expected"
run S2-novelty "1 2 3 4" "X_LP=none X_NOV=1"
run S3-exp-nov "1 2 3 4" "X_LP=expected X_NOV=1"
run S4-exp-nov-eps50 "1 2 3 4" "X_LP=expected X_NOV=1" --exploreEpsilon 0.5
wait
