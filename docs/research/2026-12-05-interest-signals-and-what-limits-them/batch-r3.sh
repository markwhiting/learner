#!/bin/zsh
# Plan 06b round 3: a local (convolutional) output head for the close-up (X_LOCAL = channels), under the scripted and the random explorer.
cd "$(dirname "$0")/../.."
until [ "$(ls .local/06b2/ | grep -E '^(A1|X2|U1|U3)-.*-s[0-9].json$' | grep -vc params)" -ge 16 ]; do sleep 20; done
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--curiosityWeight 0 --residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b2/$name-s$seed.json --dumpParams .local/06b2/$name-params-s$seed.json > .local/06b2/$name-s$seed.log 2>&1 &
done }
run L1-teach-local16 "1 2 3 4" "X_LOCAL=16" --teacher 1
run L2-rand-local16 "1 2 3 4" "X_LOCAL=16"
run L3-teach-local8 "1 2 3 4" "X_LOCAL=8" --teacher 1
run L4-rand-local8 "1 2 3 4" "X_LOCAL=8"
wait
