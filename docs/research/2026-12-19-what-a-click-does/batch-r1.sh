#!/bin/zsh
# Plan 06b1 round 1: the local head with the colour under the cursor (X_LOCAL_CENTRE=1), under the scripted and the random explorer.
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b3/$name-s$seed.json --dumpParams .local/06b3/$name-params-s$seed.json > .local/06b3/$name-s$seed.log 2>&1 &
done }
run C1-teach-local16c "1 2 3 4" "X_LOCAL=16 X_LOCAL_CENTRE=1" --teacher 1
run C2-rand-local16c "1 2 3 4" "X_LOCAL=16 X_LOCAL_CENTRE=1"
run C3-teach-local8c "1 2 3 4" "X_LOCAL=8 X_LOCAL_CENTRE=1" --teacher 1
run C4-teach25-local16c "1 2 3 4" "X_LOCAL=16 X_LOCAL_CENTRE=1" --teacher 0.25
wait
