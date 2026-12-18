#!/bin/zsh
# Plan 06b1 round 2: does a four-times-longer scripted life learn what a click does in the real learner, as the rig predicts? Local head with the colour under the cursor, against the landed predictor.
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0 --teacher 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b3/$name-s$seed.json > .local/06b3/$name-s$seed.log 2>&1 &
done }
run D1-long-local16c "1 2 3 4" "X_LOCAL=16 X_LOCAL_CENTRE=1"
run D2-long-plain "1 2 3 4" "X_NONE=1"
wait
