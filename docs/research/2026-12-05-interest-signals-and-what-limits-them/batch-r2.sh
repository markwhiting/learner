#!/bin/zsh
# Plan 06b round 2: the state fix (X_AUX: the state decodes the frame), the policy ceiling with it (a privileged reward for any event),
# and what lets the predictor learn events from event-rich experience (the scripted explorer): the state fix, the output layers' step size.
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--curiosityWeight 0 --residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b2/$name-s$seed.json --dumpParams .local/06b2/$name-params-s$seed.json > .local/06b2/$name-s$seed.log 2>&1 &
done }
run A1-rand-aux01 "1 2 3 4" "X_AUX=0.1"
run X2-ext-aux01 "1 2 3 4" "X_EXT_WEIGHT=1 X_AUX=0.1" --ext event
run U1-teach-aux01 "1 2 3 4" "X_AUX=0.1" --teacher 1
run U3-teach-head1 "1 2 3 4" "X_NONE=1" --teacher 1 --headLrScale 1
wait
