#!/bin/zsh
# Plan 06b1 round 3: why does the local head with the colour under the cursor go unstable in seed 2? Seed 1 as the check that a fix keeps the gain.
cd "$(dirname "$0")/../.."
common=(--steps 25000 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0 --teacher 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b3/$name-s$seed.json > .local/06b3/$name-s$seed.log 2>&1 &
done }
B="X_LOCAL=16 X_LOCAL_CENTRE=1"
run E1-slowout "1 2" "$B X_LOCAL_SLOW=out"
run E2-slowall "1 2" "$B X_LOCAL_SLOW=all"
run E3-centre0 "1 2" "$B X_LOCAL_CENTRE_INIT0=1"
run E4-zscale "1 2" "$B X_LOCAL_ZSCALE=0.1"
run E5-nocentre "2" "X_LOCAL=16"
run E6-all3 "1 2" "$B X_LOCAL_SLOW=out X_LOCAL_CENTRE_INIT0=1 X_LOCAL_ZSCALE=0.1"
wait
