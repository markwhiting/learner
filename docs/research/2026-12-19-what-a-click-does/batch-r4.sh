#!/bin/zsh
# Plan 06b1 round 4: how often does the local head go unstable, and does a fix change that? Eight new seeds, 12,500 steps (the unstable life showed by 5,000).
cd "$(dirname "$0")/../.."
common=(--steps 12500 --win 2500 --broad 0 --freshEvery 2500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0 --teacher 1)
run() { name=$1; seeds=$2; envs=$3; shift 3; for seed in ${=seeds}; do
  env ${=envs} nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b3/$name-s$seed.json > .local/06b3/$name-s$seed.log 2>&1 &
done }
B="X_LOCAL=16 X_LOCAL_CENTRE=1"
S="5 6 7 8 9 10 11 12"
run F1-orig "$S" "$B"
run F2-centre0 "$S" "$B X_LOCAL_CENTRE_INIT0=1"
wait
run F3-all3 "$S" "$B X_LOCAL_SLOW=out X_LOCAL_CENTRE_INIT0=1 X_LOCAL_ZSCALE=0.1"
run F4-plain "$S" "X_NONE=1"
wait
