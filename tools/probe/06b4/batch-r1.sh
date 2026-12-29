#!/bin/zsh
# Late drift (decision 0038), 100,000 steps, random explorer, no reward, the landed staysPut mask, seeds 1-16 per arm.
#   A-ema: the life as it is; running averages of its weights (time constants 2,000 and 10,000 steps) scored beside it.
#   B-lrfall: both learning rates fall as 25,000 / steps from step 25,000 (a quarter of their size at the end).
cd "$(dirname "$0")/../.."
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --staysPut 1 --curiosityWeight 0)
run() { name=$1; envs=$2; shift 2; for seed in {1..16}; do
  env ${=envs} nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4d/$name-s$seed.json --dumpParams .local/06b4d/$name-params-s$seed.json > .local/06b4d/$name-s$seed.log 2>&1 &
done; wait }
run A-ema "X_NONE=1" --ema 2000,10000
run B-lrfall "X_LR_T0=25000"
