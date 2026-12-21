#!/bin/zsh
# Predictor-first plan, round 1: re-run the no-reward life that carried over badly (seed 4) and a healthy one (seed 1), saving weights at 50,000 and 100,000 steps for offline ablation. Deterministic: same lives as I0-none in .local/06b4.
cd "$(dirname "$0")/../.."
fixed=(--win 10000 --broad 0 --freshEvery 50000 --residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --curiosityWeight 0)
for seed in 4 1; do for steps in 50000 100000; do
  nohup nice -n 15 npx tsx tools/probe/introspect-probe.ts --seed $seed --steps $steps $fixed --out .local/06c1/none-s$seed-$steps.json --dumpParams .local/06c1/none-params-s$seed-$steps.json > .local/06c1/none-s$seed-$steps.log 2>&1 &
done; done
wait
