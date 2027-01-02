#!/bin/zsh
# Plan 06b4, round 5: repeat of C-gates (round 4: 0 of 16 failed or frozen, against 4 of 16 in the reference) on seeds never used before.
# Seeds 33-48 with its own reference (R-ref), then seeds 17-32 (reference: A-ema of round 3, to step 87,500 only).
# Rules, written 2027-01-02 before any result of this round:
#   repeats: on seeds 33-48 no life with the normalised GRU fails (probe part > 0.5) or freezes (< 60 of 128 units vary), and its end score on the
#   random part is better than the reference in at least 12 of 16 pairs. Failure counts are then pooled over every seed that has both arms.
# Safe to start again after a restart of the Mac: finished lives are skipped. Starts after round 4, on mains power.
cd "$(dirname "$0")/../../.."
while pgrep -f '06b4/batch-r4.sh' > /dev/null; do sleep 20; done
common=(--steps 100000 --win 12500 --broad 0 --freshEvery 12500)
fixed=(--residualDecay 0 --replayPerSleep 250 --bufferSize 2000 --foveaSurround 1 --staysPut 1 --curiosityWeight 0)
run() { name=$1; envs=$2; seeds=($(seq $3 $4)); shift 4
  until pmset -g batt | grep -q "'AC Power'"; do sleep 30; done
  echo "$(date) start $name"
  for seed in $seeds; do
    [[ -s .local/06b4n/$name-params-s$seed.json && -s .local/06b4n/$name-s$seed.json ]] && continue
    env ${=envs} nice -n 15 caffeinate -i npx tsx tools/probe/introspect-probe.ts --seed $seed $common $fixed "$@" --out .local/06b4n/$name-s$seed.json --dumpParams .local/06b4n/$name-params-s$seed.json > .local/06b4n/$name-s$seed.log 2>&1 &
  done; wait; echo "$(date) end $name" }
run C-gates "X_NORM=gates" 33 48
run R-ref "X_NONE=1" 33 48
run C-gates "X_NORM=gates" 17 32
