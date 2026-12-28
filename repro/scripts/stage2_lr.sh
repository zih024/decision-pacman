#!/bin/bash
# 2e: learning-rate schedule. pt/train.py, seeds (s, s) for s = 1..5, adapter saved every 200 steps.
#   lr3e5:  peak learning rate 3e-5 instead of 1e-4
#   warm30: warmup over 30% of steps instead of 3%
# Run on the GPU pod from the repo root, inside tmux:  bash repro/scripts/stage2_lr.sh
# Finished runs (adapter saved) are skipped, so the script can be restarted.
set -e
set -o pipefail
mkdir -p runs

run() {
  out=$1
  shift
  if [ -f $out/adapter/adapter_config.json ]; then
    echo "=== skip $out (done)"
    return
  fi
  echo "=== $out"
  python pt/train.py --data data/sft_v1 --out $out --micro-batch 8 --save-every 200 "$@" 2>&1 | tee $out.log
}

for s in 1 2 3 4 5; do
  run runs/lr3e5_s$s --seed $s --data-seed $s --lr 3e-5
  run runs/warm30_s$s --seed $s --data-seed $s --warmup-frac 0.3
done
echo "=== all done"