#!/bin/bash
# 2f: five more seeds (6-10) for the baseline and lr3e5, so each condition has 10 trained models.
# Same settings as stage2_baseline.sh (base) and stage2_lr.sh (lr3e5); adapter every 200 steps.
# Run on the GPU pod from the repo root, inside tmux:  bash repro/scripts/stage2_more_seeds.sh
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

for s in 6 7 8 9 10; do
  run runs/base_s$s --seed $s --data-seed $s
  run runs/lr3e5_s$s --seed $s --data-seed $s --lr 3e-5
done
echo "=== all done"