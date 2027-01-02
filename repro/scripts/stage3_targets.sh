#!/bin/bash
# 3c: label sharpness and calibration transfer. pt/train.py with the lr3e5 recipe (peak lr 3e-5),
# seeds (s, s) for s = 1..5, adapter every 200 steps.
#   sharp: --target-mode sharp --target-tau 0.5 (softmax of oracle values / 25 instead of / 50)
#   hard:  --target-mode hard --label-smoothing 0.1
# Run on the GPU pod from the repo root, inside tmux:  bash repro/scripts/stage3_targets.sh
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
  python pt/train.py --data data/sft_v1 --out $out --micro-batch 8 --save-every 200 --lr 3e-5 "$@" 2>&1 | tee $out.log
}

for s in 1 2 3 4 5; do
  run runs/sharp_s$s --seed $s --data-seed $s --target-mode sharp --target-tau 0.5
  run runs/hard_s$s --seed $s --data-seed $s --target-mode hard --label-smoothing 0.1
done
echo "=== all done"