#!/bin/bash
# 2g: KL regularization on top of lr3e5. pt/train.py, peak lr 3e-5, seeds (s, s) for s = 1..5,
# adapter every 200 steps.
#   klb01: --kl-beta 0.1
#   klb1:  --kl-beta 1.0
# Run on the GPU pod from the repo root, inside tmux:  bash repro/scripts/stage2_kl.sh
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
  run runs/klb01_s$s --seed $s --data-seed $s --kl-beta 0.1
  run runs/klb1_s$s --seed $s --data-seed $s --kl-beta 1.0
done
echo "=== all done"