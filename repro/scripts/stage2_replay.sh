#!/bin/bash
# 2h: self-distillation replay on databricks-dolly-15k, on top of lr3e5 (peak lr 3e-5).
# Run on the GPU pod from the repo root, inside tmux.
#   bash repro/scripts/stage2_replay.sh pilot
#       200 steps of seed 1 twice: lambda 0 (measure the replay KL without training on it) and lambda 1.
#   bash repro/scripts/stage2_replay.sh full L1 L2
#       seeds 1-5 for each of two lambdas, adapter every 200 steps, 4 replay rows per forward pass;
#       runs are named rpl<lambda>, with the decimal point written as p (lambda 0.3 -> rpl0p3).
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
  python pt/train.py --data data/sft_v1 --out $out --micro-batch 8 --lr 3e-5 \
    --replay data/replay_dolly/train.jsonl "$@" 2>&1 | tee $out.log
}

if [ "$1" = pilot ]; then
  run runs/pilot_rpl0 --seed 1 --data-seed 1 --replay-lambda 0 --max-steps 200
  run runs/pilot_rpl1 --seed 1 --data-seed 1 --replay-lambda 1 --max-steps 200
elif [ "$1" = full ]; then
  for s in 1 2 3 4 5; do
    for l in $2 $3; do
      run runs/rpl${l/./p}_s$s --seed $s --data-seed $s --replay-lambda $l --replay-micro 4 --save-every 200
    done
  done
else
  echo "usage: $0 pilot | full LAMBDA1 LAMBDA2"
  exit 1
fi
echo "=== all done"