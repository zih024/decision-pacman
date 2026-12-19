#!/bin/bash
# Stage 2 on one GPU pod, run from the repo root inside tmux:  bash repro/scripts/stage2_baseline.sh
# 2c: determinism. Seed 1, 100 steps, twice with default settings and twice with --deterministic.
# 2d: baseline. pt/train.py with seeds (s, s), s = 1..5, saving the adapter every 200 steps.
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
  python pt/train.py --data data/sft_v1 --out $out --micro-batch 8 "$@" 2>&1 | tee $out.log
}

# 2c: determinism (about 3 minutes each)
run runs/det_a --seed 1 --data-seed 1 --max-steps 100 --eval-rows 200
run runs/det_b --seed 1 --data-seed 1 --max-steps 100 --eval-rows 200
run runs/det_c --seed 1 --data-seed 1 --max-steps 100 --eval-rows 200 --deterministic
run runs/det_d --seed 1 --data-seed 1 --max-steps 100 --eval-rows 200 --deterministic
echo "=== 2c: default settings"
python repro/scripts/same_weights.py runs/det_a/adapter runs/det_b/adapter
echo "=== 2c: --deterministic"
python repro/scripts/same_weights.py runs/det_c/adapter runs/det_d/adapter

# 2d: baseline, 5 seeds (about 21 minutes each)
for s in 1 2 3 4 5; do
  run runs/base_s$s --seed $s --data-seed $s --save-every 200
done
echo "=== all done"