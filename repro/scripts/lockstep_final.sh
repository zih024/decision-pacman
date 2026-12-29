#!/bin/bash
# 2f: lockstep game play of the final checkpoints (step 988) of Stage 2 conditions, on the Mac.
# For each final adapter: merge the LoRA, convert to a Q8_0 GGUF, import into Ollama, play 10 lockstep
# games (seeds SEED..SEED+9, default 100-109, 300 s cap, as in Stage 1), then delete the Ollama model
# and the GGUF. Conditions alternate by seed, so a partial run stays balanced. Finished models are skipped.
# Usage (repo root, venv active, Ollama running):
#   SEED=110 caffeinate -dimsu bash repro/scripts/lockstep_final.sh base lr3e5 2>&1 | tee runs/lockstep_final_110.log
set -e
set -o pipefail
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
SEED=${SEED:-100}
mkdir -p tmp

for s in 1 2 3 4 5; do
  for prefix in "$@"; do
    model=pacman-$prefix-s$s-988
    if [ $SEED = 100 ]; then
      marker=runs/lockstep_$model.done
    else
      marker=runs/lockstep_${model}_seed$SEED.done
    fi
    if [ -f $marker ]; then
      echo "=== skip $model seeds $SEED+ (done)"
      continue
    fi
    echo "=== $model seeds $SEED+ ($(date +%H:%M))"
    gguf=tmp/$model-q8_0.gguf
    python pt/merge_lora.py runs/${prefix}_s$s/adapter tmp/merged > tmp/export.log 2>&1
    python $LLAMA/convert_hf_to_gguf.py tmp/merged --outtype q8_0 --outfile $gguf >> tmp/export.log 2>&1
    rm -rf tmp/merged
    zsh repro/scripts/import_gguf.sh $model $gguf
    npm run headless -- --policy $model --games 10 --seed $SEED --clock lockstep --max-seconds 300
    ollama stop $model
    ollama rm $model
    rm -f $gguf
    touch $marker
  done
done
echo "=== all done ($(date +%H:%M))"