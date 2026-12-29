#!/bin/bash
# 2f: lockstep game play of the final checkpoints (step 988) of Stage 2 conditions, on the Mac.
# For each final adapter: merge the LoRA, convert to a Q8_0 GGUF, import into Ollama, play GAMES lockstep
# games starting at game seed SEED (defaults 10 and 100, 300 s cap, as in Stage 1), then delete the
# Ollama model and the GGUF. SEEDS (default "1 2 3 4 5") lists the training seeds of the models.
# Conditions alternate by training seed, so a partial run stays balanced. Finished models are skipped.
# Usage (repo root, venv active, Ollama running):
#   SEEDS="6 7 8 9 10" GAMES=20 caffeinate -dimsu bash repro/scripts/lockstep_final.sh base lr3e5
set -e
set -o pipefail
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
SEEDS=${SEEDS:-1 2 3 4 5}
SEED=${SEED:-100}
GAMES=${GAMES:-10}
mkdir -p tmp

for s in $SEEDS; do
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
    echo "=== $model seeds $SEED+, $GAMES games ($(date +%H:%M))"
    gguf=tmp/$model-q8_0.gguf
    python pt/merge_lora.py runs/${prefix}_s$s/adapter tmp/merged > tmp/export.log 2>&1
    python $LLAMA/convert_hf_to_gguf.py tmp/merged --outtype q8_0 --outfile $gguf >> tmp/export.log 2>&1
    rm -rf tmp/merged
    zsh repro/scripts/import_gguf.sh $model $gguf
    npm run headless -- --policy $model --games $GAMES --seed $SEED --clock lockstep --max-seconds 300
    ollama stop $model
    ollama rm $model
    rm -f $gguf
    touch $marker
  done
done
echo "=== all done ($(date +%H:%M))"