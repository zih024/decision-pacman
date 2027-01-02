#!/bin/bash
# 3c diagnostic: the student's calibration on its own task. For each final adapter: merge, convert to a
# Q8_0 GGUF, import into Ollama, score 1000 game validation states with training/score_ollama.py
# (per-option probabilities in "details"), then delete the Ollama model and the GGUF.
# SEEDS (default "1 2 3 4 5"). Models with a result file are skipped.
# Usage (repo root, venv active, Ollama running):
#   caffeinate -dimsu bash repro/scripts/game_calibration.sh lr3e5
set -e
set -o pipefail
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
SEEDS=${SEEDS:-1 2 3 4 5}
mkdir -p tmp

for prefix in "$@"; do
  for s in $SEEDS; do
    model=pacman-$prefix-s$s-988
    out=runs/gamescore_$model.json
    if [ -f $out ]; then
      echo "=== skip $model (done)"
      continue
    fi
    echo "=== $model ($(date +%H:%M))"
    gguf=tmp/$model-q8_0.gguf
    python pt/merge_lora.py runs/${prefix}_s$s/adapter tmp/merged > tmp/export.log 2>&1
    python $LLAMA/convert_hf_to_gguf.py tmp/merged --outtype q8_0 --outfile $gguf >> tmp/export.log 2>&1
    rm -rf tmp/merged
    zsh repro/scripts/import_gguf.sh $model $gguf
    python3 training/score_ollama.py --model $model --data data/v1/val --n 1000 --out $out
    ollama stop $model
    ollama rm $model
    rm -f $gguf
  done
done
echo "=== all done ($(date +%H:%M))"