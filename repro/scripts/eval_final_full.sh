#!/bin/bash
# 3b: JevBench with full answer distributions for final checkpoints (step 988), on the Mac.
# For each final adapter: merge the LoRA, convert to a Q8_0 GGUF, import into Ollama, run
# repro/scripts/jevbench_full.py, then delete the Ollama model and the GGUF.
# SEEDS (default "1 2 3 4 5") lists the training seeds. Models with a result file are skipped.
# Usage (repo root, venv active, Ollama running):
#   SEEDS="1 2 3 4 5 6 7 8 9 10" caffeinate -dimsu bash repro/scripts/eval_final_full.sh base lr3e5
set -e
set -o pipefail
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
SEEDS=${SEEDS:-1 2 3 4 5}
mkdir -p tmp

for prefix in "$@"; do
  for s in $SEEDS; do
    model=pacman-$prefix-s$s-988
    out=runs/jevfull_$model.jsonl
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
    python3 repro/scripts/jevbench_full.py --out $out $model
    ollama stop $model
    ollama rm $model
    rm -f $gguf
  done
done
echo "=== all done ($(date +%H:%M))"