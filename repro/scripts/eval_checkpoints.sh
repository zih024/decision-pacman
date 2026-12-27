#!/bin/bash
# Evaluate every Stage 2 baseline checkpoint on JevBench and geneval policy, on the Mac.
# For each checkpoint: merge the LoRA, convert to a Q8_0 GGUF, import into Ollama, evaluate,
# then delete the Ollama model and the GGUF so disk use stays flat.
# Results: runs/jevbench_<model>.jsonl and runs/geneval_policy_<model>.jsonl.
# Checkpoints with both result files are skipped, so the script can be restarted.
# Usage (repo root, venv active, Ollama running):
#   caffeinate -dimsu bash repro/scripts/eval_checkpoints.sh 2>&1 | tee runs/eval_checkpoints.log
set -e
set -o pipefail
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
mkdir -p tmp

for s in 1 2 3 4 5; do
  for step in 200 400 600 800 988; do
    if [ $step = 988 ]; then
      dir=runs/base_s$s/adapter
    else
      dir=runs/base_s$s/checkpoint-$step
    fi
    model=pacman-base-s$s-$step
    jev=runs/jevbench_$model.jsonl
    pol=runs/geneval_policy_$model.jsonl
    if [ -f $jev ] && [ -f $pol ]; then
      echo "=== skip $model (done)"
      continue
    fi
    echo "=== $model ($(date +%H:%M))"
    gguf=tmp/$model-q8_0.gguf
    python pt/merge_lora.py $dir tmp/merged > tmp/export.log 2>&1
    python $LLAMA/convert_hf_to_gguf.py tmp/merged --outtype q8_0 --outfile $gguf >> tmp/export.log 2>&1
    rm -rf tmp/merged
    zsh repro/scripts/import_gguf.sh $model $gguf
    python3 scripts/eval_general_decisions.py --out $jev.part $model
    python3 geneval/eval_items.py --items geneval/items/policy.jsonl --out $pol.part $model
    mv $jev.part $jev
    mv $pol.part $pol
    ollama stop $model
    ollama rm $model
    rm -f $gguf
  done
done
echo "=== all done ($(date +%H:%M))"