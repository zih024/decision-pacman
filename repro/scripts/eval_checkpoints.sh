#!/bin/bash
# Evaluate checkpoints of one Stage 2 condition on JevBench and geneval policy, on the Mac.
# For each checkpoint: merge the LoRA, convert to a Q8_0 GGUF, import into Ollama, evaluate,
# then delete the Ollama model and the GGUF so disk use stays flat.
# Reads runs/<prefix>_s<seed>/{checkpoint-<step>,adapter}; writes runs/jevbench_<model>.jsonl and
# runs/geneval_policy_<model>.jsonl with model = pacman-<prefix>-s<seed>-<step>.
# SEEDS (default "1 2 3 4 5") and STEPS (default "200 400 600 800 988") choose what to evaluate.
# Checkpoints with both result files are skipped, so the script can be restarted.
# Usage (repo root, venv active, Ollama running):
#   SEEDS="6 7 8 9 10" STEPS=988 caffeinate -dimsu bash repro/scripts/eval_checkpoints.sh PREFIX
set -e
set -o pipefail
prefix=${1:-base}
SEEDS=${SEEDS:-1 2 3 4 5}
STEPS=${STEPS:-200 400 600 800 988}
LLAMA=${LLAMA:-$HOME/code/llama.cpp}
mkdir -p tmp

for s in $SEEDS; do
  for step in $STEPS; do
    if [ $step = 988 ]; then
      dir=runs/${prefix}_s$s/adapter
    else
      dir=runs/${prefix}_s$s/checkpoint-$step
    fi
    model=pacman-$prefix-s$s-$step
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