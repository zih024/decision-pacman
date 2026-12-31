"""Download databricks-dolly-15k and write it as replay conversations for self-distillation.

databricks-dolly-15k is licensed CC BY-SA 3.0 (Copyright 2023 Databricks, Inc.; parts from Wikipedia).
The output lives under data/, which is gitignored, so the data itself is never committed here.

Output: data/replay_dolly/train.jsonl, one {"messages": [user, assistant], "category": ...} per line,
shuffled with a fixed seed. Prints the row count, categories and the sha256 of the file.
Usage: python repro/scripts/prepare_dolly.py
"""
import collections
import hashlib
import json
import os
import random

from huggingface_hub import hf_hub_download


def main():
    path = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")
    rows = []
    skipped = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            instruction = r["instruction"].strip()
            context = r.get("context", "").strip()
            response = r["response"].strip()
            if not instruction or not response:
                skipped += 1
                continue
            user = instruction
            if context:
                user = instruction + "\n\n" + context
            rows.append({
                "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": response}],
                "category": r["category"],
            })
    random.Random(0).shuffle(rows)

    os.makedirs("data/replay_dolly", exist_ok=True)
    out = "data/replay_dolly/train.jsonl"
    text = ""
    for r in rows:
        text += json.dumps(r, sort_keys=True) + "\n"
    with open(out, "w") as f:
        f.write(text)

    counts = collections.Counter()
    for r in rows:
        counts[r["category"]] += 1
    print(f"wrote {len(rows)} conversations to {out} ({skipped} skipped: empty instruction or response)")
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    for name in sorted(counts):
        print(f"  {name:24s} {counts[name]}")


if __name__ == "__main__":
    main()