"""JevBench with full answer distributions.

Same items, same requests and same probability mapping as scripts/eval_general_decisions.py (imported
unchanged), but each record stores the probability of every label, so calibration can be measured on all
items, not only the binary ones. The author's script is left untouched.

Usage: python3 repro/scripts/jevbench_full.py --out runs/jevfull_<model>.jsonl <model>
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from eval_general_decisions import WARMUP, load_split, post, probabilities, request_chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--splits", default="easy,original,hard")
    ap.add_argument("--max-request-chars", type=int, default=4000)
    ap.add_argument("--cache-dir", default="data/jevbench")
    ap.add_argument("--out", required=True)
    ap.add_argument("model")
    a = ap.parse_args()

    items = []
    skipped = 0
    for split in a.splits.split(","):
        for item in load_split(split, a.cache_dir):
            if request_chars(item) > a.max_request_chars:
                skipped += 1
                continue
            items.append(item)

    post(a.base_url, {"model": a.model, "keep_alive": -1, **WARMUP})
    bad_sums = 0
    with open(a.out + ".part", "w") as f:
        for item in items:
            body = {"model": a.model, "keep_alive": -1, "state": item["state"],
                    "questions": {"decision": item["question"]}}
            r, ms = post(a.base_url, body)
            p = probabilities(item, r["answers"]["decision"])
            probs = {}
            total = 0.0
            for label in item["labels"]:
                value = float(p.get(str(label), 0.0))
                probs[str(label)] = value
                total += value
            if abs(total - 1.0) > 0.02:
                bad_sums += 1
            rec = {"model": a.model, "id": item["id"], "group": item.get("group"), "split": item.get("split"),
                   "family": item["family"], "type": item["question"]["type"],
                   "expected": str(item["expected"]), "probs": probs, "raw": p}
            f.write(json.dumps(rec) + "\n")
    os.replace(a.out + ".part", a.out)
    print(f"{len(items)} items, {skipped} skipped as too long, {bad_sums} with label probabilities not summing to 1 "
          f"-> {a.out}")


if __name__ == "__main__":
    main()