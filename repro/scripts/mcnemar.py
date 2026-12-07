#!/usr/bin/env python3
"""Paired McNemar test between two JevBench runs (eval_general_decisions.py --out files).

Usage: python3 repro/scripts/mcnemar.py BASELINE.jsonl OTHER.jsonl [OTHER2.jsonl ...]
Counts items where exactly one of the two models is correct and runs an exact
two-sided binomial test on those discordant items, overall and per split.
"""
import json
import sys
from math import comb


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = 0
    for i in range(k + 1):
        tail += comb(n, i)
    return min(1.0, 2 * tail / 2 ** n)


def compare(base, other, split=None):
    base_only = 0
    other_only = 0
    n = 0
    base_correct = 0
    other_correct = 0
    for item_id in base:
        if item_id not in other:
            continue
        rb = base[item_id]
        ro = other[item_id]
        if split is not None and rb["split"] != split:
            continue
        n += 1
        if rb["correct"]:
            base_correct += 1
        if ro["correct"]:
            other_correct += 1
        if rb["correct"] and not ro["correct"]:
            base_only += 1
        if ro["correct"] and not rb["correct"]:
            other_only += 1
    return n, base_correct, other_correct, base_only, other_only


base_path = sys.argv[1]
base = load(base_path)
for other_path in sys.argv[2:]:
    other = load(other_path)
    print(f"== {base_path} vs {other_path}")
    for split in [None, "easy", "original", "hard"]:
        n, bc, oc, b, c = compare(base, other, split)
        label = split if split else "all"
        print(f"  {label:9s} n={n:3d}  base {bc / n:.2f}  other {oc / n:.2f}  "
              f"base-only correct {b:3d}  other-only correct {c:3d}  p={exact_p(b, c):.4f}")
