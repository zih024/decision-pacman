"""Checks for the target transforms (pt/targets.py); no model needed.

  a. sharp with tau 0.5 turns softmax(v / 50) into exactly softmax(v / 25);
  b. hard splits the best option's mass across exact ties and adds label smoothing;
  c. every transformed training target keeps its length and sums to 1;
  d. statistics of the training targets under each mode (mean entropy, mean top probability).

Usage: python3 pt/check_targets.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_rows
from targets import mean_entropy, mean_top, transform_rows, transform_target


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def softmax(values, temperature):
    top = max(values)
    exps = []
    for v in values:
        exps.append(math.exp((v - top) / temperature))
    total = sum(exps)
    out = []
    for e in exps:
        out.append(e / total)
    return out


def main():
    results = []

    values = [10.0, 0.0, -5.0, -30.0]
    sharp = transform_target(softmax(values, 50.0), "sharp", 0.5, 0.0)
    expected = softmax(values, 25.0)
    worst = 0.0
    for i in range(len(values)):
        worst = max(worst, abs(sharp[i] - expected[i]))
    results.append(check("a. sharp = softmax(v / 25)", worst < 1e-9, f"largest difference {worst:.1e}"))

    hard = transform_target([0.4, 0.4, 0.2], "hard", 0.5, 0.1)
    want = [0.45 + 0.1 / 3, 0.45 + 0.1 / 3, 0.1 / 3]
    worst = 0.0
    for i in range(3):
        worst = max(worst, abs(hard[i] - want[i]))
    results.append(check("b. hard with a tie", worst < 1e-12, f"{[round(x, 4) for x in hard]}"))

    rows = load_rows("data/sft_v1/train.jsonl")
    bad = 0
    for mode in ["sharp", "hard"]:
        new_rows = transform_rows(rows, mode, 0.5, 0.1)
        for old, new in zip(rows, new_rows):
            if len(new["target"]) != len(old["target"]) or abs(sum(new["target"]) - 1.0) > 1e-9:
                bad += 1
    results.append(check("c. lengths kept, targets sum to 1", bad == 0, f"{bad} bad rows out of {2 * len(rows)}"))

    print(f"d. training targets ({len(rows)} rows):")
    for mode in ["soft", "sharp", "hard"]:
        new_rows = transform_rows(rows, mode, 0.5, 0.1)
        print(f"     {mode:5s}  mean entropy {mean_entropy(new_rows):.3f} nats  mean top probability {mean_top(new_rows):.3f}")

    passed = 0
    for r in results:
        if r:
            passed += 1
    print(f"{passed}/{len(results)} checks passed")


if __name__ == "__main__":
    main()