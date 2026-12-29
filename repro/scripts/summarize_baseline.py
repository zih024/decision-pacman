"""Summarize one Stage 2 condition: task accuracy and general ability at checkpoints of every seed.

Step 0 is the untrained base model (shared by all seeds). For each (seed, step) it prints the val
accuracy from the training log, JevBench accuracy (all items and the original tier), JevBench
p_correct, and geneval policy accuracy, yes rate, pair rank and margin. Then mean and sd across seeds.

Reads runs/<prefix>_s<seed>/log.jsonl and the results of models pacman-<prefix>-s<seed>-<step>.
Usage: python3 repro/scripts/summarize_baseline.py [--prefix base] [--seeds 1 2 3 4 5]
           [--steps 0 200 400 600 800 988] [--csv out.csv]
"""
import argparse
import collections
import json
import math

BASE_JEV = "runs/jevbench_qwen35-0_8b-base.jsonl"
BASE_POL = "runs/geneval_policy_qwen35-0.8b-base.jsonl"
COLUMNS = ["val", "jev", "jev_orig", "jev_pcorr", "pol", "yes_rate", "pair_rank", "margin"]


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def jevbench_metrics(path):
    recs = read_jsonl(path)
    correct = 0
    p_corr = 0.0
    orig_n = 0
    orig_correct = 0
    for r in recs:
        correct += r["correct"]
        p_corr += r["p_correct"]
        if r.get("split") == "original":
            orig_n += 1
            orig_correct += r["correct"]
    return {"jev": correct / len(recs), "jev_orig": orig_correct / orig_n, "jev_pcorr": p_corr / len(recs)}


def policy_metrics(path):
    recs = read_jsonl(path)
    correct = 0
    n_yes = 0
    groups = collections.defaultdict(dict)
    for r in recs:
        correct += r["correct"]
        if r["predicted"] == "yes":
            n_yes += 1
        if r["expected"] == "yes":
            groups[r["group"]]["yes"] = r["p_correct"]
        else:
            groups[r["group"]]["no"] = 1 - r["p_correct"]
    ranked = 0.0
    margin = 0.0
    for name, p_yes in groups.items():
        margin += p_yes["yes"] - p_yes["no"]
        if p_yes["yes"] > p_yes["no"]:
            ranked += 1
        elif p_yes["yes"] == p_yes["no"]:
            ranked += 0.5
    return {"pol": correct / len(recs), "yes_rate": n_yes / len(recs),
            "pair_rank": ranked / len(groups), "margin": margin / len(groups)}


def val_acc(prefix, seed):
    accs = {}
    for row in read_jsonl(f"runs/{prefix}_s{seed}/log.jsonl"):
        accs[row["step"]] = row["acc"]
    return accs


def mean_sd(values):
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    var = 0.0
    for v in values:
        var += (v - m) ** 2
    return m, math.sqrt(var / (len(values) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="base", help="condition name: runs/<prefix>_s<seed>")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 200, 400, 600, 800, 988])
    ap.add_argument("--csv", help="also write one row per (seed, step)")
    a = ap.parse_args()

    base = {}
    base.update(jevbench_metrics(BASE_JEV))
    base.update(policy_metrics(BASE_POL))

    rows = []
    for seed in a.seeds:
        accs = val_acc(a.prefix, seed)
        for step in a.steps:
            row = {"seed": seed, "step": step, "val": accs[step]}
            if step == 0:
                row.update(base)
            else:
                model = f"pacman-{a.prefix}-s{seed}-{step}"
                row.update(jevbench_metrics(f"runs/jevbench_{model}.jsonl"))
                row.update(policy_metrics(f"runs/geneval_policy_{model}.jsonl"))
            rows.append(row)

    print(f"condition: {a.prefix}")
    header = f"{'seed':>4s} {'step':>4s}"
    for c in COLUMNS:
        header += f" {c:>9s}"
    print(header)
    for row in rows:
        line = f"{row['seed']:4d} {row['step']:4d}"
        for c in COLUMNS:
            line += f" {row[c]:9.3f}"
        print(line)

    for label in ["mean", "sd"]:
        print()
        print(f"{label} across seeds")
        print(f"{'':>4s} {'step':>4s}" + header[9:])
        for step in a.steps:
            line = f"{label:>4s} {step:4d}"
            for c in COLUMNS:
                values = []
                for row in rows:
                    if row["step"] == step:
                        values.append(row[c])
                m, sd = mean_sd(values)
                if label == "mean":
                    line += f" {m:9.3f}"
                else:
                    line += f" {sd:9.3f}"
            print(line)

    if a.csv:
        with open(a.csv, "w") as f:
            f.write("seed,step," + ",".join(COLUMNS) + "\n")
            for row in rows:
                parts = [str(row["seed"]), str(row["step"])]
                for c in COLUMNS:
                    parts.append(f"{row[c]:.4f}")
                f.write(",".join(parts) + "\n")


if __name__ == "__main__":
    main()