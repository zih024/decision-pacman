"""Calibration on all JevBench items from full answer distributions (runs/jevfull_*.jsonl).

1. Check: each model's new probability of the expected label must match p_correct in its earlier
   runs/jevbench_<model>.jsonl (same model, same Ollama version, lockstep scoring is deterministic).
2. Raw metrics per model: accuracy (argmax), NLL, multi-class Brier (sum over labels), top-label ECE (10 bins).
3. Temperature scaling, p_k proportional to p_k ** (1 / T), fit by NLL on half of the JevBench groups and
   scored on the other half, then the reverse. Paraphrase pairs share a group, so no pair is split across
   the fit and the test. A single temperature cannot remove a bias toward one label, only rescale.
Reported as mean (sd) across the final checkpoints of each condition.

Usage: python3 repro/scripts/calibration_jev.py
"""
import json
import math
import os

BASE_MODEL = "qwen35-0.8b-base"
BASE_OLD = "runs/jevbench_qwen35-0_8b-base.jsonl"
CONDITIONS = [
    ("baseline", "base", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ("lr3e5", "lr3e5", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ("rpl10", "rpl10", [1, 2, 3, 4, 5]),
]
EPS = 1e-12


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_against_old(new_rows, old_path):
    """Largest absolute difference between the new P(expected) and the old p_correct, by item id."""
    if not os.path.exists(old_path):
        return None
    old = {}
    for r in read_jsonl(old_path):
        old[r["id"]] = r["p_correct"]
    worst = 0.0
    for r in new_rows:
        if r["id"] in old:
            worst = max(worst, abs(r["probs"][r["expected"]] - old[r["id"]]))
    return worst


def tempered(probs, temperature):
    """Rescale a label distribution by a temperature and renormalize."""
    logs = {}
    top = -1e30
    for label, p in probs.items():
        v = math.log(max(p, EPS)) / temperature
        logs[label] = v
        top = max(top, v)
    total = 0.0
    for label in logs:
        total += math.exp(logs[label] - top)
    out = {}
    for label in logs:
        out[label] = math.exp(logs[label] - top) / total
    return out


def scores(rows, temperature=1.0):
    """(accuracy, NLL, Brier, ECE) of the rows' distributions at a temperature."""
    n = len(rows)
    correct = 0
    nll = 0.0
    brier = 0.0
    bins = []
    for _ in range(10):
        bins.append([])
    for r in rows:
        probs = r["probs"] if temperature == 1.0 else tempered(r["probs"], temperature)
        best = None
        for label in sorted(probs):
            if best is None or probs[label] > probs[best]:
                best = label
        hit = best == r["expected"]
        if hit:
            correct += 1
        nll += -math.log(max(probs[r["expected"]], EPS))
        for label, p in probs.items():
            target = 1.0 if label == r["expected"] else 0.0
            brier += (p - target) ** 2
        confidence = probs[best]
        bins[min(9, int(confidence * 10))].append((confidence, hit))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        mean_conf = 0.0
        hits = 0
        for confidence, hit in b:
            mean_conf += confidence
            if hit:
                hits += 1
        ece += len(b) / n * abs(mean_conf / len(b) - hits / len(b))
    return correct / n, nll / n, brier / n, ece


def fit_temperature(rows):
    """Grid search of the temperature that minimizes NLL on the rows."""
    best_t = 1.0
    best_nll = None
    for i in range(401):
        t = math.exp(math.log(0.05) + i * (math.log(20.0) - math.log(0.05)) / 400)
        _, nll, _, _ = scores(rows, t)
        if best_nll is None or nll < best_nll:
            best_nll = nll
            best_t = t
    return best_t


def split_by_group(rows):
    groups = []
    for r in rows:
        key = r["group"] if r["group"] else r["id"]
        if key not in groups:
            groups.append(key)
    groups.sort()
    fold_of = {}
    for i in range(len(groups)):
        fold_of[groups[i]] = i % 2
    folds = [[], []]
    for r in rows:
        key = r["group"] if r["group"] else r["id"]
        folds[fold_of[key]].append(r)
    return folds


def temperature_cv(rows):
    """Held-out (NLL, Brier, ECE) after temperature scaling, and the mean fitted temperature."""
    folds = split_by_group(rows)
    nll = 0.0
    brier = 0.0
    ece = 0.0
    temp = 0.0
    for train, test in [(folds[0], folds[1]), (folds[1], folds[0])]:
        t = fit_temperature(train)
        _, test_nll, test_brier, test_ece = scores(test, t)
        weight = len(test) / len(rows)
        nll += weight * test_nll
        brier += weight * test_brier
        ece += weight * test_ece
        temp += t / 2
    return nll, brier, ece, temp


def model_metrics(model, old_path):
    rows = read_jsonl(f"runs/jevfull_{model}.jsonl")
    m = {}
    m["check"] = check_against_old(rows, old_path)
    m["acc"], m["nll"], m["brier"], m["ece"] = scores(rows)
    m["ts_nll"], m["ts_brier"], m["ts_ece"], m["temp"] = temperature_cv(rows)
    return m


def mean_sd(values):
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    total = 0.0
    for v in values:
        total += (v - m) ** 2
    return m, math.sqrt(total / (len(values) - 1))


def main():
    groups = [("base model", [model_metrics(BASE_MODEL, BASE_OLD)])]
    for name, prefix, seeds in CONDITIONS:
        rows = []
        for s in seeds:
            model = f"pacman-{prefix}-s{s}-988"
            rows.append(model_metrics(model, f"runs/jevbench_{model}.jsonl"))
        groups.append((name, rows))

    print("Check: largest |new P(expected) - old p_correct| per condition (should be about 0)")
    for name, rows in groups:
        worst = 0.0
        for r in rows:
            if r["check"] is not None:
                worst = max(worst, r["check"])
        print(f"  {name:12s} {worst:.2e}")
    print()

    keys = ["acc", "nll", "ts_nll", "brier", "ts_brier", "ece", "ts_ece", "temp"]
    header = f"{'condition':12s} {'n':>2s}"
    for k in keys:
        header += f" {k:>15s}"
    print("JevBench, all items: raw and after held-out temperature scaling (ts_)")
    print(header)
    for name, rows in groups:
        line = f"{name:12s} {len(rows):2d}"
        for k in keys:
            values = []
            for r in rows:
                values.append(r[k])
            m, sd = mean_sd(values)
            line += f"  {m:6.3f} ({sd:.3f})"
        print(line)


if __name__ == "__main__":
    main()