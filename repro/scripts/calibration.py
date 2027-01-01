"""Calibration of Stage 2 final checkpoints: proper scores, ECE, and a cross-validated Platt-scaling check.

For each condition (mean and sd over its final checkpoints):
  - geneval policy: ECE (10 bins on the confidence of the predicted label), Brier score and NLL of P(yes);
  - JevBench: NLL of the correct answer over all items (only p_correct is stored for multi-option items),
    and ECE and Brier on the binary (noul) items;
  - geneval policy after Platt scaling, p' = sigmoid(a * logit(p) + b), fit on even-numbered pairs and
    scored on odd-numbered pairs and the reverse, so no pair is in both the fit and the test. If the score
    recovers, the model kept the information and only its probability scale and bias moved.
Step 0 (the untrained base model) is reported as its own row.

Usage: python3 repro/scripts/calibration.py
"""
import json
import math

BASE_JEV = "runs/jevbench_qwen35-0_8b-base.jsonl"
BASE_POL = "runs/geneval_policy_qwen35-0.8b-base.jsonl"
CONDITIONS = [
    ("baseline", "base", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ("lr3e5", "lr3e5", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ("klb01", "klb01", [1, 2, 3, 4, 5]),
    ("klb1", "klb1", [1, 2, 3, 4, 5]),
    ("rpl1", "rpl1", [1, 2, 3, 4, 5]),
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


def yes_probability(record):
    """P(yes) of a binary record, from p_correct and the expected label."""
    if record["expected"] == "yes":
        return record["p_correct"]
    return 1 - record["p_correct"]


def binary_scores(points):
    """points: list of (P(yes), label 0/1). Returns (ECE, Brier, NLL)."""
    brier = 0.0
    nll = 0.0
    bins = []
    for _ in range(10):
        bins.append([])
    for p, y in points:
        brier += (p - y) ** 2
        if y == 1:
            nll += -math.log(max(p, EPS))
        else:
            nll += -math.log(max(1 - p, EPS))
        confidence = max(p, 1 - p)
        correct = (p >= 0.5) == (y == 1)
        bins[min(9, int(confidence * 10))].append((confidence, correct))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        mean_conf = 0.0
        hits = 0
        for confidence, correct in b:
            mean_conf += confidence
            if correct:
                hits += 1
        ece += len(b) / len(points) * abs(mean_conf / len(b) - hits / len(b))
    n = len(points)
    return ece, brier / n, nll / n


def fit_platt(data):
    """Logistic regression of the label on the logit, by Newton's method. data: (logit, label)."""
    a = 1.0
    b = 0.0
    for _ in range(100):
        ga = 0.0
        gb = 0.0
        haa = 1e-6
        hab = 0.0
        hbb = 1e-6
        for z, y in data:
            p = 1 / (1 + math.exp(-(a * z + b)))
            r = p - y
            w = p * (1 - p)
            ga += r * z
            gb += r
            haa += w * z * z
            hab += w * z
            hbb += w
        det = haa * hbb - hab * hab
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b


def platt_cv(records):
    """Two-fold Platt scaling split by pair parity. Returns (Brier, NLL, mean slope) on held-out pairs."""
    folds = [[], []]
    for r in records:
        p = min(max(yes_probability(r), 1e-6), 1 - 1e-6)
        z = math.log(p / (1 - p))
        y = 1 if r["expected"] == "yes" else 0
        pair = int(r["group"].split("-")[-1])
        folds[pair % 2].append((z, y))
    brier = 0.0
    nll = 0.0
    slope = 0.0
    for train, test in [(folds[0], folds[1]), (folds[1], folds[0])]:
        a, b = fit_platt(train)
        slope += a / 2
        points = []
        for z, y in test:
            points.append((1 / (1 + math.exp(-(a * z + b))), y))
        _, test_brier, test_nll = binary_scores(points)
        brier += test_brier / 2
        nll += test_nll / 2
    return brier, nll, slope


def model_metrics(jev_path, pol_path):
    metrics = {}
    policy = read_jsonl(pol_path)
    points = []
    for r in policy:
        points.append((yes_probability(r), 1 if r["expected"] == "yes" else 0))
    metrics["pol_ece"], metrics["pol_brier"], metrics["pol_nll"] = binary_scores(points)
    metrics["platt_brier"], metrics["platt_nll"], metrics["platt_slope"] = platt_cv(policy)

    jev = read_jsonl(jev_path)
    nll = 0.0
    binary = []
    for r in jev:
        nll += -math.log(max(r["p_correct"], EPS))
        if r.get("type") == "noul":
            binary.append((yes_probability(r), 1 if r["expected"] == "yes" else 0))
    metrics["jev_nll"] = nll / len(jev)
    metrics["jev_bin_ece"], metrics["jev_bin_brier"], _ = binary_scores(binary)
    return metrics


def mean_sd(values):
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    total = 0.0
    for v in values:
        total += (v - m) ** 2
    return m, math.sqrt(total / (len(values) - 1))


def print_table(title, keys, groups):
    print(title)
    header = f"{'condition':12s} {'n':>2s}"
    for k in keys:
        header += f" {k:>15s}"
    print(header)
    for name, rows in groups:
        line = f"{name:12s} {len(rows):2d}"
        for k in keys:
            values = []
            for row in rows:
                values.append(row[k])
            m, sd = mean_sd(values)
            line += f"  {m:6.3f} ({sd:.3f})"
        print(line)
    print()


def main():
    groups = [("base model", [model_metrics(BASE_JEV, BASE_POL)])]
    for name, prefix, seeds in CONDITIONS:
        rows = []
        for s in seeds:
            model = f"pacman-{prefix}-s{s}-988"
            rows.append(model_metrics(f"runs/jevbench_{model}.jsonl", f"runs/geneval_policy_{model}.jsonl"))
        groups.append((name, rows))
    print_table("Raw calibration (lower is better)",
                ["pol_ece", "pol_brier", "pol_nll", "jev_nll", "jev_bin_ece", "jev_bin_brier"], groups)
    print_table("geneval policy after 2-fold Platt scaling (held-out pairs)",
                ["pol_brier", "platt_brier", "pol_nll", "platt_nll", "platt_slope"], groups)


if __name__ == "__main__":
    main()