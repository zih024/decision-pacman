"""Training-target transforms for the 3c label-sharpness experiment.

soft:  unchanged (the data's targets, softmax of oracle values / 50).
sharp: p_k ** (1 / tau), renormalized. For targets softmax(v / 50) this equals softmax(v / (50 * tau)),
       the same oracle with a lower temperature.
hard:  one-hot on the best option (exact ties share it evenly), mixed with a uniform distribution:
       (1 - smoothing) * one-hot + smoothing / k.
Only training rows are transformed; validation keeps the original targets so runs stay comparable.
"""
import math


def transform_target(target, mode, tau, smoothing):
    k = len(target)
    if mode == "soft":
        return list(target)
    if mode == "sharp":
        powered = []
        total = 0.0
        for p in target:
            value = p ** (1.0 / tau) if p > 0 else 0.0
            powered.append(value)
            total += value
        out = []
        for value in powered:
            out.append(value / total)
        return out
    if mode == "hard":
        best = max(target)
        winners = []
        for i in range(k):
            if target[i] >= best - 1e-12:
                winners.append(i)
        out = []
        for i in range(k):
            share = 1.0 / len(winners) if i in winners else 0.0
            out.append((1 - smoothing) * share + smoothing / k)
        return out
    raise ValueError(f"unknown target mode {mode}")


def transform_rows(rows, mode, tau, smoothing):
    """New rows with transformed targets; the input rows are not modified."""
    out = []
    for row in rows:
        new_row = dict(row)
        new_row["target"] = transform_target(row["target"], mode, tau, smoothing)
        out.append(new_row)
    return out


def mean_entropy(rows):
    """Mean entropy of the targets, in nats."""
    total = 0.0
    for row in rows:
        for p in row["target"]:
            if p > 0:
                total += -p * math.log(p)
    return total / len(rows)


def mean_top(rows):
    """Mean probability of the most likely option."""
    total = 0.0
    for row in rows:
        total += max(row["target"])
    return total / len(rows)