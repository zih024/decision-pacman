"""The student's calibration on its own task, from training/score_ollama.py outputs.

For each model, over 1000 game validation states, with the oracle's best option as the correct answer:
accuracy, mean probability of the student's top choice (its confidence), NLL and Brier of the best option,
and the temperature that minimizes NLL, fit on states from even game seeds and scored on odd ones and the
reverse. Confidence well below accuracy, or a fitted T well below 1, means the student is underconfident
on the task itself. For comparison it also prints the mean top probability of the oracle's soft targets
on the same states.

Usage: python3 repro/scripts/game_calibration.py runs/gamescore_pacman-lr3e5-s1-988.json [...]
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from score_ollama import load_states

EPS = 1e-12


def tempered(probs, temperature):
    logs = {}
    top = -1e30
    for k, p in probs.items():
        v = math.log(max(p, EPS)) / temperature
        logs[k] = v
        top = max(top, v)
    total = 0.0
    for k in logs:
        total += math.exp(logs[k] - top)
    out = {}
    for k in logs:
        out[k] = math.exp(logs[k] - top) / total
    return out


def scores(details, temperature=1.0):
    n = len(details)
    hits = 0
    confidence = 0.0
    nll = 0.0
    brier = 0.0
    for d in details:
        probs = d["probabilities"] if temperature == 1.0 else tempered(d["probabilities"], temperature)
        choice = None
        for k in sorted(probs):
            if choice is None or probs[k] > probs[choice]:
                choice = k
        if choice == d["best"]:
            hits += 1
        confidence += probs[choice]
        nll += -math.log(max(probs.get(d["best"], 0.0), EPS))
        for k, p in probs.items():
            target = 1.0 if k == d["best"] else 0.0
            brier += (p - target) ** 2
    return hits / n, confidence / n, nll / n, brier / n


def fit_temperature(details):
    best_t = 1.0
    best_nll = None
    for i in range(401):
        t = math.exp(math.log(0.05) + i * (math.log(20.0) - math.log(0.05)) / 400)
        _, _, nll, _ = scores(details, t)
        if best_nll is None or nll < best_nll:
            best_nll = nll
            best_t = t
    return best_t


def main():
    states = load_states("data/v1/val", 50.0)
    target_top = {}
    for r in states:
        target_top[(r["seed"], r["tick"])] = max(r["target"])

    print(f"{'model':28s} {'acc':>6s} {'conf':>6s} {'nll':>6s} {'brier':>6s} {'T':>6s} {'ts_nll':>7s} {'target_top':>10s}")
    for path in sys.argv[1:]:
        data = json.load(open(path))
        details = data["details"]
        acc, conf, nll, brier = scores(details)
        folds = [[], []]
        for d in details:
            folds[d["seed"] % 2].append(d)
        ts_nll = 0.0
        temp = 0.0
        for train, test in [(folds[0], folds[1]), (folds[1], folds[0])]:
            t = fit_temperature(train)
            _, _, test_nll, _ = scores(test, t)
            ts_nll += test_nll * len(test) / len(details)
            temp += t / 2
        tops = []
        for d in details:
            key = (d["seed"], d["tick"])
            if key in target_top:
                tops.append(target_top[key])
        mean_target_top = sum(tops) / len(tops) if tops else float("nan")
        print(f"{data['report']['model']:28s} {acc:6.3f} {conf:6.3f} {nll:6.3f} {brier:6.3f} {temp:6.2f} "
              f"{ts_nll:7.3f} {mean_target_top:10.3f}")


if __name__ == "__main__":
    main()