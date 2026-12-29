"""Compare lockstep game play of two Stage 2 conditions over the same game seeds.

Reads every runs/*_pacman-<condition>-s<seed>-988_features_lockstep_*/summary.json, keeps the games
whose seed is in --games, and reports per-model and per-condition pellets, level-1 clears and ghosts
eaten. The difference of condition means (second minus first) gets a 95% interval from a two-level
bootstrap that resamples game seeds (shared by both conditions) and models within each condition.

Usage: python3 repro/scripts/lockstep_compare.py --conditions base lr3e5 --seeds 1 2 3 4 5 6 7 8 9 10 \
           --games 100 119
"""
import argparse
import glob
import json
import random


def mean(values):
    return sum(values) / len(values)


def sd(values):
    m = mean(values)
    total = 0.0
    for v in values:
        total += (v - m) ** 2
    return (total / (len(values) - 1)) ** 0.5


def load(condition, model_seeds, game_seeds):
    """{model: {game seed: game record}} for one condition; asserts every game is present."""
    models = {}
    for s in model_seeds:
        model = f"pacman-{condition}-s{s}-988"
        games = {}
        for d in sorted(glob.glob(f"runs/*_{model}_features_lockstep_*")):
            summary = json.load(open(d + "/summary.json"))
            if summary["overall"]["policy"] != model:
                continue
            for g in summary["games"]:
                if g["seed"] in game_seeds:
                    games[g["seed"]] = g
        missing = []
        for k in game_seeds:
            if k not in games:
                missing.append(k)
        assert not missing, f"{model} is missing game seeds {missing}"
        models[model] = games
    return models


def condition_mean(models, model_names, game_seeds, field):
    values = []
    for m in model_names:
        for k in game_seeds:
            values.append(models[m][k][field])
    return mean(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs=2, default=["base", "lr3e5"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="training seeds of the models")
    ap.add_argument("--games", type=int, nargs=2, default=[100, 119], help="first and last game seed")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    game_seeds = list(range(a.games[0], a.games[1] + 1))

    data = {}
    for c in a.conditions:
        data[c] = load(c, a.seeds, game_seeds)

    for c in a.conditions:
        print(f"== {c}")
        model_means = []
        all_pellets = []
        clears = 0
        ghosts = []
        for m in sorted(data[c], key=lambda name: int(name.split("-s")[-1].split("-")[0])):
            pellets = []
            model_clears = 0
            for k in game_seeds:
                g = data[c][m][k]
                pellets.append(g["pellets"])
                all_pellets.append(g["pellets"])
                ghosts.append(g["ghostsEaten"])
                if g["level"] >= 2:
                    model_clears += 1
            clears += model_clears
            model_means.append(mean(pellets))
            print(f"  {m:24s} pellets {mean(pellets):6.1f}  cleared level 1 {model_clears}/{len(game_seeds)}")
        n_games = len(all_pellets)
        print(f"  mean pellets {mean(all_pellets):.1f}  game sd {sd(all_pellets):.1f}  model sd {sd(model_means):.1f}  "
              f"cleared level 1 {clears}/{n_games}  ghosts eaten {mean(ghosts):.2f}")

    first, second = a.conditions
    names = {}
    for c in a.conditions:
        names[c] = sorted(data[c])
    diff = condition_mean(data[second], names[second], game_seeds, "pellets") - \
        condition_mean(data[first], names[first], game_seeds, "pellets")

    rng = random.Random(0)
    diffs = []
    for _ in range(a.boot):
        ks = []
        for _ in game_seeds:
            ks.append(rng.choice(game_seeds))
        means = {}
        for c in a.conditions:
            ms = []
            for _ in names[c]:
                ms.append(rng.choice(names[c]))
            means[c] = condition_mean(data[c], ms, ks, "pellets")
        diffs.append(means[second] - means[first])
    diffs.sort()
    lo = diffs[int(0.025 * a.boot)]
    hi = diffs[int(0.975 * a.boot) - 1]
    print()
    print(f"{second} - {first}: {diff:+.1f} pellets, 95% CI [{lo:+.1f}, {hi:+.1f}] "
          f"({len(a.seeds)} models x {len(game_seeds)} games per condition)")


if __name__ == "__main__":
    main()