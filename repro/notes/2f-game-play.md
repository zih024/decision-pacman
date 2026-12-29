# 2f: Does the lower learning rate cost game play?

Pre-registered in #33. lr3e5 (peak lr 3e-5) kept general ability at equal val acc in 2e; this checks
lockstep game play, and extends both conditions from 5 to 10 trained models.

## Setup

- Models: final checkpoints (step 988) of base and lr3e5, training seeds 1-10 (seeds 6-10 trained in
  this step with repro/scripts/stage2_more_seeds.sh, same settings as 2d and 2e).
- Game play: lockstep, game seeds 100-119, 300 s cap, Ollama 0.40.3 on the MacBook Air
  (repro/scripts/lockstep_final.sh). 20 games per model, 200 per condition, paired by game seed.
- Comparison: repro/scripts/lockstep_compare.py. The 95% interval comes from a two-level bootstrap
  that resamples game seeds (shared) and models within each condition.
- General ability of seeds 6-10: JevBench and geneval policy on the final checkpoint only.
- Cost: about $2.8 of RTX 4090 time for seeds 6-10; evaluation on the Mac.

## Game play

| | base | lr3e5 |
| --- | --- | --- |
| mean pellets (200 games) | 317.9 | 303.1 |
| model sd | 64.5 | 18.4 |
| cleared level 1 | 92/200 | 80/200 |
| ghosts eaten per game | 6.15 | 5.11 |

lr3e5 minus base, by stage of data collection:

| models x games per condition | difference | 95% CI |
| --- | --- | --- |
| 5 x 10 (seeds 100-109) | -24.8 | [-103.9, +55.8] |
| 5 x 20 (seeds 100-119) | -41.7 | [-102.9, +19.7] |
| 10 x 20 | -14.8 | [-65.7, +35.9] |

Per-model results: repro/results/2f_lockstep_compare.txt.

## General ability with 10 seeds (final checkpoint)

| | base | lr3e5 |
| --- | --- | --- |
| val acc | 0.515 (0.021) | 0.520 (0.005) |
| JevBench | 0.531 (0.086) | 0.647 (0.018) |
| JevBench original | 0.468 (0.083) | 0.646 (0.034) |
| policy pair rank | 0.711 (0.141) | 0.893 (0.018) |

Per-seed data: repro/results/base_10seeds_final.csv, repro/results/lr3e5_10seeds_final.csv.
JevBench and pair rank separate the conditions completely, 10 vs 10 (lowest lr3e5 JevBench 0.613,
highest base 0.608; permutation p = 2/184756). The JevBench difference, +0.116, now exceeds the 0.1
threshold set in 2e for 5 vs 5.

## Decision rule outcome

Not met. The lower bound (-65.7) is below -50 and the interval contains 0, so by the rule in #33 the
game-play question is unresolved. Adding 10 games per model (the pre-registered follow-up) barely
moved the lower bound, because most of the uncertainty comes from differences between trained models,
not between games; the rule picked the wrong remedy. Adding 5 models per condition narrowed the
interval from about +-61 to +-51.

## Findings

1. Any game-play cost of lr3e5 is at most moderate: the point estimate is -14.8 pellets (-5%), and the
   interval allows anything from a 66-pellet loss to a 36-pellet gain. lr3e5 clears level 1 slightly
   less often and eats fewer ghosts, consistent with learning less of the oracle's ghost-chasing.
2. The high learning rate occasionally ruins a run: base seed 9 reached val acc 0.458 (others
   0.510-0.537), JevBench 0.340, 179 pellets per game and no level clears in 20 games. No lr3e5 run
   failed (val acc 0.510-0.528, 263-325 pellets per game). Seed 9 is kept in every number above; it
   was not excluded after seeing the results.
3. lr3e5 is far more reliable across runs: model sd 18.4 vs 64.5 pellets, JevBench sd 0.018 vs 0.086.

## Decision

lr3e5 becomes the baseline for the rest of Stage 2. This is a judgment, not the outcome of the
pre-registered rule: general ability and run-to-run reliability favor lr3e5 decisively, and the game
difference is bounded at a moderate size. Game play stays an open question, tracked by comparing
every later condition against lr3e5 in lockstep.

## Lesson for later pre-registration

Equivalence rules need a power calculation that includes model-to-model variance. With a model sd of
about 20-65 pellets, a +-50 margin needs well over 10 models per condition.