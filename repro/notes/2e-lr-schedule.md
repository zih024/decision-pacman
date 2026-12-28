# 2e: Learning-rate schedule and forgetting

Question: is the early forgetting shock of the baseline (2d) caused by the learning-rate schedule?

## Setup

- pt/train.py, data/sft_v1, 1 epoch, batch 32 (micro-batch 8), seeds (s, s) for s = 1..5, adapter
  every 200 steps (repro/scripts/stage2_lr.sh). One RTX 4090 pod.
- lr3e5: peak learning rate 3e-5 instead of 1e-4; warmup 3% (29 steps) as in the baseline.
- warm30: warmup over 30% of steps (296) instead of 3%; peak 1e-4. With the multiplied cosine the
  learning rate at the end of warmup is about 0.9e-4.
- Evaluation as in 2d (repro/scripts/eval_checkpoints.sh), on the Mac with Ollama 0.40.3.
  Per-point data: repro/results/lr3e5_5seeds.csv, repro/results/warm30_5seeds.csv,
  repro/results/baseline_5seeds.csv.
- Pre-registered decision rule in the 2e issue.
- Cost: about $3.4 of RTX 4090 time, including about 50 minutes idle after training finished.

## Results

Final checkpoint (step 988), mean (sd) across 5 seeds:

| condition | val acc | JevBench | JevBench original | policy pair rank | margin |
| --- | --- | --- | --- | --- | --- |
| base model | 0.296 | 0.660 | 0.681 | 0.935 | 0.154 |
| baseline (lr 1e-4, warmup 3%) | 0.522 (0.010) | 0.559 (0.064) | 0.497 (0.069) | 0.759 (0.110) | 0.013 |
| lr3e5 | 0.519 (0.006) | 0.646 (0.022) | 0.639 (0.031) | 0.884 (0.017) | 0.069 |
| warm30 | 0.525 (0.005) | 0.578 (0.031) | 0.536 (0.076) | 0.840 (0.046) | 0.028 |

Mean JevBench by step:

| step | 0 | 200 | 400 | 600 | 800 | 988 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.660 | 0.480 | 0.467 | 0.528 | 0.546 | 0.559 |
| lr3e5 | 0.660 | 0.641 | 0.629 | 0.642 | 0.641 | 0.646 |
| warm30 | 0.660 | 0.604 | 0.535 | 0.568 | 0.580 | 0.578 |

Final JevBench by seed: baseline 0.603, 0.541, 0.454, 0.608, 0.588; lr3e5 0.665, 0.634, 0.613,
0.655, 0.665; warm30 0.593, 0.557, 0.536, 0.608, 0.598.

## Decision rule outcome

- lr3e5, hypothesis criterion: met. Margin at step 200 is 0.071 (above 0.05); JevBench at step 400 is
  0.629, 0.162 above the baseline's 0.467.
- lr3e5, real-improvement criterion: not met. Final JevBench is 0.087 above baseline, short of the
  pre-registered 0.1; val acc 0.519 meets the 0.51 floor. The threshold assumed a seed sd of 0.06;
  lr3e5's sd is 0.022, and the lowest lr3e5 seed (0.613) beats the highest baseline seed (0.608).
  Complete 5-vs-5 separation has permutation p = 2/252 = 0.008. Pair rank also separates completely.
  We report the gain as statistically clear but below the threshold we set.
- warm30: hypothesis criterion not met (JevBench at step 400 only 0.068 above baseline); final
  JevBench +0.019, interleaved with baseline.

## Findings

1. Forgetting follows the learning-rate peak, not the start of training. warm30 holds JevBench at
   0.604 at step 200, while the learning rate is still ramping, then drops to 0.535 at step 400,
   just after reaching its peak at step 296. The shock is delayed, not avoided.
2. A 3x lower peak learning rate keeps most general ability at no measured task cost: val acc 0.519
   vs 0.522 (interleaved), JevBench 0.646 vs 0.559, original tier 0.639 vs 0.497 (base 0.681),
   pair rank 0.884 vs 0.759 (base 0.935).
3. The lower learning rate also learns the task faster at first: val acc at step 200 is 0.470 for
   lr3e5 vs 0.403 for the baseline.
4. Seed variance shrinks: JevBench sd 0.022 vs 0.064, pair rank sd 0.017 vs 0.110. Most of the
   run-to-run spread seen in 2b and 2d comes from the high learning rate.

## Open questions

- lr3e5 is 0.014 short of the 0.66 JevBench target (2 of 5 seeds reach 0.665).
- Calibration has not recovered: margin 0.069 vs 0.154 for the base model, policy yes rate 0.92.
- Game play is unmeasured. Equal val acc does not guarantee equal lockstep scores; compare the
  baseline and lr3e5 over 50 lockstep games before calling the gain free.