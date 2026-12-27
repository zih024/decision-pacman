# 2c-2d: Determinism and the 5-seed baseline

## 2c: determinism

- pt/train.py, seed (1, 1), 100 steps, data/sft_v1, run twice with default settings (det_a, det_b) and
  twice with --deterministic (det_c, det_d), on one RTX 4090.
- repro/scripts/same_weights.py: 0/372 tensors bitwise identical in both pairs. Largest differences
  5.5e-3 (default) and 5.9e-3 (deterministic), both in linear_attn.out_proj LoRA A of the Gated
  DeltaNet layers (typical LoRA A entries are about 0.03).
- Pre-registered rule: neither setting is deterministic, so training is stochastic beyond the seed.
  Every run is an independent draw; comparisons rely on seed averages, not seed-matched pairs.
- Hypothesis (not tested): the nondeterminism comes from the flash-linear-attention Triton kernels,
  which torch.use_deterministic_algorithms does not cover (warn_only=True).
- Consequence: --deterministic stays off. Same-seed reruns differ: seed 1 final val acc 0.5285 (2b)
  vs 0.523 (2d), seed 2 0.523 vs 0.510.

## 2d: baseline

- pt/train.py, seeds (s, s) for s = 1..5, 1 epoch on data/sft_v1, batch 32 (micro-batch 8), adapter
  saved every 200 steps. One RTX 4090 pod for 2c and 2d, about 2 h of training.
- Each checkpoint merged, exported to Q8_0 GGUF and evaluated on the Mac with Ollama 0.40.3
  (repro/scripts/eval_checkpoints.sh): JevBench (194 items) and geneval policy (400 items).
- Step 0 is the untrained base model. Per-point data: repro/results/baseline_5seeds.csv
  (repro/scripts/summarize_baseline.py).
- Cost: about $3.1 of RTX 4090 time, including idle time after training finished.

Mean (sd) across 5 seeds:

| step | val acc | JevBench | JevBench original | policy pair rank | margin |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.296 | 0.660 | 0.681 | 0.935 | 0.154 |
| 200 | 0.403 (0.068) | 0.480 (0.106) | 0.419 (0.098) | 0.829 (0.067) | 0.009 |
| 400 | 0.491 (0.014) | 0.467 (0.062) | 0.400 (0.049) | 0.703 (0.112) | 0.006 |
| 600 | 0.505 (0.007) | 0.528 (0.054) | 0.458 (0.067) | 0.787 (0.055) | 0.011 |
| 800 | 0.519 (0.006) | 0.546 (0.065) | 0.494 (0.058) | 0.757 (0.110) | 0.013 |
| 988 | 0.522 (0.010) | 0.559 (0.064) | 0.497 (0.069) | 0.759 (0.110) | 0.013 |

Final checkpoints by seed:

| seed | val acc | JevBench | pair rank |
| --- | --- | --- | --- |
| 1 | 0.523 | 0.603 | 0.850 |
| 2 | 0.510 | 0.541 | 0.680 |
| 3 | 0.517 | 0.454 | 0.605 |
| 4 | 0.522 | 0.608 | 0.845 |
| 5 | 0.537 | 0.588 | 0.815 |

## Findings

1. Forgetting happens early. By step 200 the policy margin collapses from 0.154 to at most 0.018 in
   all 5 seeds, and JevBench drops in all 5, while task accuracy is only about halfway to its final
   value (0.403 of 0.522).
2. General ability then partly recovers. JevBench and pair rank bottom out around step 400. From
   step 400 to 988, JevBench rises in all 5 seeds (+0.031 to +0.196, mean +0.092, paired t about 3.2,
   df 4, p about 0.03) and pair rank rises in all 5.
3. Early stopping does not help: the step-400 checkpoint is worse than the final one on both task
   accuracy and general ability. The baseline is not a smooth trade-off; it is an early shock
   followed by partial repair.
4. Seed spread stays large: final JevBench 0.454-0.608 (sd 0.064). JevBench and pair rank order the
   final checkpoints almost identically (seeds 4, 1, 5 high; 2, 3 low). Seed 4 was among the worst at
   step 200 (0.392) and ended the best (0.608).
5. The policy yes rate flips between about 0 and 1 across checkpoints of one seed: with the margin
   near 0, the sign of a small bias decides every answer, as found in geneval/NOTES.md.
6. Across the 11 runs of this recipe so far (2b and 2d), final JevBench averages about 0.557
   (sd about 0.057). This is the baseline Stage 2 methods must beat; the target is 0.66.

## Hypotheses for the early shock (not tested)

- The learning rate peaks after a 29-step warmup (3%), so the first few hundred updates are large
  and noisy; the cosine decay later lets the model repair part of the damage.
- The model first learns the output format (only letters A-D), which moves representations near the
  output layer and flattens unrelated tokens such as yes/no.

## Consequences for Stage 2

- Methods should act from step 0: KL regularization to the base model, replay of general data, or a
  lower peak learning rate / longer warmup (the cheapest test of the first hypothesis).
- 5 runs per condition; report the mean and sd of the final checkpoint, plus the trajectory at
  200-step checkpoints. With sd about 0.06, 5 vs 5 resolves differences of about 0.1 on JevBench.