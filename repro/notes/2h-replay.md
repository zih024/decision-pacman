# 2h: Self-distillation replay on general text

Question: 2g showed that the game-prompt answer distribution barely drifts, so forgetting must show up on
other inputs. Does pulling the student toward the base model on general conversations keep more general
ability? Pre-registered in the 2h issue.

## Setup

- Replay data: databricks-dolly-15k (CC BY-SA 3.0, Copyright 2023 Databricks, Inc.; parts from
  Wikipedia), 15,011 user/assistant conversations, shuffled with seed 0
  (repro/scripts/prepare_dolly.py; output sha256 db7d2a66...fb99; not committed). JevBench items are all
  original authored (MIT), so no JevBench item comes from dolly. Dolly does contain classification tasks,
  which resemble some JevBench formats.
- Loss: task cross-entropy plus lambda times the per-position KL(base || student) of the next-token
  distribution, averaged over the real positions of 8 dolly rows per step, truncated to 256 tokens
  (pt/replay.py). The base model is the same network with the LoRA adapter disabled. The replay data order
  uses its own seed (data seed + 1000), so the game batches match lr3e5 exactly.
- pt/check_replay.py: 4 checks pass on CPU (data renders correctly; 20% of rows exceed 256 tokens; KL 0 at
  step 0; KL > 0 with gradient after a random LoRA B; padding changes a row's KL by at most 6e-4 relative).
- Pilot (seed 1, 200 steps): unconstrained replay KL rose to 0.003-0.015 nats/token; lambda 1 held it at
  0.001-0.002; val acc at step 200 0.4485 vs 0.4665. One replay row per forward pass took 3.3 s/step;
  four rows per pass (--replay-micro 4) took 1.7 s/step with no memory problem, and was used for the
  full runs.
- Full runs: lr 3e-5, lambda 1 (rpl1) and 10 (rpl10), seeds 1-5, adapter every 200 steps
  (repro/scripts/stage2_replay.sh full 1 10). About 30 minutes per run on an RTX 4090.
- Evaluation: final checkpoint only (JevBench and geneval policy). Per-seed data:
  repro/results/rpl1_5seeds_final.csv, repro/results/rpl10_5seeds_final.csv.
- Cost: about $7 of RTX 4090 time including the pilot and idle time.

## Results

Final checkpoint, mean (sd) across 5 seeds:

| condition | val acc | JevBench | JevBench original | JevBench p_correct | pair rank | margin |
| --- | --- | --- | --- | --- | --- | --- |
| lr3e5 | 0.519 (0.006) | 0.646 (0.022) | 0.639 (0.031) | 0.460 (0.017) | 0.884 (0.017) | 0.069 (0.015) |
| rpl1 | 0.521 (0.005) | 0.636 (0.013) | 0.617 (0.039) | 0.479 (0.017) | 0.882 (0.018) | 0.079 (0.015) |
| rpl10 | 0.518 (0.007) | 0.649 (0.012) | 0.653 (0.039) | 0.502 (0.017) | 0.902 (0.014) | 0.091 (0.013) |
| base model | 0.296 | 0.660 | 0.681 | 0.584 | 0.935 | 0.154 |

Replay KL at the end of training (seed 1): 0.0009 nats/token (rpl1), 0.0006 (rpl10).
Val acc at step 200: rpl1 0.435-0.475, rpl10 0.339-0.439 (lr3e5 0.449-0.484); equal by step 988.

## Decision rule outcome

Not met by either condition. JevBench differences from lr3e5 are -0.010 (rpl1) and +0.003 (rpl10),
far from the +0.03 threshold; mean policy margins are 0.079 and 0.091, short of 0.10. Val acc stays
above 0.51. By the rule, replay at this scale does not help. No lockstep games were run, since the
rule reserved them for a condition that met it.

## Exploratory findings (not in the pre-registered rule)

1. Calibration improves monotonically with lambda: JevBench p_correct 0.460 / 0.479 / 0.502, policy
   margin 0.069 / 0.079 / 0.091, pair rank 0.884 / 0.882 / 0.902 (lr3e5 / rpl1 / rpl10). The p_correct
   gain of rpl10 over lr3e5 is 0.042, about 4 standard errors.
2. After lr3e5, argmax accuracy is already within noise of the base model (0.646-0.649 vs 0.660), so
   there is little accuracy left to recover. The remaining gap is in calibration: the student mostly
   picks the right answer but gives it less probability than the base model does (p_correct 0.46-0.50 vs
   0.58), and the policy margin stays well below the base model's 0.154.
3. Strong replay slows early task learning (step-200 val acc down by up to 0.13 for lambda 10) without
   changing the final task accuracy.

## Summary of the forgetting thread (2a-2h)

- Source: the high learning rate. A 3x lower peak (lr3e5) removes most of the accuracy loss on JevBench
  and policy at no measured task cost and makes runs far more reliable.
- What remains: calibration.
- Answer-position KL on game prompts (2g) does nothing, because that distribution barely drifts.
- Self-distillation on general text (2h) recovers part of the calibration at lambda 10, but not the
  accuracy-based targets we set.