# 2g: KL regularization at the answer position

Question: the task loss only constrains the relative probabilities of the option letters. Does the rest
of the answer-position distribution drift, and does pulling it back toward the base model keep more
general ability?

Not pre-registered: no issue with a decision rule was written before the runs. The conclusion below is a
judgment made after seeing the data.

## Setup

- pt/kl.py: KL(base || student) over the vocabulary at the answer position, with each row's option
  letters merged into one bucket, so the split among letters stays with the task loss. The base model is
  the same network with the LoRA adapter disabled (PEFT disable_adapter), so no second copy is loaded.
- pt/check_kl.py: 6 checks pass on CPU (identical distributions and letter shuffles give 0; a change to a
  likely non-letter token or to the bucket mass gives > 0; KL is 0 at step 0; the gradient reaches LoRA).
  The first version of check c perturbed a fixed token with tiny probability in one row and failed; the
  expected KL for that change is about 4.4 p, which matched the measured 3.5e-5, so the check was changed
  to perturb each row's most likely non-letter token.
- Training: pt/train.py with lr 3e-5 (the lr3e5 recipe) plus --kl-beta 0.1 (klb01) or 1.0 (klb1), seeds
  1-5, adapter every 200 steps (repro/scripts/stage2_kl.sh). About 25 minutes per run on an RTX 4090.
- Evaluation: final checkpoint only (JevBench and geneval policy). Intermediate checkpoints and lockstep
  were skipped because the final checkpoints showed no gain in general ability.
- Per-seed data: repro/results/klb01_5seeds_final.csv, repro/results/klb1_5seeds_final.csv.

## Results

Final checkpoint, mean (sd) across 5 seeds:

| condition | val acc | JevBench | JevBench original | policy pair rank | margin |
| --- | --- | --- | --- | --- | --- |
| lr3e5 | 0.519 (0.006) | 0.646 (0.022) | 0.639 (0.031) | 0.884 (0.017) | 0.069 |
| lr3e5 + KL 0.1 | 0.519 (0.007) | 0.641 (0.026) | 0.631 (0.032) | 0.889 (0.026) | 0.062 |
| lr3e5 + KL 1.0 | 0.520 (0.004) | 0.624 (0.017) | 0.597 (0.039) | 0.880 (0.009) | 0.060 |
| base model | 0.296 | 0.660 | 0.681 | 0.935 | 0.154 |

Training-time KL at the answer position (seed 1, nats per row):

| step | 1 | 20 | 100 | 200 | 600 | 988 |
| --- | --- | --- | --- | --- | --- | --- |
| beta 0.1 | 0 | 0.027 | 0.0043 | 0.0038 | 0.0026 | 0.0030 |
| beta 1.0 | 0 | 0.0048 | 0.0018 | 0.0013 | 0.0010 | 0.0010 |

## Findings

1. KL at the answer position does not help general ability. beta 0.1 matches lr3e5 on every measure;
   beta 1.0 is 0.022 lower on JevBench (seeds overlap; SE of the difference about 0.012). Calibration
   (margin) does not recover. Task accuracy is unchanged.
2. The constrained quantity barely drifts in the first place. Even with beta 0.1, the answer-position KL
   on game prompts stays around 0.003 nats after a brief rise early in training. The non-letter part of
   the answer distribution on game prompts is not where forgetting happens.
3. So the earlier hypothesis is wrong in its location: forgetting shows up on other inputs (JevBench and
   policy prompts), while the game-prompt answer distribution outside the letters stays close to the base
   model. Preserving general ability needs a constraint on general inputs.

## Next

Self-distillation replay: mix general prompts into each step and pull the student's next-token
distributions on them toward the base model.