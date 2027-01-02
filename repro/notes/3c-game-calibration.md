# 3c: Is the compression learned from soft targets? A diagnostic, and a run not made

Hypothesis: the soft training targets (softmax of oracle values / 50) teach small logit margins, and that
habit transfers to every decision, giving the compressed logits seen on JevBench (T = 0.44, 3b).

## Target statistics (pt/check_targets.py, 31,585 training rows)

| targets | mean entropy (nats) | mean top probability |
| --- | --- | --- |
| soft (data) | 0.422 | 0.779 |
| sharp, tau 0.5 | 0.326 | 0.831 |
| sharp, tau 0.25 | 0.242 | 0.873 |
| hard, smoothing 0.1 | 0.367 | 0.880 |
| hard, smoothing 0.02 | 0.163 | 0.930 |

Soft targets are already fairly confident: the top probability has median 0.88, a quarter of rows are 1.0,
and only a quarter are below 0.55. The student, by contrast, reaches val cross-entropy about 1.07 against
a target entropy of 0.42, so it stays far less confident than its targets.

## Diagnostic: the student's calibration on its own task

repro/scripts/game_calibration.sh scores 1000 game validation states (data/v1/val) with
training/score_ollama.py for the lr3e5 final checkpoints, seeds 1-5; repro/scripts/game_calibration.py
treats the oracle's best option as correct and fits a temperature on even game seeds, scoring odd ones
and the reverse. Output: repro/results/3c_game_calibration.txt.

| | accuracy | mean confidence | fitted T | NLL | NLL after TS | target top |
| --- | --- | --- | --- | --- | --- | --- |
| lr3e5, seeds 1-5 | 0.506-0.530 | 0.462-0.469 | 0.75-0.82 | 1.032-1.041 | 1.025-1.041 | 0.778 |

## Findings

1. On its own task the student is close to calibrated: confidence is about 5 points below accuracy, the
   fitted temperature is about 0.78, and temperature scaling improves NLL by only 0.003-0.007.
2. Its low confidence relative to the targets (0.465 vs 0.778) is appropriate: it cannot see the 5 s of
   simulated future the oracle uses, and its accuracy is about 0.515.
3. The compression on general tasks is much stronger than any underconfidence on the task: fitted T is
   0.78 on game states but 0.44 on JevBench, where the base model itself needs 1.39. Relative to the base
   model the JevBench scale shrinks about 3x. So the compression is not simply the task's appropriate
   hedging carried over; its mechanism remains open.

## Decision

The target-sharpness runs (repro/scripts/stage3_targets.sh; --target-mode in pt/train.py, pt/targets.py,
pt/check_targets.py with 3 checks passing) were not run. The diagnostic makes the hypothesis unlikely,
and sharper targets would make the student overconfident on its own task to test it. The code is kept
for a later test.