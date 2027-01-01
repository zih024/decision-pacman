# 3a: Calibration of the Stage 2 models

Question: after lr3e5, argmax accuracy on JevBench is back within noise of the base model, but probabilities
are not (2h). How far off is calibration, which metric shows it, and is the information still there?

Exploratory: no pre-registered rule. No new training; all numbers come from the existing evaluation files of
the final checkpoints (repro/scripts/calibration.py, output in repro/results/3a_calibration.txt).

## Metrics

- ECE: 10 bins on the confidence of the predicted label; gap between mean confidence and accuracy per bin,
  weighted by bin size.
- Brier score and NLL of the probability given to the true label. Both are strictly proper scoring rules.
- JevBench stores only p_correct for multi-option items, so on JevBench we report NLL over all 194 items and
  ECE and Brier on the 68 binary items only.
- Platt scaling check on geneval policy: fit p' = sigmoid(a * logit(p) + b) on even-numbered pairs, score on
  odd-numbered pairs, and the reverse. No pair appears in both fit and test. If the held-out score recovers,
  the model kept the information and only its probability scale and bias moved.

## Results

Raw calibration, mean (sd) over final checkpoints:

| condition | models | policy ECE | policy Brier | policy NLL | JevBench NLL |
| --- | --- | --- | --- | --- | --- |
| base model | 1 | 0.063 | 0.216 | 0.620 | 0.799 |
| baseline (lr 1e-4) | 10 | 0.045 (0.029) | 0.248 (0.003) | 0.689 (0.007) | 1.097 (0.057) |
| lr3e5 | 10 | 0.143 (0.026) | 0.237 (0.006) | 0.665 (0.012) | 0.887 (0.028) |
| rpl1 | 5 | 0.127 (0.038) | 0.234 (0.010) | 0.658 (0.020) | 0.838 (0.030) |
| rpl10 | 5 | 0.131 (0.030) | 0.234 (0.007) | 0.658 (0.016) | 0.800 (0.028) |

A constant P(yes) = 0.5 scores Brier 0.25 and NLL 0.693 on policy.

Policy after 2-fold Platt scaling:

| condition | raw Brier | recalibrated Brier | raw NLL | recalibrated NLL | fitted slope a |
| --- | --- | --- | --- | --- | --- |
| base model | 0.216 | 0.177 | 0.620 | 0.536 | 2.0 |
| baseline (lr 1e-4) | 0.248 | 0.234 | 0.689 | 0.660 | 3.9 |
| lr3e5 | 0.237 | 0.179 | 0.665 | 0.535 | 5.4 |
| rpl10 | 0.234 | 0.173 | 0.658 | 0.522 | 3.9 |

## Findings

1. ECE is misleading here. The baseline has the lowest policy ECE (0.045) while its Brier (0.248) and NLL
   (0.689) are at the level of a constant 0.5: it says about 50% and is right about 50% of the time. ECE
   rewards uninformative probabilities; proper scores do not.
2. Self-distillation replay restores JevBench likelihood: NLL 0.800 for rpl10 vs 0.799 for the base model,
   against 0.887 for lr3e5 (difference 0.087, about 6 standard errors). The change is in probabilities,
   which is why argmax accuracy did not move in 2h.
3. With lr3e5, the policy deficit is only a probability-scale problem. After held-out Platt scaling lr3e5
   reaches Brier 0.179 against 0.177 for the recalibrated base model: no recoverable information was lost.
   The logits are compressed (slope 5.4 vs 2.0) and biased toward yes.
4. With the high learning rate the information is gone: the recalibrated baseline stays at Brier 0.234.
   This matches its lower pair rank (0.711).
5. rpl10 needs less rescaling (slope 3.9) and recalibrates slightly better than the base model (0.173).

## Limits

- Platt scaling needs labeled data from the target task, so it is a diagnostic here, not a deployable fix.
- JevBench results store only p_correct for multi-option items; full distributions would allow ECE and Brier
  on all items and the same recalibration check.
- Exploratory analysis of existing runs; a follow-up should pre-register a calibration target.

## Consequences

The forgetting thread in one line each:
- The high learning rate causes real forgetting: information lost, not recoverable by recalibration.
- With a low learning rate, what remains is a compressed and biased probability scale, recoverable post hoc.
- Self-distillation on general text repairs part of that scale during training (JevBench NLL back to base).