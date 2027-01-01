# 3b: Calibration on all JevBench items

Question: 3a showed, on geneval policy (binary items), that lr3e5 keeps its information and only its
probability scale moves. Does that hold on all JevBench item types (choice, score, binary)?

Exploratory: no pre-registered rule. No new training.

## Setup

- repro/scripts/jevbench_full.py: same items, requests and probability mapping as
  scripts/eval_general_decisions.py (imported unchanged), but each record stores the probability of every
  label. The author's script is untouched.
- repro/scripts/eval_final_full.sh: export and evaluate the final checkpoints (step 988) of baseline and
  lr3e5 (seeds 1-10) and rpl10 (seeds 1-5), plus the base model; Ollama 0.40.3 on the Mac.
- Check: for every model, the new probability of the expected label equals p_correct in the earlier
  evaluation files exactly (largest difference 0). No item had label probabilities that failed to sum to 1.
- repro/scripts/calibration_jev.py: accuracy, NLL, multi-class Brier (summed over labels, range 0-2) and
  top-label ECE; then temperature scaling (p_k proportional to p_k^(1/T)), fit by NLL on half of the JevBench
  groups and scored on the other half, and the reverse. Paraphrase pairs share a group, so no pair is split.
  A single temperature rescales confidence but cannot remove a bias toward one label.
- Output: repro/results/3b_calibration_jevbench.txt.

## Results

JevBench, 194 items, mean across final checkpoints (held-out after temperature scaling):

| condition | models | acc | NLL | NLL after TS | Brier | Brier after TS | fitted T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base model | 1 | 0.660 | 0.799 | 0.786 | 0.473 | 0.467 | 1.39 |
| baseline (lr 1e-4) | 10 | 0.531 | 1.097 | 0.989 | 0.618 | 0.559 | 1.34 (sd 3.34) |
| lr3e5 | 10 | 0.647 | 0.887 | 0.798 | 0.503 | 0.466 | 0.44 (sd 0.06) |
| rpl10 | 5 | 0.649 | 0.800 | 0.757 | 0.459 | 0.447 | 0.57 (sd 0.04) |

## Findings

1. The 3a result holds on every JevBench item type. One temperature brings lr3e5 to NLL 0.798 and
   Brier 0.466, matching the recalibrated base model (0.786 and 0.467). A low learning rate loses no
   recoverable information on JevBench either.
2. The compression is consistent across benchmarks and methods: T = 0.44 on JevBench means the logits
   should be scaled up about 2.3x; the Platt slopes on policy (5.4 vs 2.0) imply about 2.7x.
3. With the high learning rate the information is gone: the recalibrated baseline stays at NLL 0.989, and
   its fitted temperature varies wildly between seeds (sd 3.34), as expected for scrambled rather than
   uniformly compressed outputs.
4. rpl10 after temperature scaling is slightly better than the recalibrated base model (NLL 0.757 vs
   0.786, Brier 0.447 vs 0.467). There is only one base model, and the gap is about 1.5 seed sd: worth
   noting, not established.
5. ECE is unreliable at this size: temperature scaling improves the base model's NLL and Brier but raises
   its ECE from 0.118 to 0.160. 194 items spread over 10 bins leave few items per bin.

## Consequences

- The forgetting that survives a low learning rate is a uniform logit compression of about 2-3x, not lost
  knowledge, on both general benchmarks.
- Open question: where does the compression come from? The training targets are soft
  (softmax of oracle values / 50), so the student is taught small logit margins at the answer position;
  this may generalize to every decision it makes.