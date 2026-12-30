"""KL regularization toward the base model at the answer position, with the option letters merged.

The task loss only looks at the relative probabilities of the option letters, so everything else in
the answer-position distribution is free to drift. This term pulls that "everything else" back toward
the base model: the probability of each non-letter token, and the total probability of the letters.
How that total is split among the letters is left to the task loss, because the base model's letter
choice is what training is supposed to change.
"""
import torch


def merged_letter_kl(student_logits, reference_logits, letter_ids):
    """Per-row KL(reference || student) over the vocabulary, with each row's option letters merged.

    student_logits, reference_logits: [batch, vocab] logits at the answer position.
    letter_ids: LongTensor [batch, k], token ids of each row's option letters. Padded option slots
    repeat letter A, which is always a real option, so they do not change the bucket.
    Returns [batch].
    """
    logp_s = torch.log_softmax(student_logits.float(), dim=-1)
    logp_r = torch.log_softmax(reference_logits.float(), dim=-1)
    in_bucket = torch.zeros_like(logp_s, dtype=torch.bool)
    in_bucket.scatter_(1, letter_ids, True)

    # Tokens outside the letter bucket, one by one.
    p_r = logp_r.exp()
    outside = p_r * (logp_r - logp_s)
    outside = outside.masked_fill(in_bucket, 0.0).sum(dim=-1)

    # The letter bucket as a single outcome.
    bucket_s = torch.logsumexp(logp_s.masked_fill(~in_bucket, float("-inf")), dim=-1)
    bucket_r = torch.logsumexp(logp_r.masked_fill(~in_bucket, float("-inf")), dim=-1)
    inside = bucket_r.exp() * (bucket_r - bucket_s)
    return outside + inside