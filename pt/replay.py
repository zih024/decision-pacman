"""Self-distillation replay on general conversations: KL to the base model at every position.

Each replay row is a full user/assistant conversation, rendered with the chat template and truncated
to a fixed length. At every real (non-padding) position the student's next-token distribution is pulled
toward the base model's, KL(base || student) summed over the vocabulary. The base model is the same
network with the LoRA adapter disabled, as in pt/kl.py.
"""
import json

import torch


def load_replay(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def render_replay(tokenizer, messages):
    """The whole conversation as text, with no generation prompt at the end."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)


def make_replay_batch(tokenizer, rows, device, max_len):
    """Right-padded token ids and attention mask, each row truncated to max_len tokens."""
    assert tokenizer.padding_side == "right", "the position mask assumes right padding"
    texts = []
    for row in rows:
        texts.append(render_replay(tokenizer, row["messages"]))
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                    add_special_tokens=False)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def final_hidden(model, input_ids, attention_mask):
    """Final hidden states at every position, in float32 [batch, seq, hidden]."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, logits_to_keep=1)
    return out.hidden_states[-1].float()


def replay_kl(model, lm_weight, input_ids, attention_mask):
    """Per-row mean over real positions of KL(base || student) of the next-token distribution. Returns [batch].

    lm_weight: the frozen output embedding in float32 [vocab, hidden]. A 256-token row needs about
    250 MB per vocabulary-sized float32 tensor, so callers should pass one or two rows at a time.
    """
    h = final_hidden(model, input_ids, attention_mask)
    with torch.no_grad():
        with model.disable_adapter():
            h_ref = final_hidden(model, input_ids, attention_mask)
        logp_ref = torch.log_softmax(h_ref @ lm_weight.T, dim=-1)
    logp = torch.log_softmax(h @ lm_weight.T, dim=-1)
    kl_per_position = (logp_ref.exp() * (logp_ref - logp)).sum(dim=-1)     # [batch, seq]
    real = attention_mask.float()
    return (kl_per_position * real).sum(dim=1) / real.sum(dim=1)