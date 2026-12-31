"""Checks for the self-distillation replay (pt/replay.py) before any GPU run.

Part 1, data only (fast):
  a. the replay file loads and one rendered conversation looks right; token-length stats at 256.
Part 2, the real model on 2 short replay rows (CPU, a few minutes):
  b. at step 0 (LoRA B = 0) the replay KL is about 0;
  c. after a small random LoRA B, KL > 0 and its gradient reaches the LoRA parameters;
  d. padding does not leak: each row's KL in a padded batch of two matches its KL computed alone.

Usage: PT_DEVICE=cpu python pt/check_replay.py
"""
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_model, pick_device
from replay import load_replay, make_replay_batch, render_replay, replay_kl
from train import find_targets

BASE = "Qwen/Qwen3.5-0.8B"
REPLAY = "data/replay_dolly/train.jsonl"


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def part1(tok):
    rows = load_replay(REPLAY, limit=500)
    text = render_replay(tok, rows[0]["messages"])
    print("---- rendered example (first 600 characters) ----")
    print(text[:600])
    print("----")
    lengths = []
    for r in rows:
        lengths.append(len(tok(render_replay(tok, r["messages"]), add_special_tokens=False)["input_ids"]))
    lengths.sort()
    over = 0
    for n in lengths:
        if n > 256:
            over += 1
    detail = (f"{len(rows)} rows, tokens median {lengths[len(lengths) // 2]}, p90 {lengths[len(lengths) * 9 // 10]}, "
              f"{over / len(lengths):.0%} longer than 256")
    return [check("a. replay data", len(rows) == 500 and "<|im_start|>assistant" in text, detail)]


def part2(tok):
    device = pick_device()
    rows = load_replay(REPLAY, limit=2)
    model = load_model(BASE, device)
    torch.manual_seed(1)
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=find_targets(model))
    model = get_peft_model(model, config)
    lm_weight = model.get_output_embeddings().weight.detach().float()
    results = []

    # Two rows of different lengths, so the batch has padding.
    ids, mask = make_replay_batch(tok, rows, device, max_len=48)
    short_ids, short_mask = make_replay_batch(tok, rows[:1], device, max_len=24)
    rows_short = [{"messages": rows[0]["messages"]}]
    print(f"batch shape {tuple(ids.shape)}, real lengths {mask.sum(dim=1).tolist()}")

    kl = replay_kl(model, lm_weight, ids, mask).detach()
    results.append(check("b. step 0", float(kl.abs().max()) < 1e-4, f"KL {kl.tolist()}"))

    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 1e-3)
    model.zero_grad()
    kl = replay_kl(model, lm_weight, ids, mask)
    kl.sum().backward()
    grad_sq = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            grad_sq += float(p.grad.float().pow(2).sum())
    kl = kl.detach()
    results.append(check("c. after random LoRA B", float(kl.min()) > 0 and grad_sq > 0,
                         f"KL {kl.tolist()}, LoRA grad norm {grad_sq ** 0.5:.3e}"))

    # Pad the shorter row to the longer one by truncating a second copy of the batch so that row 0 is
    # shorter than row 1, then compare each row against itself alone.
    lengths = mask.sum(dim=1).tolist()
    worst = 0.0
    with torch.no_grad():
        for i in range(ids.shape[0]):
            n = int(lengths[i])
            alone = replay_kl(model, lm_weight, ids[i:i + 1, :n], mask[i:i + 1, :n])
            worst = max(worst, abs(float(alone[0]) - float(kl[i])) / max(1e-12, abs(float(kl[i]))))
    results.append(check("d. padding does not leak", worst < 1e-2, f"largest relative difference {worst:.2e}"))
    return results


def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    results = part1(tok)
    print("part 1 done; loading the model for part 2 (slow on CPU)", flush=True)
    results += part2(tok)
    passed = 0
    for r in results:
        if r:
            passed += 1
    print(f"{passed}/{len(results)} checks passed")


if __name__ == "__main__":
    main()