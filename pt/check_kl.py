"""Checks for the merged-letter KL (pt/kl.py) before any GPU run.

Part 1, synthetic logits (instant):
  a. identical distributions give KL 0;
  b. shuffling probability among the option letters gives KL 0 (the task loss owns that split);
  c. changing the most likely non-letter token gives KL > 0;
  d. moving probability between the letter bucket and the rest gives KL > 0.
Part 2, the real model on 2 val rows (CPU, a few minutes):
  e. at step 0 (LoRA B = 0) the adapter-on and adapter-off distributions match, KL about 0;
  f. after a small random LoRA B, KL > 0 and its gradient reaches the LoRA parameters.

Usage: PT_DEVICE=cpu python pt/check_kl.py
"""
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batch import make_batch
from data import letter_token_ids, load_rows
from kl import merged_letter_kl
from model import answer_hidden, load_model, pick_device
from train import find_targets


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def part1():
    torch.manual_seed(0)
    vocab = 50
    ref = torch.randn(2, vocab) * 3
    letter_ids = torch.tensor([[3, 4, 5], [3, 4, 3]])  # row 2 has 2 options; the pad slot repeats A
    results = []

    kl = merged_letter_kl(ref, ref, letter_ids)
    results.append(check("a. same distribution", float(kl.abs().max()) < 1e-6, f"max KL {float(kl.abs().max()):.2e}"))

    shuffled = ref.clone()
    shuffled[0, 3], shuffled[0, 4], shuffled[0, 5] = ref[0, 5], ref[0, 3], ref[0, 4]
    shuffled[1, 3], shuffled[1, 4] = ref[1, 4], ref[1, 3]
    kl = merged_letter_kl(shuffled, ref, letter_ids)
    results.append(check("b. letters shuffled", float(kl.abs().max()) < 1e-6, f"max KL {float(kl.abs().max()):.2e}"))

    # Change each row's most likely non-letter token, so the change carries real probability mass.
    changed = ref.clone()
    for row in range(ref.shape[0]):
        row_letters = letter_ids[row].tolist()
        best = None
        for v in range(vocab):
            if v in row_letters:
                continue
            if best is None or ref[row, v] > ref[row, best]:
                best = v
        changed[row, best] += 2.0
    kl = merged_letter_kl(changed, ref, letter_ids)
    results.append(check("c. non-letter token changed", float(kl.min()) > 1e-4, f"KL {kl.tolist()}"))

    boosted = ref.clone()
    boosted[0, 3:6] += 1.0
    boosted[1, 3:5] += 1.0
    kl = merged_letter_kl(boosted, ref, letter_ids)
    results.append(check("d. letter bucket mass changed", float(kl.min()) > 1e-4, f"KL {kl.tolist()}"))
    return results


def part2():
    device = pick_device()
    base = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "right"
    letters = letter_token_ids(tok, 26)
    rows = load_rows("data/sft_v1/val.jsonl", limit=2)
    b = make_batch(tok, rows, letters, device)

    model = load_model(base, device)
    torch.manual_seed(1)
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=find_targets(model))
    model = get_peft_model(model, config)
    lm_weight = model.get_output_embeddings().weight.detach().float()
    results = []

    def kl_now():
        h = answer_hidden(model, b["input_ids"], b["attention_mask"])
        with torch.no_grad():
            with model.disable_adapter():
                h_ref = answer_hidden(model, b["input_ids"], b["attention_mask"])
        return merged_letter_kl(h @ lm_weight.T, h_ref @ lm_weight.T, b["letter_ids"])

    kl = kl_now()
    results.append(check("e. step 0", float(kl.detach().abs().max()) < 1e-4, f"KL {kl.tolist()}"))

    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 1e-3)
    model.zero_grad()
    kl = kl_now()
    kl.sum().backward()
    grad_sq = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            grad_sq += float(p.grad.float().pow(2).sum())
    results.append(check("f. after random LoRA B", float(kl.detach().min()) > 0 and grad_sq > 0,
                         f"KL {kl.tolist()}, LoRA grad norm {grad_sq ** 0.5:.3e}"))
    return results


def main():
    results = part1()
    print("part 1 done; loading the model for part 2 (slow on CPU)", flush=True)
    results += part2()
    passed = 0
    for r in results:
        if r:
            passed += 1
    print(f"{passed}/{len(results)} checks passed")


if __name__ == "__main__":
    main()