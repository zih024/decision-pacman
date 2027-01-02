"""My LoRA trainer: soft cross-entropy on option-letter logits (see pt/SPEC.md)."""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batch import make_batch, masked_log_softmax, soft_cross_entropy
from data import letter_token_ids, load_rows
from evaluate import evaluate
from kl import merged_letter_kl
from model import answer_hidden, load_model, option_logits, pick_device
from replay import load_replay, make_replay_batch, replay_kl
from targets import mean_entropy, mean_top, transform_rows

TARGET_SUFFIXES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


def find_targets(model):
    """The LoRA target layer types that exist in this model as Linear layers."""
    found = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        suffix = name.split(".")[-1]
        if suffix in TARGET_SUFFIXES and suffix not in found:
            found.append(suffix)
    return found


def lr_multiplier(step, steps, warmup):
    """Warmup and cosine multiplied (not chained): the cosine decays from step 0."""
    warm = min(1.0, (step + 1) / warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
    return warm * cosine


def batch_indices(n_rows, batch_size, seed):
    """Shuffle, take consecutive slices; reshuffle when fewer than batch_size rows remain."""
    order = list(range(n_rows))
    rng = random.Random(seed)
    rng.shuffle(order)
    pos = 0
    while True:
        if pos + batch_size > n_rows:
            rng.shuffle(order)
            pos = 0
        yield order[pos:pos + batch_size]
        pos += batch_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft_v1")
    ap.add_argument("--out", default="runs/pt_test")
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.03, help="fraction of steps used for linear warmup")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--target-mode", default="soft", choices=["soft", "sharp", "hard"],
                    help="training targets: soft (as in the data), sharp (p ** (1 / tau)), hard (one-hot + smoothing)")
    ap.add_argument("--target-tau", type=float, default=0.5, help="sharpening exponent 1 / tau for --target-mode sharp")
    ap.add_argument("--label-smoothing", type=float, default=0.1, help="uniform mass mixed in for --target-mode hard")
    ap.add_argument("--kl-beta", type=float, default=0.0,
                    help="weight of the merged-letter KL to the base model at the answer position (0: off)")
    ap.add_argument("--replay", default="", help="replay conversations (jsonl) for self-distillation; empty: off")
    ap.add_argument("--replay-rows", type=int, default=8, help="replay rows per step")
    ap.add_argument("--replay-lambda", type=float, default=1.0,
                    help="weight of the replay KL; 0 logs the KL without training on it")
    ap.add_argument("--replay-max-len", type=int, default=256, help="replay rows are truncated to this many tokens")
    ap.add_argument("--replay-micro", type=int, default=1, help="replay rows per forward pass")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-rows", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early but keep the full schedule")
    ap.add_argument("--overfit", type=int, default=0, help="sanity check: train and evaluate on only the first N train rows")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--data-seed", type=int, default=0, help="seed for the training data order")
    ap.add_argument("--save-every", type=int, default=0, help="also save the adapter every N steps to checkpoint-N (0: final only)")
    ap.add_argument("--deterministic", action="store_true", help="ask PyTorch for deterministic algorithms (warn where none exist)")
    args = ap.parse_args()
    assert args.batch % args.micro_batch == 0, "batch must be a multiple of micro-batch"
    if args.replay:
        assert args.replay_rows % args.replay_micro == 0, "replay-rows must be a multiple of replay-micro"

    if args.deterministic:
        # cuBLAS reads this when it creates its handle, so it must be set before the model touches the GPU.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    os.makedirs(args.out, exist_ok=True)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"
    letters = letter_token_ids(tok, 26)

    train_rows = load_rows(os.path.join(args.data, "train.jsonl"))
    val_rows = load_rows(os.path.join(args.data, "val.jsonl"), limit=args.eval_rows)
    if args.overfit:
        train_rows = train_rows[:args.overfit]
        val_rows = train_rows
    if args.target_mode != "soft":
        before_entropy = mean_entropy(train_rows)
        before_top = mean_top(train_rows)
        # Validation keeps the original targets, so val ce and acc stay comparable across target modes.
        train_rows = transform_rows(train_rows, args.target_mode, args.target_tau, args.label_smoothing)
        print(f"targets: {args.target_mode} | mean entropy {before_entropy:.3f} -> {mean_entropy(train_rows):.3f} nats "
              f"| mean top probability {before_top:.3f} -> {mean_top(train_rows):.3f}", flush=True)
    steps = math.ceil(len(train_rows) * args.epochs / args.batch)
    warmup = max(1, int(args.warmup_frac * steps))

    replay_rows = []
    if args.replay:
        replay_rows = load_replay(args.replay)

    model = load_model(args.base, device)
    targets = find_targets(model)
    print("LoRA targets:", targets)
    torch.manual_seed(args.seed)
    config = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none", target_modules=targets)
    model = get_peft_model(model, config)

    lm_weight = None
    if args.kl_beta > 0 or args.replay:
        # The output embedding is frozen; one float32 copy serves every step (about 1 GB).
        lm_weight = model.get_output_embeddings().weight.detach().float()

    params = []
    trainable = 0
    for p in model.parameters():
        if p.requires_grad:
            params.append(p)
            trainable += p.numel()
    print(f"trainable parameters: {trainable:,}")
    print(f"device {device} | train rows {len(train_rows)} | val rows {len(val_rows)} | steps {steps} | warmup {warmup} "
          f"| lr {args.lr} | targets {args.target_mode} | kl_beta {args.kl_beta} "
          f"| replay rows {len(replay_rows)} x {args.replay_rows}/step lambda {args.replay_lambda} "
          f"| deterministic {args.deterministic}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_multiplier(s, steps, warmup))
    log = open(os.path.join(args.out, "log.jsonl"), "w")

    def run_eval(step):
        started = time.time()
        result = evaluate(model, tok, val_rows, letters, device, batch_size=args.micro_batch)
        result["step"] = step
        print(f"eval step {step}: {result} ({time.time() - started:.0f}s)", flush=True)
        log.write(json.dumps(result) + "\n")
        log.flush()

    run_eval(0)
    model.train()
    stream = batch_indices(len(train_rows), args.batch, args.data_seed)
    replay_stream = None
    if args.replay:
        replay_stream = batch_indices(len(replay_rows), args.replay_rows, args.data_seed + 1000)
    last_step = steps
    if args.max_steps:
        last_step = min(steps, args.max_steps)
    started = time.time()

    for step in range(1, last_step + 1):
        indices = next(stream)
        total_loss = 0.0
        total_kl = 0.0
        for start in range(0, args.batch, args.micro_batch):
            chunk = []
            for i in indices[start:start + args.micro_batch]:
                chunk.append(train_rows[i])
            b = make_batch(tok, chunk, letters, device)
            if args.kl_beta > 0:
                h = answer_hidden(model, b["input_ids"], b["attention_mask"])
                full = h @ lm_weight.T                                   # [micro-batch, vocab]
                logits = full.gather(1, b["letter_ids"])                 # same values as option_logits
                with torch.no_grad():
                    with model.disable_adapter():
                        h_ref = answer_hidden(model, b["input_ids"], b["attention_mask"])
                    ref_full = h_ref @ lm_weight.T
                kl = merged_letter_kl(full, ref_full, b["letter_ids"])
            else:
                logits, _ = option_logits(model, b["input_ids"], b["attention_mask"], b["letter_ids"])
                kl = None
            logp = masked_log_softmax(logits, b["valid"])
            # Divide by the full batch size so accumulated micro-batches equal one batch of `batch` rows.
            ce_sum = soft_cross_entropy(logp, b["target"], b["valid"]).sum()
            if kl is None:
                loss = ce_sum / args.batch
            else:
                loss = (ce_sum + args.kl_beta * kl.sum()) / args.batch
                total_kl += kl.sum().item() / args.batch
            loss.backward()
            total_loss += ce_sum.item() / args.batch

        total_replay_kl = 0.0
        if args.replay:
            replay_indices = next(replay_stream)
            for start in range(0, args.replay_rows, args.replay_micro):
                chunk = []
                for i in replay_indices[start:start + args.replay_micro]:
                    chunk.append(replay_rows[i])
                ids, mask = make_replay_batch(tok, chunk, device, args.replay_max_len)
                if args.replay_lambda > 0:
                    per_row = replay_kl(model, lm_weight, ids, mask)
                    # Mean over the step's replay rows, weighted by lambda.
                    (args.replay_lambda * per_row.sum() / args.replay_rows).backward()
                else:
                    with torch.no_grad():
                        per_row = replay_kl(model, lm_weight, ids, mask)
                total_replay_kl += per_row.sum().item() / args.replay_rows

        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        line = f"step {step}/{steps} loss {total_loss:.4f}"
        if args.kl_beta > 0:
            line += f" kl {total_kl:.5f}"
        if args.replay:
            line += f" rkl {total_replay_kl:.5f}"
        line += f" grad_norm {grad_norm:.3f} lr {scheduler.get_last_lr()[0]:.2e} {time.time() - started:.0f}s"
        print(line, flush=True)
        if step % args.eval_every == 0 or step == last_step:
            run_eval(step)
        if args.save_every and step % args.save_every == 0 and step != last_step:
            checkpoint_dir = os.path.join(args.out, f"checkpoint-{step}")
            model.save_pretrained(checkpoint_dir)
            print("saved checkpoint ->", checkpoint_dir, flush=True)

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print("saved adapter ->", adapter_dir)


if __name__ == "__main__":
    main()