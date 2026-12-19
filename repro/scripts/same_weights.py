"""Check whether two LoRA adapters are bitwise identical, tensor by tensor.

Usage: python repro/scripts/same_weights.py ADAPTER_DIR_A ADAPTER_DIR_B
"""
import os
import sys

import torch
from safetensors.torch import load_file


def main():
    a = load_file(os.path.join(sys.argv[1], "adapter_model.safetensors"))
    b = load_file(os.path.join(sys.argv[2], "adapter_model.safetensors"))
    assert sorted(a) == sorted(b), "the adapters have different tensor names"

    identical = 0
    max_diff = 0.0
    worst = None
    for name in sorted(a):
        if torch.equal(a[name], b[name]):
            identical += 1
            continue
        diff = float((a[name].float() - b[name].float()).abs().max())
        if diff > max_diff:
            max_diff = diff
            worst = name
    print(f"{identical}/{len(a)} tensors bitwise identical")
    if worst is None:
        print("the two adapters are bitwise identical")
    else:
        print(f"largest difference {max_diff:.3e} in {worst}")


if __name__ == "__main__":
    main()