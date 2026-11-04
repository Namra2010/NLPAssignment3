import sys
import pathlib
import argparse
import torch
import timeit
import numpy as np
import pandas as pd
from einops import einsum
import torch.cuda.nvtx as nvtx
import math

sys.path.append(str(pathlib.Path(__file__).parent.parent))

from basics.basics.model import BasicsTransformerLM
from basics.basics.optimizer import AdamW
from basics.basics.nn_utils import softmax, cross_entropy

MODEL_SPECS = {
    'small': {'d_model':768, 'd_ff': 3072, 'num_layers': 12, 'num_heads': 12},
    'medium': {'d_model':1024, 'd_ff': 4096, 'num_layers': 24, 'num_heads': 16}
}


def init_model(args: argparse.Namespace, device: torch.device) -> BasicsTransformerLM:
    spec = MODEL_SPECS[args.model_type]
    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=spec['d_model'],
        num_layers=spec['num_layers'],
        num_heads=spec['num_heads'],
        d_ff=spec['d_ff'],
        rope_theta=args.rope_theta
    ).to(device)

    return model

def init_optimizer(model: torch.nn.Module):
    return AdamW(model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a Basics Transformer forward/backward pass.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--model_type", choices=("small", "large"), default="small")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--mode", choices=("forward", "forward-backward"), default="forward-backward")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = init_model(args, device)
    optimizer = init_optimizer(model)

    inputs = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)
    targets = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)

    def run_step() -> None:
        model.zero_grad(set_to_none=True)
        if args.mode == "forward":
            with torch.no_grad():
                model(inputs)
        else:
            logits = model(inputs)
            loss = cross_entropy(logits.reshape(-1, args.vocab_size), targets.reshape(-1))
            loss.backward()

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(args.warmup_steps):
        run_step()

    start = timeit.default_timer()
    for _ in range(args.steps):
        run_step()
    elapsed = timeit.default_timer() - start

    print(
        f"mode={args.mode} device={device} steps={args.steps} "
        f"total_time={elapsed:.6f}s time_per_step={elapsed / args.steps:.6f}s"
    )


if __name__ == "__main__":
    main()
