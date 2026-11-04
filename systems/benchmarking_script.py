import sys
import pathlib
import argparse
import torch
import timeit
import numpy as np

sys.path.append(str(pathlib.Path(__file__).parent.parent))

from basics.basics.model import BasicsTransformerLM
from basics.basics.nn_utils import cross_entropy

MODEL_SPECS = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def init_model(args: argparse.Namespace, device: torch.device) -> BasicsTransformerLM:
    spec = MODEL_SPECS[args.model_type]
    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=spec["d_model"],
        num_layers=spec["num_layers"],
        num_heads=spec["num_heads"],
        d_ff=spec["d_ff"],
        rope_theta=args.rope_theta,
    ).to(device)

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a Basics Transformer forward/backward pass.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--model_type", choices=("small", "large"), default="small")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--mode", choices=("forward", "forward-backward"), default="forward-backward")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = init_model(args, device)

    inputs = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)
    targets = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)

    def forward_step() -> float:
        model.zero_grad(set_to_none=True)
        start = timeit.default_timer()
        logits = model(inputs)
        synchronize(device)
        elapsed = timeit.default_timer() - start
        del logits
        return elapsed

    def backward_step() -> float:
        model.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = cross_entropy(logits.reshape(-1, args.vocab_size), targets.reshape(-1))
        synchronize(device)
        start = timeit.default_timer()
        loss.backward()
        synchronize(device)
        elapsed = timeit.default_timer() - start
        del logits, loss
        return elapsed

    for step in (forward_step, backward_step):
        for _ in range(args.warmup_steps):
            step()

    print(
        f"model={args.model_type} device={device} "
        f"warmups={args.warmup_steps} steps={args.steps}"
    )
    for name, step in (("forward", forward_step), ("backward", backward_step)):
        timings = [step() for _ in range(args.steps)]
        average = np.mean(timings)
        std_dev = np.std(timings, ddof=1) if len(timings) > 1 else 0.0
        print(f"{name}: mean={average * 1000:.3f} ms std={std_dev * 1000:.3f} ms")


if __name__ == "__main__":
    main()
