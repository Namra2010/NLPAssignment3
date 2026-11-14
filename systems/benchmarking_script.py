import sys
import pathlib
import argparse
from contextlib import nullcontext
import torch
import timeit
import numpy as np

sys.path.append(str(pathlib.Path(__file__).parent.parent))

from basics.basics.model import BasicsTransformerLM
from basics.basics.optimizer import AdamW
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


def mixed_precision_accumulation():
    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float32)
    print(s)

    s = torch.tensor(0,dtype=torch.float16)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float16)
    print(s)

    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float16)
    print(s)

    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        x = torch.tensor(0.01,dtype=torch.float16)
        s += x.type(torch.float32)
    print(s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a Basics Transformer forward/backward pass.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--model_type", choices=("small", "medium"), default="small")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--mode", choices=("forward", "backward", "train-step"), default="train-step")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="fp32",
        help="Use full FP32 or CUDA BF16 autocast for the model forward pass.",
    )
    parser.add_argument("--memory_profile", action="store_true", help="Run memory profiling on benchmarking script")
    parser.add_argument("--jit_compile", action="store_true", help="Run torch.compile(model)")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.precision == "bf16":
        if device.type != "cuda":
            parser.error("--precision bf16 requires --device cuda (or --device auto with CUDA available)")
        if not torch.cuda.is_bf16_supported():
            parser.error("The selected CUDA device does not support BF16")

    if args.memory_profile:
        if device.type != "cuda":
            parser.error("--memory_profile requires --device cuda (or --device auto with CUDA available)")

    model = init_model(args, device)
    if args.jit_compile:
        model = torch.compile(model)
    optimizer = AdamW(model.parameters())

    inputs = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)
    targets = torch.randint(high=args.vocab_size,size=(args.batch_size, args.context_length),device=device)

    def run_step() -> float:
        model.zero_grad(set_to_none=True)
        start = timeit.default_timer()
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if args.precision == "bf16" else nullcontext()
        )
        with autocast:
            logits = model(inputs)
        synchronize(device)
        forward_time = timeit.default_timer() - start

        if args.mode == "forward":
            return forward_time
        del start

        # Keep the loss and its reduction in FP32 while benchmarking BF16 model operations.
        loss = cross_entropy(logits.float().reshape(-1, args.vocab_size), targets.reshape(-1))
        start = timeit.default_timer()
        loss.backward()
        synchronize(device)
        if args.mode == "backward":
            return timeit.default_timer() - start
        del start

        start = timeit.default_timer()
        optimizer.step()
        synchronize(device)
        return timeit.default_timer() - start

    for _ in range(args.warmup_steps):
        run_step()

    print(
        f"model={args.model_type} device={device} precision={args.precision} "
        f"warmups={args.warmup_steps} steps={args.steps}"
    )

    if args.memory_profile:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    
    timings = [run_step() for _ in range(args.steps)]

    if args.memory_profile:
        torch.cuda.memory._dump_snapshot(f"{args.model_type}-{args.mode}-{args.context_length}-memory_snapshot.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)
    
    average = np.mean(timings)
    std_dev = np.std(timings, ddof=1) if len(timings) > 1 else 0.0
    print(f"mode={args.mode}: mean={average * 1000:.3f} ms std={std_dev * 1000:.3f} ms")


if __name__ == "__main__":
    main()
    # mixed_precision_accumulation()
