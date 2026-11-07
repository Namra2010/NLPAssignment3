import argparse
import math
import pathlib
import sys

import torch
import torch.cuda.nvtx as nvtx
from einops import einsum
from torch import Tensor

sys.path.append(str(pathlib.Path(__file__).parent.parent))

import basics.basics.model as transformer_model
from basics.basics.nn_utils import cross_entropy
from basics.basics.optimizer import AdamW


MODEL_SPECS = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
}
CONTEXT_LENGTHS = (128, 256, 512, 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an NVTX-annotated Basics Transformer profiling workload.")
    parser.add_argument("--model-type", choices=MODEL_SPECS, default="small")
    parser.add_argument("--context-length", type=int, choices=CONTEXT_LENGTHS, default=256)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=("forward", "forward-backward", "train-step"),
        default="train-step",
        help="Profile forward only, forward plus backward, or a full optimizer training step.",
    )
    args = parser.parse_args()

    if args.vocab_size <= 0 or args.batch_size <= 0 or args.steps <= 0:
        parser.error("--vocab-size, --batch-size, and --steps must be positive")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps cannot be negative")
    if not torch.cuda.is_available():
        parser.error("Nsight Systems profiling requires a CUDA-enabled PyTorch environment")
    return args

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    with nvtx.range("attention/QK-matmul"):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(K.shape[-1])

    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx.range("attention/softmax"):
        attention_weights = transformer_model.softmax(attention_scores, dim=-1)

    with nvtx.range("attention/weights-times-V"):
        return einsum(attention_weights, V, "... query key, ... key d_v -> ... query d_v")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    transformer_model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

    spec = MODEL_SPECS[args.model_type]
    model = transformer_model.BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=spec["d_model"],
        num_layers=spec["num_layers"],
        num_heads=spec["num_heads"],
        d_ff=spec["d_ff"],
        rope_theta=10_000.0,
    ).to(device)
    optimizer = AdamW(model.parameters())
    inputs = torch.randint(args.vocab_size, (args.batch_size, args.context_length), device=device)
    targets = torch.randint(args.vocab_size, (args.batch_size, args.context_length), device=device)

    def run_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.nvtx.range("step/forward"):
            logits = model(inputs)
            torch.cuda.synchronize(device)

        if args.mode == "forward":
            return

        with torch.cuda.nvtx.range("step/loss"):
            loss = cross_entropy(logits.reshape(-1, args.vocab_size), targets.reshape(-1))
            torch.cuda.synchronize(device)

        with torch.cuda.nvtx.range("step/backward"):
            loss.backward()
            torch.cuda.synchronize(device)

        if args.mode == "train-step":
            with torch.cuda.nvtx.range("step/optimizer"):
                optimizer.step()
                torch.cuda.synchronize(device)

    model.train()
    for _ in range(args.warmup_steps):
        with torch.cuda.nvtx.range("warmup"):
            run_step()

    print(
        f"model={args.model_type} context_length={args.context_length} "
        f"batch_size={args.batch_size} mode={args.mode} "
        f"warmup_steps={args.warmup_steps} steps={args.steps}",
        flush=True,
    )
    with torch.cuda.nvtx.range("measured"):
        for _ in range(args.steps):
            run_step()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
