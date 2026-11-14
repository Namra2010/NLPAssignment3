import argparse
import pathlib
import sys
import timeit

import torch

sys.path.append(str(pathlib.Path(__file__).parent.parent))

from basics.basics.model import scaled_dot_product_attention

BATCH_SIZE = 8
DMODEL_VALUES = (16, 32, 64, 128)
SEQUENCE_LENGTHS = (256, 1024, 4096, 8192, 16384)
WARMUP_STEPS = 5
STEPS = 100


def synchronize() -> None:
    torch.cuda.synchronize()


def benchmark(d_model: int, sequence_length: int, compile_attention: bool) -> tuple[float, float, int]:
    shape = (BATCH_SIZE, sequence_length, d_model)
    query = torch.randn(shape, device="cuda", requires_grad=True)
    key = torch.randn(shape, device="cuda", requires_grad=True)
    value = torch.randn(shape, device="cuda", requires_grad=True)

    attention_fn = scaled_dot_product_attention
    if compile_attention:
        attention_fn = torch.compile(attention_fn)

    def forward() -> torch.Tensor:
        return attention_fn(query, key, value)

    for _ in range(WARMUP_STEPS):
        output = forward()
        synchronize()
        del output

    forward_times = []
    for _ in range(STEPS):
        start = timeit.default_timer()
        output = forward()
        synchronize()
        forward_times.append(timeit.default_timer() - start)
        del output

    for _ in range(WARMUP_STEPS):
        query.grad = None
        key.grad = None
        value.grad = None
        loss = forward().sum()
        synchronize()
        loss.backward()
        synchronize()
        del loss

    query.grad = None
    key.grad = None
    value.grad = None
    torch.cuda.synchronize()

    backward_times = []
    memory_before_backward = 0
    for step in range(STEPS):
        query.grad = None
        key.grad = None
        value.grad = None
        loss = forward().sum()
        synchronize()

        if step == 0:
            memory_before_backward = torch.cuda.memory_allocated()

        start = timeit.default_timer()
        loss.backward()
        synchronize()
        backward_times.append(timeit.default_timer() - start)
        del loss

    return (
        sum(forward_times) / len(forward_times),
        sum(backward_times) / len(backward_times),
        memory_before_backward,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Basics scaled dot-product attention.")
    parser.add_argument("--jit_compile", action="store_true", help="Benchmark torch.compile(scaled_dot_product_attention)")
    args = parser.parse_args()

    print(
        f"batch_size={BATCH_SIZE}, warmup_steps={WARMUP_STEPS}, "
        f"measured_steps={STEPS}, compiled={args.jit_compile}, device={torch.cuda.get_device_name()}"
    )
    print("d_model, sequence_length, forward_ms, memory_before_backward_mib, backward_ms")

    for d_model in DMODEL_VALUES:
        for sequence_length in SEQUENCE_LENGTHS:
            forward_time, backward_time, memory = benchmark(d_model, sequence_length, args.jit_compile)
            print(
                f"{d_model}, {sequence_length}, {forward_time * 1000:.3f}, "
                f"{memory / (1024 ** 2):.2f}, {backward_time * 1000:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
