import sys
import pathlib
import argparse
import torch
import timeit
import numpy as np

sys.path.append(str(pathlib.Path(__file__).parent.parent))

class ToyModel(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, 10, bias=False)
        self.ln = torch.nn.LayerNorm(10)
        self.fc2 = torch.nn.Linear(10, out_features, bias=False)
        self.relu = torch.nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        print(f'model parameters: {next(self.parameters()).dtype}')
        print(f'input dtype: {x.dtype}')
        x = self.fc1(x)
        print(f'after fc1(x) dtype: {x.dtype}')
        x = self.relu(x)
        print(f'after relu dtype: {x.dtype}')
        x = self.ln(x)
        print(f'after ln(x) dtype: {x.dtype}')
        x = self.fc2(x)
        print(f'after fc2(x) dtype: {x.dtype}')

        return x

def run_toy_model(device: str, dtype: torch.dtype):
    model = ToyModel(2, 3).to(device=device)
    inputs = torch.rand((2, 2), device=device, dtype=torch.float32)

    with torch.autocast(device_type="cuda", dtype=dtype):
        outputs = model(inputs)
        print(f"output dtype {outputs.dtype}")
        loss = outputs.mean()
        print(f"loss dtype {loss.dtype}")

    loss.backward()
    print("grad dtypes:", next(model.parameters()).grad.dtype)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type != "cuda":
        parser.error("--precision bf16 and fp16 autocasting requires --device cuda (or --device auto with CUDA available)")

    run_toy_model(device=device, dtype=torch.float16 if args.precision == "fp16" else torch.bfloat16)
