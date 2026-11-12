#!/usr/bin/env bash
set -euo pipefail

mkdir -p profiles

for model in small medium; do
  for context in 128 256 512 1024; do
    for mode in forward forward-backward train-step; do
      uv run nsys profile \
        --trace=cuda,nvtx,osrt \
        --python-backtrace=cuda \
        --force-overwrite=true \
        -o "profiles/${model}-ctx${context}-${mode}" \
        python systems/nsys_profile.py \
          --model-type "$model" \
          --context-length "$context" \
          --mode "$mode" \
          --batch-size 4 \
          --warmup-steps 5 \
          --steps 10
    done
  done
done