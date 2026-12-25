#!/usr/bin/env bash
# What scripts/bench.sh reads, made from the seed 0 weights of the full training set:
# ONNX int8 for every encoder, the merged LoRA model, and its MLX 4-bit version (Apple only).
#   uv sync --all-extras && scripts/export.sh
set -eu
cd "$(dirname "$0")/.."
for name in rubert-tiny2 rubert-base xlm-r-base; do
  uv run python -m runlu.export onnx "models/$name-p100-s0"
done
uv run python -m runlu.export merge models/qwen3-0.6b-lora-p100-s0 models/qwen3-merged
if [ "$(uname)" = Darwin ]; then
  uv run python -m runlu.export mlx models/qwen3-merged models/qwen3-mlx-4bit --bits 4
fi
