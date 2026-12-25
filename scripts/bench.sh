#!/usr/bin/env bash
# Every latency row, one engine after another. Run it alone on the machine.
#   scripts/bench.sh          all rows
#   LIMIT=60 scripts/bench.sh a quick check of every engine that writes nothing
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs
VLLM_PYTHON=${VLLM_PYTHON:-/opt/homebrew/opt/vllm-metal/libexec/bin/python}
row() { # name engine folder device
  local python="uv run python" log="results/logs/bench-$1.log"
  [ "$2" = lora-vllm ] && python=$VLLM_PYTHON
  [ -z "${LIMIT:-}" ] && [ -f "results/bench/$1.json" ] && return
  PYTHONPATH=src $python -m runlu.bench --name "$1" --engine "$2" --folder "models/$3" \
    --device "$4" ${LIMIT:+--limit "$LIMIT"} >"$log" 2>&1 || echo "FAILED bench $1"
  echo "$1 $(grep -E '"(p50_ms|p95_ms|requests_per_second|peak_memory_gib|swapped)' "$log" | tr -d '\n ')"
}
for name in ${ENCODERS:-rubert-tiny2 rubert-base xlm-r-base}; do
  row "$name-mps" encoder-torch "$name-p100-s0" mps
  row "$name-cpu" encoder-torch "$name-p100-s0" cpu
  row "$name-onnx-int8-cpu" encoder-onnx-int8 "$name-p100-s0" cpu
done
row qwen3-0.6b-lora-mps lora-torch qwen3-merged mps
row qwen3-0.6b-lora-mlx-4bit lora-mlx qwen3-mlx-4bit mps
row qwen3-0.6b-lora-vllm lora-vllm qwen3-merged mps
