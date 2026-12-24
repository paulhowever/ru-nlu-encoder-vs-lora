#!/usr/bin/env bash
# Tuning with an equal budget: three learning rates per model, 10% of train, seed 0, dev only.
# RUNNER is an optional prefix for every run (for example a lock on a shared GPU).
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs
one() { # config rate
  local log="results/logs/sweep-$1-lr$2.log"
  ${RUNNER:-} uv run python -m runlu.run --config "configs/$1.yaml" --fraction 0.1 \
    --sweep-lr "$2" >"$log" 2>&1 || echo "FAILED $1 $2"
  tail -n 1 "$log"
}
for lr in 5e-5 1e-4 3e-4; do one rubert-tiny2 "$lr"; done
for lr in 1e-4 2e-4 5e-4; do one qwen3-0.6b-lora "$lr"; done
for lr in 2e-5 3e-5 5e-5; do one rubert-base "$lr"; done
for lr in 2e-5 3e-5 5e-5; do one xlm-r-base "$lr"; done
