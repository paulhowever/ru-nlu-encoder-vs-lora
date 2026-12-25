#!/usr/bin/env bash
# Tuning by one rule for every model: three learning rates, then more points beyond the edge while
# the best one sits there (four at most). 10% of train, seed 0, dev only.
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
extend() { # config
  local lr
  for _ in 1 2 3 4; do
    lr=$(uv run python -m runlu.next_rate "$1")
    [ -n "$lr" ] || return 0
    one "$1" "$lr"
  done
  echo "$1: the best rate may still be at the edge"
}
# How long to train on a small share: the length in use, twice and four times it, then the same
# edge rule. A share of 1% was first given lengths by hand; this checks them for every model alike.
#   scripts/sweep.sh lengths <config> <share> <epochs in use>
#   scripts/sweep.sh length <config> <share> <epochs>       one point
length() { # config share epochs
  local log="results/logs/length-$1-$2-ep$3.log"
  ${RUNNER:-} uv run python -m runlu.run --config "configs/$1.yaml" --fraction "$2" \
    --sweep-epochs "$3" >"$log" 2>&1 || echo "FAILED $1 $2 $3"
  tail -n 1 "$log"
}
lengths() {
  local n
  for n in "$3" $(($3 * 2)) $(($3 * 4)); do length "$1" "$2" "$n"; done
  for _ in 1 2; do
    n=$(uv run python -m runlu.next_rate "$1" --epochs "$2")
    [ -n "$n" ] || return 0
    length "$1" "$2" "$n"
  done
}
if [ "${1:-}" = length ]; then length "$2" "$3" "$4"; exit; fi
if [ "${1:-}" = lengths ]; then lengths "$2" "$3" "$4"; exit; fi
if [ "${1:-}" = extend ]; then extend "$2"; exit; fi
for lr in 5e-5 1e-4 3e-4; do one rubert-tiny2 "$lr"; done
for lr in 1e-4 2e-4 5e-4; do one qwen3-0.6b-lora "$lr"; done
for lr in 2e-5 3e-5 5e-5; do one rubert-base "$lr"; done
for lr in 2e-5 3e-5 5e-5; do one xlm-r-base "$lr"; done
for name in rubert-tiny2 qwen3-0.6b-lora rubert-base xlm-r-base; do extend "$name"; done
