#!/usr/bin/env bash
# Every training run of the results table. A run that already has a row is skipped.
#   scripts/train.sh <config name> <share of train> <seed>...
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs
config=$1 share=$2
shift 2
for seed in "$@"; do
  log="results/logs/$config-$share-s$seed.log"
  ${RUNNER:-} uv run python -m runlu.run --config "configs/$config.yaml" --fraction "$share" \
    --seed "$seed" >"$log" 2>&1 || echo "FAILED $config $share $seed"
  tail -n 1 "$log"
done
