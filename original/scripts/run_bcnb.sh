#!/usr/bin/env bash
# Portable version of the BCNB v4 inference command. One process per shard.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

export BCNB_EXACT_IDS=1
num_shards=${NUM_SHARDS:-1}
shard_id=${SHARD_ID:-0}
if [[ ! $num_shards =~ ^[1-9][0-9]*$ || ! $shard_id =~ ^(0|[1-9][0-9]*)$ ]] || (( shard_id >= num_shards )); then
    echo "Use 0 <= SHARD_ID < NUM_SHARDS" >&2
    exit 1
fi
"$python_bin" "$original_dir/main_bcnb_v2.py" "${common[@]}" \
    --dataset_name bcnb --open_ended_cancer_prior \
    --num_shards "$num_shards" --shard_id "$shard_id" \
    --save_dir "$results/bcnb-$num_shards-shards/shard-$shard_id"
