#!/bin/bash
set -eu
rank_dir=/workspace/openpi/pen72_delta20_20261208/rank_cache/rank_${LOCAL_RANK}
mkdir -p "$rank_dir/cache" "$rank_dir/.rtccache"
export XDG_CACHE_HOME="$rank_dir/cache"
export OPENPI_DATA_HOME=/root/.cache/openpi
if [[ -d /root/.rtccache && ! -e "$rank_dir/.rtccache_seeded" ]]; then
    cp -a /root/.rtccache/. "$rank_dir/.rtccache/"
    touch "$rank_dir/.rtccache_seeded"
fi
export HF_HOME=/root/.cache/huggingface
export HF_DATASETS_CACHE=/root/.cache/huggingface/datasets
export HF_HUB_CACHE=/root/.cache/huggingface/hub
export HOME="$rank_dir"
exec /usr/local/bin/python3 "$@"
