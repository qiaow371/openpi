#!/usr/bin/env python3
"""Norm stats from a train YAML, written to data.assets.assets_dir.

Does not touch the dataset root norm_stats.json.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import tqdm

import openpi.shared.normalize as normalize
from compute_norm_stats import create_rlds_dataloader, create_torch_dataloader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-yaml", type=pathlib.Path, required=True)
    train_yaml = parser.parse_args().train_yaml
    scripts_dir = pathlib.Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from train_from_yaml import load_train_config

    config, _ = load_train_config(train_yaml)
    data_config = config.data.create(config.assets_dirs, config.model)
    assets = getattr(config.data, "assets", None)
    assets_dir = getattr(assets, "assets_dir", None) if assets is not None else None
    if not assets_dir:
        raise SystemExit("YAML data.assets.assets_dir is required")
    output_path = pathlib.Path(assets_dir)
    if data_config.repo_id is None:
        raise SystemExit("repo_id is required")
    dataset_root = pathlib.Path(data_config.repo_id).resolve()
    if output_path.resolve() == dataset_root:
        raise SystemExit(f"refuse to overwrite dataset stats at {dataset_root}")

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, None
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config,
            config.model.action_horizon,
            config.batch_size,
            config.model,
            config.num_workers,
            None,
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            if key in batch:
                stats[key].update(np.asarray(batch[key]))
    norm_stats = {key: stats[key].get_statistics() for key in keys}
    print(f"Writing stats to: {output_path / 'norm_stats.json'}")
    normalize.save(output_path, norm_stats)
    actions = norm_stats["actions"]
    names = "L1 L2 L3 L4 L5 L6 L7 LG R1 R2 R3 R4 R5 R6 R7 RG".split()
    if not bool(getattr(config.data, "interleave_grippers", False)):
        names = "L1 L2 L3 L4 L5 L6 L7 R1 R2 R3 R4 R5 R6 R7 LG RG".split()
    for i, name in enumerate(names):
        mean = float(actions.mean[i])
        q1 = float(actions.q01[i])
        q9 = float(actions.q99[i])
        print(f"{i:2d} {name:3} mean={mean:8.3f} [{q1:8.3f},{q9:8.3f}]")


if __name__ == "__main__":
    main()
