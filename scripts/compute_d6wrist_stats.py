"""Compute 00108 norm stats for delta mask [6, -1, 6, -1, -1, -1].

Writes only to the yaml assets dir. Does not touch the dataset-root norm_stats.json.
"""
import pathlib
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, "scripts")

import openpi.shared.normalize as normalize
import openpi.transforms as transforms
from compute_norm_stats import (
    _load_lerobot_stats,
    create_rlds_dataloader,
    create_torch_dataloader,
)
from train_from_yaml import load_train_config

YAML = pathlib.Path("configs/train_pi05_ppu8_00108_rgb_d6wrist.yaml")
OUT = pathlib.Path("/workspace/openpi/assets/00108_rgb_d6wrist")


def main() -> None:
    config, _framework = load_train_config(YAML)
    dims = tuple(int(x) for x in config.data.delta_action_dims)
    if dims != (6, -1, 6, -1, -1, -1):
        raise SystemExit(f"unexpected delta_action_dims {dims}")
    if bool(getattr(config.data, "interleave_grippers", False)):
        raise SystemExit("interleave_grippers must be false for this mask")
    mask = transforms.make_bool_mask(*dims)
    print(f"delta_action_dims={dims} mask={mask} len={len(mask)}")
    if len(mask) != 16:
        raise SystemExit(f"mask length {len(mask)} != 16")

    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id is None:
        raise SystemExit("missing repo_id")
    dataset_root = pathlib.Path(data_config.repo_id)
    root_stats = dataset_root / "norm_stats.json"
    root_before = root_stats.read_bytes() if root_stats.is_file() else None

    repack_transform = None
    if data_config.repack_transforms:
        for transform in data_config.repack_transforms.inputs:
            if isinstance(transform, transforms.RepackTransform):
                repack_transform = transform
                break
    existing_stats = _load_lerobot_stats(dataset_root, repack_transform) or {}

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
    print(f"num_batches={num_batches}")

    keys = ["state", "actions"]
    running = {key: normalize.RunningStats() for key in keys}
    for batch in tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            if key in batch:
                running[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in running.items()}
    for key, value in existing_stats.items():
        if key not in {"state", "actions"}:
            norm_stats[key] = value
            print(f"Copied stats for key: {key}")

    actions = norm_stats["actions"]
    mean = np.asarray(actions.mean).reshape(-1)
    print("action_mean16", " ".join(f"{v:.4f}" for v in mean[:16]))

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing stats to: {OUT / 'norm_stats.json'}")
    normalize.save(OUT, norm_stats)

    if root_stats.is_file():
        root_after = root_stats.read_bytes()
        if root_before != root_after:
            raise SystemExit("dataset root norm_stats.json changed; refusing to continue")
    print("ROOT_STATS_UNCHANGED")
    print("STATS_OK")


if __name__ == "__main__":
    main()
