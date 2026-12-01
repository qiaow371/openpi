#!/usr/bin/env python3
"""Idempotent: TongBot 16D [左7|右7|左爪|右爪] → 训练槽 [左7|左爪|右7|右爪].

YAML:
  data.interleave_grippers: true
  data.delta_action_dims: [7, -1, 7, -1]
  data.image_keys: [cam_mid, cam_left, cam_right]   # 00108 这种键名

不改默认 [7, 7, -1, -1] 的开训。探针维名在 interleave 时改成 L1..L7 Lgrip R1..R7 Rgrip。
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

TRANSFORMS = REPO / "src/openpi/transforms.py"
CONFIG = REPO / "src/openpi/training/config.py"
TRAIN = REPO / "scripts/train_pytorch.py"
STATS = REPO / "scripts/compute_norm_stats_yaml.py"

REORDER_CLASS = '''
# TongBot storage [L0..L6, R0..R6, LG, RG] <-> train slots [L0..L6, LG, R0..R6, RG].
TONG_TO_INTERLEAVED = (0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15)
INTERLEAVED_TO_TONG = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 7, 15)


@dataclasses.dataclass(frozen=True)
class ReorderActionDims(DataTransformFn):
    """Permute the last axis of state and actions. Pad dims past len(perm) stay put."""

    perm: tuple[int, ...]

    def __call__(self, data: DataDict) -> DataDict:
        idx = np.asarray(self.perm, dtype=np.int64)
        n = int(idx.shape[0])
        for key in ("state", "actions"):
            if key not in data:
                continue
            arr = np.asarray(data[key])
            if arr.shape[-1] < n:
                raise ValueError(f"{key} last dim {arr.shape[-1]} < perm {n}")
            if arr.shape[-1] == n:
                data[key] = arr[..., idx]
            else:
                data[key] = np.concatenate([arr[..., idx], arr[..., n:]], axis=-1)
        return data


'''

FIELD = '''    delta_action_dims: Sequence[int] = (6, -1, 6, -1)
    # YAML: data.interleave_grippers: true
    # 落盘 [左7|右7|左爪|右爪] 重排成 [左7|左爪|右7|右爪]，再配 delta_action_dims [7, -1, 7, -1]。
    interleave_grippers: bool = False
    # YAML: data.image_keys: [observation.images.cam_mid, observation.images.cam_left, observation.images.cam_right]
    # 空则沿用 TrainConfig 里的 repack（front/left/right）。
    image_keys: Sequence[str] | None = None
'''

FIELD_OLD = '''    delta_action_dims: Sequence[int] = (6, -1, 6, -1)
'''

DELTA_OLD = '''        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(
                *[int(x) for x in self.delta_action_dims]
            )
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
'''

DELTA_NEW = '''        if self.image_keys:
            if len(self.image_keys) != 3:
                raise ValueError(f"image_keys 需要 3 个（base, left, right），得到 {self.image_keys}")
            base_key, left_key, right_key = (str(x) for x in self.image_keys)
            data_transforms = _transforms.Group(
                inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
                outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
            )
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "base_0_rgb": base_key,
                                "left_wrist_0_rgb": left_key,
                                "right_wrist_0_rgb": right_key,
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            )
        else:
            repack_transforms = self.repack_transforms
        if self.interleave_grippers:
            data_transforms = data_transforms.push(
                inputs=[_transforms.ReorderActionDims(_transforms.TONG_TO_INTERLEAVED)],
                outputs=[_transforms.ReorderActionDims(_transforms.INTERLEAVED_TO_TONG)],
            )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(
                *[int(x) for x in self.delta_action_dims]
            )
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
'''

REPLACE_REPACK = '''        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            prompt_from_task=self.prompt_from_task,
            prompt_from_subtask=self.prompt_from_subtask,
            frame_stride=int(self.frame_stride),
            target_fps=self.target_fps,
        )
'''
REPLACE_REPACK_NEW = '''        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            prompt_from_task=self.prompt_from_task,
            prompt_from_subtask=self.prompt_from_subtask,
            frame_stride=int(self.frame_stride),
            target_fps=self.target_fps,
        )
'''

LAYOUT_FN = '''
_JOINT_IDX = list(range(14))
_GRIP_IDX = [14, 15]


def _set_action_dim_layout(config) -> None:
    """interleave_grippers 时维名是 [左7|左爪|右7|右爪]，关节/夹爪分组跟着变。"""
    global DIM_NAMES, _TB_DIM_NAMES, _JOINT_IDX, _GRIP_IDX
    data = getattr(config, "data", None)
    if not bool(getattr(data, "interleave_grippers", False)):
        return
    names = [f"L{j}" for j in range(1, 8)] + ["Lgrip"] + [f"R{j}" for j in range(1, 8)] + ["Rgrip"]
    DIM_NAMES = names
    _TB_DIM_NAMES = names
    _JOINT_IDX = list(range(0, 7)) + list(range(8, 15))
    _GRIP_IDX = [7, 15]
    logging.info("action dim layout interleave names=%s", " ".join(names))


'''

DIM_ANCHOR = '''DIM_NAMES = [f"L{j}" for j in range(1, 8)] + [f"R{j}" for j in range(1, 8)] + ["Lgrip", "Rgrip"]
REAL_DIM = 16
'''

TRAIN_LOOP_OLD = '''def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
'''
TRAIN_LOOP_NEW = '''def train_loop(config: _config.TrainConfig):
    _set_action_dim_layout(config)
    use_ddp, local_rank, device = setup_ddp()
'''

GROUP_OLD = '''        writer.add_scalar("Action loss group/joints", float(dim[:14].mean()), step)
        writer.add_scalar("Action loss group/gripper", float(dim[14:16].mean()), step)
'''
GROUP_NEW = '''        writer.add_scalar("Action loss group/joints", float(dim[np.asarray(_JOINT_IDX)].mean()), step)
        writer.add_scalar("Action loss group/gripper", float(dim[np.asarray(_GRIP_IDX)].mean()), step)
'''

PROBE_GROUP_OLD = '''        "group_joints": round(float(dim[:14].mean()), 5) if dim.size >= 14 else None,
        "group_gripper": round(float(dim[14:16].mean()), 5) if dim.size >= 16 else None,
'''
PROBE_GROUP_NEW = '''        "group_joints": round(float(dim[np.asarray(_JOINT_IDX)].mean()), 5) if dim.size >= 16 else None,
        "group_gripper": round(float(dim[np.asarray(_GRIP_IDX)].mean()), 5) if dim.size >= 16 else None,
        "dim_names": list(DIM_NAMES[: int(dim.size)]),
'''

STATS_SRC = '''#!/usr/bin/env python3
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
'''


def _once(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"[skip] {label}")
        return
    if old not in text:
        raise SystemExit(f"[miss] {label} anchor not in {path}")
    if text.count(old) != 1:
        raise SystemExit(f"[ambig] {label} count={text.count(old)} in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {label}")


def main() -> None:
    for path in (TRANSFORMS, CONFIG, TRAIN):
        if not path.is_file():
            raise SystemExit(f"missing {path}")
    t = TRANSFORMS.read_text(encoding="utf-8")
    if "class ReorderActionDims" not in t:
        anchor = "@dataclasses.dataclass(frozen=True)\nclass DeltaActions(DataTransformFn):"
        if anchor not in t:
            raise SystemExit("DeltaActions anchor missing")
        TRANSFORMS.write_text(t.replace(anchor, REORDER_CLASS + anchor, 1), encoding="utf-8")
        print("[ok] ReorderActionDims")
    else:
        print("[skip] ReorderActionDims")

    cfg = CONFIG.read_text(encoding="utf-8")
    if "interleave_grippers" not in cfg:
        _once(CONFIG, FIELD_OLD, FIELD, "interleave field")
    else:
        print("[skip] interleave field")
    cfg = CONFIG.read_text(encoding="utf-8")
    if "ReorderActionDims" not in cfg:
        _once(CONFIG, DELTA_OLD, DELTA_NEW, "create() reorder")
        _once(CONFIG, REPLACE_REPACK, REPLACE_REPACK_NEW, "repack_transforms var")
    else:
        print("[skip] create() reorder")

    train = TRAIN.read_text(encoding="utf-8")
    if "_set_action_dim_layout" not in train:
        _once(TRAIN, DIM_ANCHOR, DIM_ANCHOR + LAYOUT_FN, "layout helper")
        _once(TRAIN, TRAIN_LOOP_OLD, TRAIN_LOOP_NEW, "train_loop hook")
        _once(TRAIN, GROUP_OLD, GROUP_NEW, "joint/gripper groups")
    else:
        print("[skip] layout helper")
    train = TRAIN.read_text(encoding="utf-8")
    if PROBE_GROUP_NEW not in train:
        _once(TRAIN, PROBE_GROUP_OLD, PROBE_GROUP_NEW, "jsonl groups")
    else:
        print("[skip] jsonl groups")

    if not STATS.is_file():
        STATS.write_text(STATS_SRC, encoding="utf-8")
        print(f"[ok] {STATS.name}")
    else:
        print(f"[skip] {STATS.name}")
    print(f"patched {REPO}")


if __name__ == "__main__":
    main()
