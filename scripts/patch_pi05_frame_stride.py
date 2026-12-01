#!/usr/bin/env python3
"""π0.5：原生 Hz 上用 data.frame_stride 抽帧，不再依赖离线 fps5/fps10 目录。

幂等。会改 openpi 树里的：
  src/openpi/training/data_loader.py
  src/openpi/training/config.py

YAML 例（读 15Hz 原数据，stride 3 → 帧 0,3,6,... = 5Hz）：

    data:
      repo_id: /path/to/00091_..._yj_21
      frame_stride: 3

已经在跑的进程不会热加载。

    python3 scripts/patch_pi05_frame_stride.py /path/to/openpi-jiangsuan
    python3 scripts/patch_pi05_frame_stride.py /path/to/openpi-jiangsuan --check
"""
from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "class IndexedSubset("

INDEXED_SUBSET = '''
class IndexedSubset(Dataset[T_co]):
    """Keep a fixed list of source indices. Used for data.frame_stride."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self._dataset = dataset
        self._indices = list(indices)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._dataset[self._indices[index.__index__()]]

    def __len__(self) -> int:
        return len(self._indices)


'''

OLD_CREATE = '''    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:'''

# Local tree already has frame_stride on deltas but no IndexedSubset filter.
OLD_CREATE_PARTIAL = '''    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    stride = int(getattr(data_config, "frame_stride", 1))
    if stride < 1:
        raise ValueError(f"data.frame_stride must be >= 1, got {stride}")
    fps = float(dataset_meta.fps)
    if stride != 1:
        logging.info(
            "Action chunk frame_stride=%s on fps=%s (step %.6fs, frames 0,%s,%s,...)",
            stride,
            fps,
            stride / fps,
            stride,
            stride * 2,
        )
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [(t * stride) / fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:'''

NEW_CREATE = '''    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    stride = int(getattr(data_config, "frame_stride", 1))
    if stride < 1:
        raise ValueError(f"data.frame_stride must be >= 1, got {stride}")
    fps = float(dataset_meta.fps)
    if stride != 1:
        logging.info(
            "frame_stride=%s on fps=%s: keep frame_index %% %s == 0; "
            "action chunk frames 0,%s,%s,...",
            stride,
            fps,
            stride,
            stride,
            stride * 2,
        )
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [(t * stride) / fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        },
    )
    if stride > 1:
        frame_index = np.asarray(dataset.hf_dataset["frame_index"])
        keep = np.flatnonzero((frame_index % stride) == 0).tolist()
        logging.info(
            "frame_stride=%s keeps %s/%s samples",
            stride,
            len(keep),
            len(dataset),
        )
        dataset = IndexedSubset(dataset, keep)

    if data_config.prompt_from_task:'''

OLD_DATACONFIG = '''    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False'''

NEW_DATACONFIG = '''    action_sequence_keys: Sequence[str] = ("actions",)

    # Action chunk / sample step in source frames. 1 = consecutive.
    # 15 Hz with stride 3 keeps frames 0,3,6,... (5 Hz). YAML: data.frame_stride: 3
    frame_stride: int = 1

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False'''

OLD_ALOHA_FIELD = '''    # make_bool_mask(*delta_action_dims). Aloha14D:(6,-1,6,-1) TongBot16D:(7,7,-1,-1)
    # YAML: data.delta_action_dims: [7, 7, -1, -1]
    delta_action_dims: Sequence[int] = (6, -1, 6, -1)

    # Repack transforms.'''

NEW_ALOHA_FIELD = '''    # make_bool_mask(*delta_action_dims). Aloha14D:(6,-1,6,-1) TongBot16D:(7,7,-1,-1)
    # YAML: data.delta_action_dims: [7, 7, -1, -1]
    delta_action_dims: Sequence[int] = (6, -1, 6, -1)
    # Source-frame step. YAML: data.frame_stride: 3 → native 15 Hz as 5 Hz.
    frame_stride: int = 1

    # Repack transforms.'''

OLD_ALOHA_RETURN = '''        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            prompt_from_task=self.prompt_from_task,
            prompt_from_subtask=self.prompt_from_subtask,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaPoseDataConfig(DataConfigFactory):'''

NEW_ALOHA_RETURN = '''        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            prompt_from_task=self.prompt_from_task,
            prompt_from_subtask=self.prompt_from_subtask,
            frame_stride=int(self.frame_stride),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaPoseDataConfig(DataConfigFactory):'''


def _once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        if new in text:
            return text
        raise SystemExit(f"patch anchor missing: {label}")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"patch anchor {label} matched {count} times")
    return text.replace(old, new, 1)


def patch_data_loader(text: str) -> str:
    if MARKER not in text:
        anchor = "class TransformedDataset(Dataset[T_co]):"
        if anchor not in text:
            raise SystemExit("data_loader.py has no TransformedDataset")
        # Insert IndexedSubset after TransformedDataset class body ends
        # (before IterableTransformedDataset).
        end = "class IterableTransformedDataset(IterableDataset[T_co]):"
        if end not in text:
            raise SystemExit("data_loader.py has no IterableTransformedDataset")
        text = text.replace(end, INDEXED_SUBSET + end, 1)
    if NEW_CREATE in text:
        return text
    if OLD_CREATE_PARTIAL in text:
        return _once(text, OLD_CREATE_PARTIAL, NEW_CREATE, "create_torch_dataset partial")
    return _once(text, OLD_CREATE, NEW_CREATE, "create_torch_dataset")


def patch_config(text: str) -> str:
    # DataConfig
    data_cfg = text.split("class DataConfig", 1)
    if len(data_cfg) < 2:
        raise SystemExit("config.py has no DataConfig")
    head, rest = data_cfg[0], data_cfg[1]
    data_body = rest.split("class ", 1)[0]
    if "frame_stride: int = 1" not in data_body:
        text = _once(text, OLD_DATACONFIG, NEW_DATACONFIG, "DataConfig.frame_stride")
    # LeRobotAlohaDataConfig factory
    if "class LeRobotAlohaDataConfig" not in text:
        raise SystemExit("config.py has no LeRobotAlohaDataConfig")
    factory = text.split("class LeRobotAlohaDataConfig", 1)[1].split(
        "class LeRobotAlohaPoseDataConfig", 1
    )[0]
    if "frame_stride: int = 1" not in factory:
        text = _once(text, OLD_ALOHA_FIELD, NEW_ALOHA_FIELD, "LeRobotAlohaDataConfig.frame_stride")
    if "frame_stride=int(self.frame_stride)" not in factory and "frame_stride=int(self.frame_stride)" not in text:
        text = _once(text, OLD_ALOHA_RETURN, NEW_ALOHA_RETURN, "LeRobotAlohaDataConfig.create")
    elif "frame_stride=int(self.frame_stride)" not in text.split("class LeRobotAlohaDataConfig", 1)[1].split(
        "class LeRobotAlohaPoseDataConfig", 1
    )[0]:
        text = _once(text, OLD_ALOHA_RETURN, NEW_ALOHA_RETURN, "LeRobotAlohaDataConfig.create")
    return text


def apply_tree(root: Path, check: bool) -> str:
    if root.name.endswith(".py"):
        raise SystemExit(f"pass the openpi tree root, not {root}")
    dl = root / "src/openpi/training/data_loader.py"
    cfg = root / "src/openpi/training/config.py"
    if not dl.is_file() or not cfg.is_file():
        raise SystemExit(f"missing {dl} or {cfg}")
    dl_text = dl.read_text(encoding="utf-8")
    cfg_text = cfg.read_text(encoding="utf-8")
    new_dl = patch_data_loader(dl_text)
    new_cfg = patch_config(cfg_text)
    changed = new_dl != dl_text or new_cfg != cfg_text
    ok = (
        MARKER in new_dl
        and "frame_stride=%s keeps" in new_dl
        and "frame_stride: int = 1" in new_cfg
        and "frame_stride=int(self.frame_stride)" in new_cfg
    )
    if check:
        if changed or not ok:
            raise SystemExit(f"MISSING frame_stride downsample: {root}")
        return f"OK frame_stride downsample {root}"
    if not changed:
        if not ok:
            raise SystemExit(f"incomplete frame_stride patch: {root}")
        return f"OK already patched {root}"
    if new_dl != dl_text:
        bak = dl.with_suffix(dl.suffix + ".pre-framestride.bak")
        if not bak.exists():
            bak.write_text(dl_text, encoding="utf-8")
        dl.write_text(new_dl, encoding="utf-8")
    if new_cfg != cfg_text:
        bak = cfg.with_suffix(cfg.suffix + ".pre-framestride.bak")
        if not bak.exists():
            bak.write_text(cfg_text, encoding="utf-8")
        cfg.write_text(new_cfg, encoding="utf-8")
    return f"PATCHED {root}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(apply_tree(args.root, args.check))


if __name__ == "__main__":
    main()
