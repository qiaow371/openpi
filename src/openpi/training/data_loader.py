from collections.abc import Iterator, Sequence
import json
import logging
import math
import multiprocessing
import os
import pathlib
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
try:
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
except ModuleNotFoundError:
    import lerobot.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
from openpi.training.episode_frame_cache import install_episode_frame_cache
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)



class IndexedSubset(Dataset[T_co]):
    """Keep a fixed list of source indices. Used for data.frame_stride."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self._dataset = dataset
        self._indices = list(indices)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._dataset[self._indices[index.__index__()]]

    def __len__(self) -> int:
        return len(self._indices)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def inspect_subtask_sidecar(repo_id: str | None) -> dict:
    """Coverage of AgiBot-style ``action_config`` sidecar next to a LeRobot repo."""
    out: dict = {
        "sidecar": None,
        "annotated_episodes": 0,
        "total_episodes": None,
        "spans": 0,
    }
    if not repo_id or repo_id == "fake":
        return out
    root = pathlib.Path(repo_id)
    meta = root / "meta"
    if not meta.is_dir():
        return out
    info = meta / "info.json"
    if info.is_file():
        import json

        try:
            out["total_episodes"] = json.loads(info.read_text()).get("total_episodes")
        except Exception:
            pass
    sidecar = None
    for name in ("episodes_detailed_task.jsonl", "subtask_spans.jsonl"):
        cand = meta / name
        if cand.is_file():
            sidecar = cand
            break
    if sidecar is None:
        return out
    out["sidecar"] = str(sidecar)
    import json

    eps: set[int] = set()
    n_spans = 0
    with sidecar.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "action_config" in obj:
                ep = int(obj.get("episode_index", obj.get("episode_id", 0)))
                eps.add(ep)
                n_spans += len(obj["action_config"])
            else:
                eps.add(int(obj["episode_index"]))
                n_spans += 1
    out["annotated_episodes"] = len(eps)
    out["spans"] = n_spans
    return out



def _episode_index_list(dataset) -> list[int]:
    """Episode id per dataset index.

    With target_fps, dataset length is the downsampled count and
    ``_sample_indices`` maps those positions back to native hf rows.
    """
    hf = getattr(dataset, "hf_dataset", None)
    if hf is None:
        raise TypeError("episode split needs a LeRobot dataset with hf_dataset")
    column = hf["episode_index"]
    if hasattr(column, "to_pylist"):
        values = column.to_pylist()
    else:
        values = list(column)
    sample_indices = getattr(dataset, "_sample_indices", None)
    if sample_indices is not None:
        try:
            picked = [int(values[int(i)]) for i in sample_indices]
        except IndexError as exc:
            raise RuntimeError(
                f"target_fps sample index outside episode_index length {len(values)}"
            ) from exc
        if len(picked) != len(dataset):
            raise RuntimeError(
                f"target_fps kept {len(picked)} rows but dataset length is {len(dataset)}"
            )
        return picked
    if len(values) != len(dataset):
        raise RuntimeError(
            f"episode_index length {len(values)} != dataset length {len(dataset)}; "
            "val split could not see the downsampled index map"
        )
    return [int(v) for v in values]

def load_episode_split(repo_id: str, val_ratio: float, seed: int) -> tuple[set[int], set[int]]:
    """Read <repo>/meta/episode_split.json. Ratio and seed must match the file."""
    meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    path = pathlib.Path(meta.root) / "meta" / "episode_split.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"data.val_ratio={val_ratio} requires {path}. Write train_episodes and val_episodes first."
        )
    spec = json.loads(path.read_text(encoding="utf-8"))
    file_ratio = float(spec["val_ratio"])
    file_seed = int(spec["seed"])
    if abs(file_ratio - float(val_ratio)) > 1e-9 or file_seed != int(seed):
        raise ValueError(
            f"{path} is val_ratio={file_ratio} seed={file_seed}, config asks val_ratio={val_ratio} seed={seed}"
        )
    train_ids = {int(x) for x in spec["train_episodes"]}
    val_ids = {int(x) for x in spec["val_episodes"]}
    if not train_ids or not val_ids:
        raise ValueError(f"{path} has an empty train or val episode list")
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"{path} train/val overlap, e.g. {sorted(overlap)[:8]}")
    return train_ids, val_ids


def _apply_episode_split(dataset, data_config: _config.DataConfig, split: str):
    ratio = float(getattr(data_config, "val_ratio", 0.0) or 0.0)  # yaml data.val_ratio; 0 trains every episode
    if ratio <= 0 or split not in {"train", "val"}:
        return dataset
    if ratio >= 1:
        raise ValueError(f"data.val_ratio must be in (0, 1), got {ratio}")
    seed = int(getattr(data_config, "val_seed", 42))
    train_ids, val_ids = load_episode_split(data_config.repo_id, ratio, seed)
    allow = train_ids if split == "train" else val_ids
    episodes = _episode_index_list(dataset)
    present = set(episodes)
    missing = allow - present
    if missing:
        raise ValueError(f"split={split} missing {len(missing)} episodes, e.g. {sorted(missing)[:8]}")
    indices = [i for i, ep in enumerate(episodes) if ep in allow]
    if not indices:
        raise ValueError(f"split={split} selected 0 frames")
    logging.info(
        "episode split=%s keep %s/%s frames from %s episodes (val_ratio=%s seed=%s train=%s val=%s)",
        split,
        len(indices),
        len(episodes),
        len(allow),
        ratio,
        seed,
        len(train_ids),
        len(val_ids),
    )
    return IndexedSubset(dataset, indices)


def epoch_batches_for_split(config: _config.TrainConfig, split: str, world_size: int) -> int:
    """Batches per rank for one pass, matching DistributedSampler(drop_last=True) and DataLoader(drop_last=True)."""
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = create_torch_dataset(
        data_config, config.model.action_horizon, config.model, split=split
    )
    n = len(dataset)
    world = max(1, int(world_size))
    local_bs = config.batch_size // world
    if world > 1 and n % world != 0:
        per_rank = math.floor((n - world) / world)
    else:
        per_rank = n // world
    batches = per_rank // local_bs
    logging.info(
        "split=%s frames=%s world=%s per_rank=%s local_batch=%s batches=%s",
        split,
        n,
        world,
        per_rank,
        local_bs,
        batches,
    )
    if batches < 1:
        raise ValueError(f"split={split} has no full batch: frames={n} world={world} local_batch={local_bs}")
    return batches


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    *,
    split: str = "train",
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    stride = int(getattr(data_config, "frame_stride", 1))
    if stride < 1:
        raise ValueError(f"data.frame_stride must be >= 1, got {stride}")
    source_fps = float(dataset_meta.fps)
    raw_target = getattr(data_config, "target_fps", None)
    if raw_target is not None:
        target_fps = float(raw_target)
    elif stride > 1:
        target_fps = source_fps / float(stride)
    else:
        target_fps = None
    if target_fps is not None and target_fps <= 0:
        raise ValueError(f"data.target_fps must be > 0, got {target_fps}")
    if target_fps is not None and abs(target_fps - source_fps) < 1e-9:
        target_fps = None
    effective_fps = float(target_fps) if target_fps is not None else source_fps
    raw_delay = getattr(data_config, "action_delay_sec", 0.2)
    delay_sec = 0.2 if raw_delay is None else float(raw_delay)
    if delay_sec < 0:
        raise ValueError(f"data.action_delay_sec must be >= 0, got {delay_sec}")
    delay_steps = int(round(delay_sec * effective_fps))
    if not math.isclose(delay_steps / effective_fps, delay_sec, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Action delay is not exactly representable at effective FPS")
    logging.info(
        "action_delay_sec=%s fps=%s -> %s steps; obs at t, action[0] at t+%s",
        delay_sec,
        effective_fps,
        delay_steps,
        delay_steps,
    )
    if target_fps is not None:
        logging.info(
            "target_fps=%s on source_fps=%s: sample k → source round(k*%s/%s); "
            "action chunk at target rate",
            target_fps,
            source_fps,
            source_fps,
            target_fps,
        )
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [(t + delay_steps) / effective_fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        },
        target_fps=target_fps,
    )
    dataset = install_episode_frame_cache(dataset)
    if bool(getattr(data_config, "use_visual_memory", False)) or bool(
        getattr(data_config, "use_proprioceptive_memory", False)
    ):
        from openpi.training.mem_history import MemoryFrames

        dataset = MemoryFrames(
            dataset,
            frames=int(getattr(data_config, "memory_frames", 6) or 6),
            stride_sec=float(getattr(data_config, "memory_stride_sec", 1.0) or 1.0),
        )
        logging.info(
            "memory frames=%s stride=%s source frames (%.3fs) at source_fps=%s",
            dataset.frames,
            dataset.stride,
            dataset.stride / dataset.fps,
            dataset.fps,
        )
    raw_dataset = dataset
    dataset = _apply_episode_split(dataset, data_config, split)
    # Keep every in-episode frame, including the tail. LeRobot clips an action
    # index past the episode to the last frame and sets action_is_pad. The
    # image and state stay on this frame, so the tail RGB is a training input.
    if action_horizon != 10 or not math.isclose(delay_sec, 0.2, abs_tol=1e-9):
        raise ValueError("rm03 PI0.5 requires horizon=10 and delay=+0.2s")
    eps = _episode_index_list(raw_dataset)
    frames = list(raw_dataset.hf_dataset["frame_index"])
    samples = getattr(raw_dataset, "_sample_indices", None)
    if samples is not None:
        frames = [frames[int(i)] for i in samples]
    lengths = _load_episode_lengths(data_config.repo_id)
    last_offset = delay_steps + action_horizon - 1
    inside = []
    tail = 0
    for i, (ep, fr) in enumerate(zip(eps, frames)):
        fr = int(fr)
        length = int(lengths[int(ep)])
        if 0 <= fr < length:
            inside.append(i)
            if fr + last_offset >= length:
                tail += 1
    allowed = set(inside)
    if isinstance(dataset, IndexedSubset):
        dataset = IndexedSubset(raw_dataset, [i for i in dataset._indices if i in allowed])
    else:
        dataset = IndexedSubset(raw_dataset, inside)
    logging.info(
        "rm03 anchors split=%s frames=%s tail_repeat_last=%s horizon=10 delay=0.2 offset=%s",
        split, len(dataset), tail, last_offset,
    )


    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    if getattr(data_config, "prompt_from_subtask", False):
        root = pathlib.Path(dataset_meta.root) / "meta"
        spans_file = None
        for name in ("episodes_detailed_task.jsonl", "subtask_spans.jsonl"):
            cand = root / name
            if cand.is_file():
                spans_file = cand
                break
        if spans_file is not None:
            cov = inspect_subtask_sidecar(str(dataset_meta.root))
            logging.info(
                "Loading AgiBot-style subtask prompts from %s (%s/%s episodes, %s spans)",
                spans_file,
                cov["annotated_episodes"],
                cov["total_episodes"],
                cov["spans"],
            )
            dataset = TransformedDataset(dataset, [_transforms.PromptFromSubtaskSpans.from_jsonl(spans_file)])
        else:
            logging.warning(
                "data.prompt_from_subtask=true but meta/episodes_detailed_task.jsonl missing; using global task only"
            )

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        filter_dict_path=data_config.filter_dict_path,
    )


def _camera_inputs(data_config, *, camera_drop: bool):
    inputs = data_config.data_transforms.inputs
    if camera_drop:
        return inputs
    return tuple(item for item in inputs if type(item).__name__ != "CameraDropProb")


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False, action_horizon: int = 0, camera_drop: bool = True) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    tfs = [*data_config.repack_transforms.inputs]
    ann = _load_annotation_segments(getattr(data_config, "repo_id", None))
    if ann:
        logging.info(
            "annotation loss groups: %s episodes from meta/subtask_segments.jsonl",
            len(ann),
        )
        tfs.append(AttachAnnotationSegments(ann, action_horizon))
    lengths = _load_episode_lengths(data_config.repo_id)
    if lengths:
        tfs.append(AttachEpisodePart(lengths))
    tfs += [
        *_camera_inputs(data_config, camera_drop=camera_drop),
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    return TransformedDataset(
        dataset,
        tfs,
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
    action_horizon: int = 0,
    camera_drop: bool = True,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    tfs = [*data_config.repack_transforms.inputs]
    ann = _load_annotation_segments(getattr(data_config, "repo_id", None))
    if ann:
        logging.info(
            "annotation loss groups: %s episodes from meta/subtask_segments.jsonl",
            len(ann),
        )
        tfs.append(AttachAnnotationSegments(ann, action_horizon))
    lengths = _load_episode_lengths(data_config.repo_id)
    if lengths:
        tfs.append(AttachEpisodePart(lengths))
    tfs += [
        *_camera_inputs(data_config, camera_drop=camera_drop),
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    return IterableTransformedDataset(
        dataset,
        tfs,
        is_batched=is_batched,
    )


class FilterByEpisode:
    """Keep only samples whose episode_index is in ``allow`` (used for offline val)."""

    def __init__(self, dataset, allow: set[int]):
        self._dataset = dataset
        self._idxs: list[int] = []
        for i in range(len(dataset)):
            sample = dataset[i]
            ep = sample.get("episode_index", sample.get("episode"))
            if ep is None:
                continue
            ep_i = int(ep.item()) if hasattr(ep, "item") else int(ep)
            if ep_i in allow:
                self._idxs.append(i)
        if not self._idxs:
            raise ValueError(f"FilterByEpisode: 0 frames in allowlist size={len(allow)}")

    def __getitem__(self, index):
        return self._dataset[self._idxs[index]]

    def __len__(self) -> int:
        return len(self._idxs)


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
    episode_allowlist: set[int] | None = None,
    split: str = "train",
    num_workers: int | None = None,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    from openpi.training.faktual import prepare, train_allowlist

    config = prepare(config)
    faktual_train = train_allowlist(config)
    if faktual_train is not None:
        episode_allowlist = (
            faktual_train
            if episode_allowlist is None
            else set(episode_allowlist) & faktual_train
        )
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers if num_workers is None else num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        episode_allowlist=episode_allowlist,
        split=split,
    )



def _flora_sample_weights(dataset_holder, data_config, split, framework):
    """Train-split anchor weights from FLORA subtasks. None keeps uniform sampling."""
    if framework != "pytorch" or split != "train":
        return None
    if getattr(data_config, "repo_id", None) in (None, "fake"):
        return None
    from openpi.training.flora_weights import RewardTaggedDataset, build_for_dataset, unwrap_index_chain

    dataset = dataset_holder[0]
    raw, chain = unwrap_index_chain(dataset)
    if not hasattr(raw, "hf_dataset") or not hasattr(raw, "delta_indices"):
        return None
    keys = list(getattr(data_config, "action_sequence_keys", ()) or ())
    deltas = raw.delta_indices or {}
    action_key = next((key for key in keys if key in deltas), keys[0] if keys else "action")
    rewards, sample_weights = build_for_dataset(raw, chain, len(dataset), action_key, split,
        schedule=getattr(data_config, "grip_weight_schedule", None),
        peak=getattr(data_config, "grip_peak_weight", None),
        radius=getattr(data_config, "grip_radius", None),
        hands=getattr(data_config, "grip_hands", None),
        plateau=getattr(data_config, "grip_plateau", None),
        left_radius=getattr(data_config, "grip_left_radius", None),
        right_radius=getattr(data_config, "grip_right_radius", None),
        left_plateau=getattr(data_config, "grip_left_plateau", None),
        right_plateau=getattr(data_config, "grip_right_plateau", None),
        grip_sample=getattr(data_config, "grip_sample", None),
        release_left_radius=getattr(data_config, "release_left_radius", None),
        release_right_radius=getattr(data_config, "release_right_radius", None),
        release_left_plateau=getattr(data_config, "release_left_plateau", None),
        release_right_plateau=getattr(data_config, "release_right_plateau", None),
    )
    if rewards is not None:
        dataset_holder[0] = RewardTaggedDataset(dataset, rewards)
        logging.info("FLORA reward weights attached for %s anchors via %s", len(dataset), action_key)
    if sample_weights is not None:
        logging.info(
            "FLORA subtask sampling min=%s max=%s",
            float(sample_weights.min()),
            float(sample_weights.max()),
        )
    return sample_weights


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    episode_allowlist: set[int] | None = None,
    split: str = "train",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config, split=split)
    if episode_allowlist is not None:
        dataset = FilterByEpisode(dataset, episode_allowlist)
        logging.info("FilterByEpisode keep %s frames from %s episodes", len(dataset), len(episode_allowlist))
    dataset = transform_dataset(
        dataset, data_config, skip_norm_stats=skip_norm_stats, action_horizon=action_horizon, camera_drop=split == "train"
    )

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    dataset_holder = [dataset]
    flora_sample_weights = _flora_sample_weights(dataset_holder, data_config, split, framework)
    dataset = dataset_holder[0]
    if framework == "pytorch" and flora_sample_weights is not None:
        from openpi.training.flora_weights import DistributedWeightedSampler

        if torch.distributed.is_initialized():
            replicas = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            local_batch_size = batch_size // replicas
        else:
            replicas, rank = 1, 0
            local_batch_size = batch_size
        sampler = DistributedWeightedSampler(flora_sample_weights, replicas, rank, seed)
    elif framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


_LOSS_CAT_MAX = 512


def _item_cat_str(item, key: str) -> str:
    if not isinstance(item, dict):
        return ""
    v = item.get(key, "")
    if v is None:
        return ""
    if hasattr(v, "item"):
        try:
            v = v.item()
        except Exception:
            v = str(v)
    return str(v).strip()


def _encode_loss_cat_batch(strs, max_len: int = _LOSS_CAT_MAX):
    arr = np.zeros((len(strs), max_len), dtype=np.uint8)
    for i, s in enumerate(strs):
        b = (s or "").encode("utf-8", errors="replace")[:max_len]
        if b:
            arr[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
    return arr


def _decode_loss_cat_batch(tensor):
    if tensor is None:
        return None
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    arr = np.asarray(tensor)
    if arr.ndim != 2:
        return None
    out = []
    for row in arr:
        text = bytes(int(x) for x in row.tolist()).split(b"\x00", 1)[0]
        out.append(text.decode("utf-8", errors="replace").strip())
    return out


def _pack_loss_cats(items) -> dict:
    packed = {}
    prompts = [_item_cat_str(it, "prompt") for it in items]
    subtasks = [_item_cat_str(it, "subtask") for it in items]
    if any(prompts):
        packed["loss_cat_prompt"] = _encode_loss_cat_batch(prompts)
    if any(subtasks):
        packed["loss_cat_subtask"] = _encode_loss_cat_batch(subtasks)
    tasks = [_item_cat_str(it, "task") for it in items]
    if any(tasks):
        packed["loss_cat_task"] = _encode_loss_cat_batch(tasks)
    parts = [_item_cat_str(it, "ep_part") for it in items]
    if any(parts):
        packed["loss_cat_ep_part"] = _encode_loss_cat_batch(parts)
    steps = [_item_cat_str(it, "annotation_steps") for it in items]
    if any(steps):
        packed["loss_cat_annotation_steps"] = _encode_loss_cat_batch(steps, max_len=16384)
    return packed


def _unpack_loss_cats(batch, data_config) -> dict:
    repo = ""
    if data_config is not None:
        repo = str(getattr(data_config, "repo_id", "") or "")
    repo = os.path.basename(str(repo).rstrip("/")) or "dataset"
    cats = {"dataset": repo}
    if isinstance(batch, dict):
        decoded = _decode_loss_cat_batch(batch.get("loss_cat_subtask"))
        if decoded:
            cats["subtask"] = decoded
        decoded_p = _decode_loss_cat_batch(batch.get("loss_cat_prompt"))
        if decoded_p:
            cats["prompt"] = decoded_p
        decoded_e = _decode_loss_cat_batch(batch.get("loss_cat_ep_part"))
        if decoded_e:
            cats["ep_part"] = decoded_e
        decoded_t = _decode_loss_cat_batch(batch.get("loss_cat_task"))
        if decoded_t:
            cats["task"] = decoded_t
        decoded_s = _decode_loss_cat_batch(batch.get("loss_cat_annotation_steps"))
        if decoded_s:
            cats["annotation_steps"] = decoded_s
    return cats


def _load_episode_lengths(repo_id) -> dict:
    """LeRobot meta/episodes.jsonl → {episode_index: length}."""
    import json

    if not repo_id or str(repo_id) == "fake":
        return {}
    candidates = [pathlib.Path(str(repo_id)) / "meta" / "episodes.jsonl"]
    try:
        meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
        candidates.append(pathlib.Path(meta.root) / "meta" / "episodes.jsonl")
    except Exception:
        pass
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {}
    out = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ep = int(obj.get("episode_index", obj.get("episode_id", -1)))
            n = obj.get("length", obj.get("num_frames"))
            if ep >= 0 and n:
                out[ep] = int(n)
    return out


# BEGIN_ANNOTATION_LOSS
def _load_annotation_segments(repo_id) -> dict:
    """meta/subtask_segments.jsonl → {episode: ((hand, t0, t1, label), ...)}."""
    import json

    if not repo_id or str(repo_id) == "fake":
        return {}
    path = pathlib.Path(str(repo_id)) / "meta" / "subtask_segments.jsonl"
    if not path.is_file():
        return {}
    by = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            hand = str(obj.get("hand") or "").strip().lower()
            label = str(obj.get("label") or obj.get("skill") or obj.get("action_text") or "").strip().lower()
            if hand not in ("left", "right", "") or not label:
                continue
            try:
                ep = int(obj.get("episode", obj.get("episode_index")))
                t0 = int(obj["t0"] if "t0" in obj else obj["start_frame"])
                t1 = int(obj["t1"] if "t1" in obj else obj["end_frame"])
            except (KeyError, TypeError, ValueError):
                continue
            if t1 <= t0:
                continue
            by.setdefault(ep, []).append((hand, t0, t1, label))
    return {ep: tuple(rows) for ep, rows in by.items()}


class AttachAnnotationSegments:
    """Tag every action-chunk step from subtask_segments.jsonl. Does not change the prompt.

    One frame often hits several annotations (both hands, overlapping spans).
    ``annotation_steps`` has one field per action step, joined by chr(31).
    Tags inside a step are ``left_pick|right_move``, joined by ``|``.
    The probe puts each step's own loss into every tag active on that step.
    """

    def __init__(self, spans, horizon=1):
        self._spans = spans or {}
        self._horizon = max(1, int(horizon or 1))

    def _hits(self, ep, fr):
        hits = []
        for hand, t0, t1, label in self._spans.get(ep, ()):
            if t0 <= fr < t1:
                tag = (hand + "_" + label) if hand else label
                if tag not in hits:
                    hits.append(tag)
        hits.sort()
        return hits

    def __call__(self, data):
        if not isinstance(data, dict) or not self._spans:
            return data
        ep = data.get("episode_index", data.get("episode"))
        fr = data.get("frame_index")
        if ep is None or fr is None:
            return data
        try:
            ep = int(ep.item() if hasattr(ep, "item") else ep)
            fr = int(fr.item() if hasattr(fr, "item") else fr)
        except Exception:
            return data
        steps = ["|".join(self._hits(ep, fr + h)) for h in range(self._horizon)]
        if not any(steps):
            return data
        data = dict(data)
        if steps[0]:
            data["annotation"] = steps[0]
        data["annotation_steps"] = chr(31).join(steps)
        return data


class AttachEpisodePart:
    """Tag sample with ep_part in {1..5}: equal time quintile of its episode. No VLM."""

    def __init__(self, lengths, n_parts: int = 5):
        self._lengths = {int(k): int(v) for k, v in (lengths or {}).items()}
        self._n = int(n_parts)

    def __call__(self, data):
        if not isinstance(data, dict) or not self._lengths:
            return data
        ep = data.get("episode_index", data.get("episode"))
        fr = data.get("frame_index")
        if ep is None or fr is None:
            return data
        try:
            ep = int(ep.item() if hasattr(ep, "item") else ep)
            fr = int(fr.item() if hasattr(fr, "item") else fr)
        except Exception:
            return data
        n = self._lengths.get(ep)
        if not n:
            return data
        if fr < 0:
            fr = 0
        if fr >= n:
            fr = n - 1
        part = min(self._n, max(1, int(fr * self._n / n) + 1))
        data = dict(data)
        data["ep_part"] = str(part)
        # Only the string label goes downstream. 0-d frame_index/episode_index
        # are in some LeRobot norm_stats.json; Normalize would IndexError.
        data.pop("frame_index", None)
        data.pop("episode_index", None)
        return data


def _drop_non_numeric(tree):
    """torch.as_tensor cannot take numpy.str_ / object leaves (e.g. leftover ep_part text)."""
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S", "O"):
                continue
            out[key] = _drop_non_numeric(value)
        return out
    return tree


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)
    batched = _drop_non_numeric(batched)
    if isinstance(batched, dict):
        batched.update(_pack_loss_cats(items))
    return batched


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def set_epoch(self, epoch: int) -> None:
        inner = getattr(self._data_loader, "_data_loader", None)
        sampler = getattr(inner, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(int(epoch))


    def __len__(self) -> int:
        if getattr(self._data_loader, "_num_batches", None):
            return int(self._data_loader._num_batches)
        return len(self._data_loader._data_loader)


    def __iter__(self):
        from openpi.training.flora_weights import reset_batch_reward, set_batch_reward

        for batch in self._data_loader:
            self._debug_loss_cats = _unpack_loss_cats(batch, self._data_config)
            reward = batch.pop("reward_weight", None) if isinstance(batch, dict) else None
            token = set_batch_reward(reward)
            mem_token = None
            if isinstance(batch, dict) and (
                "image_history" in batch or "state_history" in batch
            ):
                from openpi.models_pytorch.mem_attach import set_batch

                mem_token = set_batch(
                    batch.pop("image_history", None),
                    batch.pop("state_history", None),
                    batch.pop("state_history_mask", None),
                )
            try:
                yield _model.Observation.from_dict(batch), batch["actions"]
            finally:
                reset_batch_reward(token)
                if mem_token is not None:
                    from openpi.models_pytorch.mem_attach import reset_batch

                    reset_batch(mem_token)
