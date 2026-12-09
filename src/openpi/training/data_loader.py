from collections.abc import Iterator, Sequence
import json
import logging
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


class CachedCurrentFrameDataset(Dataset):
    """Use the verified 224px RGB cache for the current observation.

    Reconstruct the tabular fields exactly as LeRobotDataset.__getitem__ does;
    only its video decode is replaced. This wrapper lives in the copied KEMO
    tree and leaves LeRobot and upstream OpenPI sources untouched.
    """

    _camera_order = ("observation.images.front", "observation.images.left", "observation.images.right")

    def __init__(self, dataset):
        if dataset.meta.image_keys or dataset.image_transforms is not None:
            raise ValueError("KEMO cached current frames require video-only data without raw image transforms")
        if set(dataset.meta.video_keys) != set(self._camera_order):
            raise ValueError(f"KEMO cache camera set mismatch: {dataset.meta.video_keys}")
        self._dataset = dataset
        self.hf_dataset = dataset.hf_dataset

    def __getattr__(self, name):
        # Multiprocessing unpickles the wrapper before restoring _dataset;
        # using self._dataset here would recursively call __getattr__.
        inner = self.__dict__.get("_dataset")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        raw = self._dataset
        item = raw.hf_dataset[idx]
        episode = int(item["episode_index"].item())
        frame = int(item["frame_index"].item())
        if raw.delta_indices is not None:
            query_indices, padding = raw._get_query_indices(idx, episode)
            item = {**item, **padding, **raw._query_hf_dataset(query_indices)}
        path = raw.root / "kemo_rgb_224_cache" / f"episode_{episode:06d}.npy"
        cache = np.load(path, mmap_mode="r")
        for view, key in enumerate(self._camera_order):
            # LeRobot PyAV returns float32 CHW in [0,1]. The cache has already
            # passed the same resize_with_pad used by AlohaInputs.
            image = np.asarray(cache[frame, view]).copy()
            item[key] = torch.from_numpy(image).float().div(255.0)
        item["task"] = raw.meta.tasks[int(item["task_index"].item())]
        return item


class KemoHistoryDataset(Dataset):
    """Fetch previous observations after the same repack and normalization.

    A raw row map is built once from the wrapped LeRobot dataset. Previous
    positions are selected only inside the current episode and split.
    """

    def __init__(self, dataset: Dataset, length: int = 8, *, norm_stats=None, video_keys=None):
        self._dataset = dataset
        self.length = length
        self._fast = os.environ.get("KEMO_FAST_HISTORY", "0") == "1"
        self._rgb_cache = os.environ.get("KEMO_RGB_CACHE", "0") == "1"
        self._norm_stats = norm_stats
        self._video_keys = video_keys
        raw = dataset
        maps = []
        while not hasattr(raw, "hf_dataset"):
            idx = getattr(raw, "_idxs", getattr(raw, "_indices", None))
            if idx is not None:
                maps.append(idx)
            raw = getattr(raw, "_dataset", None)
            if raw is None:
                raise ValueError("KEMO requires indexed LeRobot metadata")
        raw_indices = []
        for i in range(len(dataset)):
            j = i
            for mapping in maps:
                j = int(mapping[j])
            raw_indices.append(j)
        self._raw = raw
        self._raw_indices = raw_indices
        ep = np.asarray(raw.hf_dataset["episode_index"])
        fr = np.asarray(raw.hf_dataset["frame_index"])
        self._episode = ep[raw_indices]
        self._frame = fr[raw_indices]
        self._history = []
        self._eligible = []
        episode_end = {}
        for episode, frame in zip(self._episode, self._frame, strict=True):
            key = int(episode)
            episode_end[key] = max(episode_end.get(key, -1), int(frame))
        within = {}
        for i, (episode, frame) in enumerate(zip(self._episode, self._frame, strict=True)):
            key = int(episode)
            earlier = within.setdefault(key, [])
            if earlier and int(frame) <= int(self._frame[earlier[-1]]):
                raise ValueError(f"KEMO episode {key} frame order {self._frame[earlier[-1]]} -> {frame} at index {i} raw={raw_indices[i]}")
            earlier.append(i)
            self._history.append(tuple(earlier[-length:]))
            if int(frame) + 12 <= episode_end[key]:
                self._eligible.append(i)
        if not self._eligible:
            raise ValueError("KEMO dataset has no complete 10-step action chunks")

    def __len__(self):
        return len(self._eligible)

    def __getitem__(self, index):
        i = self._eligible[index.__index__()]
        sample = self._dataset[i]
        positions = self._history[i]
        if self._fast:
            images, states, valid = self._fast_history(i, sample, positions)
            return {**sample, "memory_images": images, "memory_states": states,
                    "memory_valid": valid,
                    "kemo_episode_index": torch.tensor(int(self._episode[i])),
                    "kemo_frame_index": torch.tensor(int(self._frame[i]))}
        frames = [self._dataset[j] for j in positions[:-1]] + [sample]
        pad = self.length - len(frames)
        frames = [frames[0]] * pad + frames
        images = []
        states = []
        keys = tuple(sample["image"])
        for frame in frames:
            views = []
            for key in keys:
                image = torch.as_tensor(np.asarray(frame["image"][key]))
                if image.ndim != 3:
                    raise ValueError("memory image must have 3 dimensions")
                if image.shape[-1] == 3:
                    image = image.permute(2, 0, 1)
                if image.dtype == torch.uint8:
                    image = image.float().div(127.5).sub(1.0)
                views.append(image)
            images.append(torch.stack(views))
            states.append(torch.as_tensor(np.asarray(frame["state"]), dtype=torch.float32))
        return {
            **sample,
            "memory_images": torch.stack(images),
            "memory_states": torch.stack(states),
            "memory_valid": torch.tensor([False] * pad + [True] * (self.length - pad)),
            "kemo_episode_index": torch.tensor(int(self._episode[i])),
            "kemo_frame_index": torch.tensor(int(self._frame[i])),
        }

    def _fast_history(self, i, sample, positions):
        from lerobot.datasets.video_utils import decode_video_frames
        from openpi_client.image_tools import resize_with_pad
        if self._norm_stats is None or not self._video_keys:
            raise ValueError("fast KEMO history requires training stats and video mapping")
        pad = self.length - len(positions)
        previous = positions[:-1]
        ep = int(self._episode[i])
        timestamps = [float(self._frame[j]) / float(self._raw.fps) for j in previous]
        views = []
        for model_key, video_key in self._video_keys.items():
            current = torch.as_tensor(np.asarray(sample["image"][model_key]))
            if current.shape[-1] == 3:
                current = current.permute(2, 0, 1)
            current = current.float().div(127.5).sub(1.0) if current.dtype == torch.uint8 else current.float()
            if previous:
                cache_path = self._raw.root / "kemo_rgb_224_cache" / f"episode_{ep:06d}.npy"
                if self._rgb_cache and cache_path.exists():
                    camera_order = ("observation.images.front", "observation.images.left", "observation.images.right")
                    cache = np.load(cache_path, mmap_mode="r")
                    indices = [int(self._frame[j]) for j in previous]
                    rgb = np.asarray(cache[indices, camera_order.index(video_key)]).copy()
                    earlier = torch.from_numpy(rgb).float().div(127.5).sub(1.0)
                else:
                    path = self._raw.root / self._raw.meta.get_video_file_path(ep, video_key)
                    decoded = decode_video_frames(path, timestamps, self._raw.tolerance_s,
                                                  self._raw.video_backend, fps=self._raw.fps)
                    rgb = decoded.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
                    resized = resize_with_pad(rgb, current.shape[-2], current.shape[-1])
                    earlier = torch.as_tensor(np.asarray(resized)).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
                full = torch.cat([earlier, current[None]], dim=0)
            else:
                full = current[None]
            views.append(torch.cat([full[:1].expand(pad, -1, -1, -1), full], dim=0))
        images = torch.stack(views, dim=1)
        states = []
        stats = self._norm_stats["state"]
        order = np.asarray(_transforms.TONG_TO_INTERLEAVED)
        for j in ([positions[0]] * pad + list(positions)):
            raw_state = np.asarray(self._raw.hf_dataset[self._raw_indices[j]]["observation.state"], dtype=np.float32)
            ordered = raw_state[order]
            normal = (ordered - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2 - 1
            states.append(torch.nn.functional.pad(torch.as_tensor(normal, dtype=torch.float32), (0, 16)))
        return images, torch.stack(states), torch.tensor([False] * pad + [True] * len(positions))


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


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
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
    raw_delay = getattr(data_config, "action_delay_sec", 0.2)
    delay_sec = 0.2 if raw_delay is None else float(raw_delay)
    if delay_sec < 0:
        raise ValueError(f"data.action_delay_sec must be >= 0, got {delay_sec}")
    delay_steps = int(round(delay_sec * fps))
    logging.info(
        "action_delay_sec=%s fps=%s -> %s steps; obs at t, action[0] at t+%s",
        delay_sec,
        fps,
        delay_steps,
        delay_steps,
    )
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [(t * stride + delay_steps) / fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        },
    )
    if os.environ.get("KEMO_MEMORY", "0") == "1" and os.environ.get("KEMO_RGB_CACHE_ALL", "0") == "1":
        dataset = CachedCurrentFrameDataset(dataset)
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


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False, action_horizon: int = 0) -> Dataset:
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
        *data_config.data_transforms.inputs,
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
        *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    return IterableTransformedDataset(
        dataset,
        tfs,
        is_batched=is_batched,
    )


def _episode_column(dataset):
    seen: set[int] = set()
    cur = dataset
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        hf = getattr(cur, "hf_dataset", None)
        names = getattr(hf, "column_names", None) if hf is not None else None
        if names is not None and "episode_index" in names:
            return hf["episode_index"]
        nxt = getattr(cur, "_dataset", None)
        if nxt is None:
            nxt = getattr(cur, "dataset", None)
        cur = nxt
    return None


def load_episode_split(repo_id: str, val_ratio: float, val_seed: int) -> tuple[list[int], list[int]]:
    path = pathlib.Path(repo_id) / "meta" / "episode_split.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing episode split: {path}")
    data = json.loads(path.read_text())
    train = [int(x) for x in data["train_episodes"]]
    val = [int(x) for x in data["val_episodes"]]
    if set(train) & set(val):
        raise ValueError(f"train/val overlap in {path}")
    file_seed = int(data.get("seed", -1))
    if file_seed != int(val_seed):
        raise ValueError(f"split seed {file_seed} != requested {val_seed}")
    logging.info(
        "episode_split %s train=%s val=%s file_ratio=%s requested_ratio=%s",
        path,
        len(train),
        len(val),
        data.get("val_ratio"),
        val_ratio,
    )
    return train, val


def epoch_batches_for_split(config, split: str, world_size: int) -> int:
    data_config = config.data.create(config.assets_dirs, config.model)
    train_ids, val_ids = load_episode_split(
        str(data_config.repo_id),
        float(getattr(data_config, "val_ratio", 0.0) or 0.0),
        int(getattr(data_config, "val_seed", 42)),
    )
    allow = set(train_ids if split == "train" else val_ids)
    n = 0
    ep_path = pathlib.Path(data_config.repo_id) / "meta" / "episodes.jsonl"
    with ep_path.open() as handle:
        for line in handle:
            rec = json.loads(line)
            if int(rec["episode_index"]) in allow:
                length = int(rec["length"])
                n += max(0, length - 12) if os.environ.get("KEMO_MEMORY", "0") == "1" else length
    world = max(1, int(world_size))
    local_bs = max(1, int(config.batch_size) // world)
    return max(1, (n // world) // local_bs)


class FilterByEpisode:
    """Keep only samples whose episode_index is in ``allow`` (used for offline val)."""

    def __init__(self, dataset, allow: set[int]):
        self._dataset = dataset
        allow = {int(x) for x in allow}
        column = _episode_column(dataset)
        if column is None:
            self._idxs = []
            for i in range(len(dataset)):
                sample = dataset[i]
                ep = sample.get("episode_index", sample.get("episode"))
                if ep is None:
                    continue
                ep_i = int(ep.item()) if hasattr(ep, "item") else int(ep)
                if ep_i in allow:
                    self._idxs.append(i)
        else:
            self._idxs = [i for i, ep in enumerate(column) if int(ep) in allow]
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
    split: str | None = None,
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
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")
    if episode_allowlist is None and split in {"train", "val"}:
        ratio = float(getattr(data_config, "val_ratio", 0.0) or 0.0)
        if ratio > 0:
            train_ids, val_ids = load_episode_split(
                str(data_config.repo_id), ratio, int(getattr(data_config, "val_seed", 42))
            )
            episode_allowlist = set(train_ids if split == "train" else val_ids)
        elif split == "val":
            raise ValueError("split=val requires data.val_ratio > 0")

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
    )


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
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    if episode_allowlist is not None:
        dataset = FilterByEpisode(dataset, episode_allowlist)
        logging.info("FilterByEpisode keep %s frames from %s episodes", len(dataset), len(episode_allowlist))
    dataset = transform_dataset(
        dataset, data_config, skip_norm_stats=skip_norm_stats, action_horizon=action_horizon
    )
    if framework == "pytorch" and os.environ.get("KEMO_MEMORY", "0") == "1":
        video_keys = data_config.repack_transforms.inputs[0].structure["images"]
        dataset = KemoHistoryDataset(dataset, length=int(os.environ.get("KEMO_MEMORY_LENGTH", "8")),
                                     norm_stats=data_config.norm_stats, video_keys=video_keys)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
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
    if items and "kemo_episode_index" in items[0]:
        packed["loss_cat_episode"] = np.asarray([int(it["kemo_episode_index"]) for it in items], dtype=np.int64)
        packed["loss_cat_frame"] = np.asarray([int(it["kemo_frame_index"]) for it in items], dtype=np.int64)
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
        for field, output in (("loss_cat_episode", "episode_index"), ("loss_cat_frame", "frame_index")):
            if field in batch:
                cats[output] = batch[field].tolist()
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

    def __iter__(self):
        for batch in self._data_loader:
            self._debug_loss_cats = _unpack_loss_cats(batch, self._data_config)
            yield _model.Observation.from_dict(batch), batch["actions"]
