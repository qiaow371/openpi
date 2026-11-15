"""Decode each episode video once, then copy frames for later samples.

π0.5 used to open the mp4 inside every ``LeRobotDataset.__getitem__``.
Random access still walks the clip from the last keyframe, so the same
episode was decoded again and again. This matches GR00T's episode cache:
the first read writes every frame to a uint8 memmap, and later reads
index that file.

Frame i is ``round((from_timestamp + timestamp) * dataset_fps)``. The
container frame rate is not used. ``PI05_FRAME_CACHE=off`` keeps the
original per-sample decoder. Any other value is the cache directory.
Unset uses ``<dataset>/.frame_cache``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def frame_indices(timestamps, fps: float, from_timestamp: float = 0.0) -> list[int]:
    """Map presentation timestamps onto decoded frame numbers."""
    rate = float(fps)
    if rate <= 0:
        raise ValueError(f"fps must be > 0, got {rate}")
    origin = float(from_timestamp)
    return [round((origin + float(ts)) * rate) for ts in timestamps]


def resolve_cache_root(dataset_root: Path) -> Path | None:
    raw = os.environ.get("PI05_FRAME_CACHE")
    if raw is None or raw.strip().lower() in {"", "1", "on", "true", "yes"}:
        return Path(dataset_root) / ".frame_cache"
    if raw.strip().lower() in {"0", "off", "false", "no"}:
        return None
    return Path(raw.strip())


def decode_all_frames(video_path: Path) -> np.ndarray:
    """Sequential decode. Returns uint8 ``(frames, H, W, 3)``."""
    import av

    frames: list[np.ndarray] = []
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            rgb = np.asarray(frame.to_ndarray(format="rgb24"))
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise RuntimeError(f"{video_path} frame {len(frames)} has shape {rgb.shape}")
            if frames and rgb.shape != frames[0].shape:
                raise RuntimeError(f"{video_path} changed size at frame {len(frames)}")
            frames.append(np.ascontiguousarray(rgb, dtype=np.uint8))
    finally:
        container.close()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return np.stack(frames, axis=0)


class EpisodeFrameCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def frames(self, video_path: str | Path, indices: np.ndarray) -> np.ndarray:
        """Frames at ``indices``, shape ``(N, H, W, 3)`` uint8."""
        indices = np.asarray(indices, dtype=np.int64)
        video_path = Path(video_path)
        if indices.size == 0:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8)
        info = self._ensure(video_path)
        n_frames = int(info["frames"])
        clipped = np.clip(indices, 0, n_frames - 1)
        mm = np.memmap(
            self._paths(video_path)[0],
            dtype=np.uint8,
            mode="r",
            shape=(n_frames, int(info["h"]), int(info["w"]), 3),
        )
        picked = np.ascontiguousarray(mm[clipped])
        del mm
        return picked

    def _paths(self, video_path: Path) -> tuple[Path, Path, Path]:
        stem = _cache_stem(video_path)
        directory = self.root / stem
        return directory / "frames.u8", directory / "frames.json", directory / "frames.lock"

    def _video_stamp(self, video_path: Path) -> tuple[int, int]:
        stat = video_path.stat()
        return int(stat.st_size), int(stat.st_mtime_ns)

    def _read_meta(self, path: Path, meta_path: Path, video_path: Path) -> dict | None:
        if not meta_path.is_file() or not path.is_file():
            return None
        try:
            info = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            return None
        frames = int(info.get("frames", -1))
        height = int(info.get("h", -1))
        width = int(info.get("w", -1))
        if frames <= 0 or height <= 0 or width <= 0:
            return None
        if path.stat().st_size != frames * height * width * 3:
            return None
        size, mtime = self._video_stamp(video_path)
        if int(info.get("video_bytes", -1)) != size or int(info.get("video_mtime_ns", -1)) != mtime:
            return None
        return info

    def _ensure(self, video_path: Path) -> dict:
        import fcntl

        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        path, meta_path, lock_path = self._paths(video_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            info = self._read_meta(path, meta_path, video_path)
            if info is not None:
                return info
            decoded = decode_all_frames(video_path)
            decoded = np.ascontiguousarray(decoded, dtype=np.uint8)
            partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
            partial_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.partial")
            try:
                decoded.tofile(partial)
                size, mtime = self._video_stamp(video_path)
                info = {
                    "frames": int(decoded.shape[0]),
                    "h": int(decoded.shape[1]),
                    "w": int(decoded.shape[2]),
                    "video_bytes": size,
                    "video_mtime_ns": mtime,
                    "video_path": str(video_path),
                }
                partial_meta.write_text(json.dumps(info))
                os.replace(partial, path)
                os.replace(partial_meta, meta_path)
            finally:
                partial.unlink(missing_ok=True)
                partial_meta.unlink(missing_ok=True)
            log.info(
                "frame cache write video=%s frames=%s %sx%s",
                video_path,
                info["frames"],
                info["h"],
                info["w"],
            )
            return info


class _CachedVideoQuery:
    """Callable stored on the dataset so DataLoader workers unpickle it."""

    def __init__(self, dataset, cache_root: str) -> None:
        self.dataset = dataset
        self.cache_root = cache_root

    def __call__(self, query_timestamps, ep_idx: int):
        return _query_from_cache(self.dataset, self.cache_root, query_timestamps, ep_idx)


def uses_episode_frame_cache(dataset) -> bool:
    query = getattr(dataset, "_query_videos", None)
    return isinstance(query, _CachedVideoQuery)


def install_episode_frame_cache(dataset):
    """Replace per-sample mp4 seeks with one decode per video file."""
    if uses_episode_frame_cache(dataset):
        return dataset
    if not hasattr(dataset, "_query_videos"):
        return dataset
    root = getattr(dataset, "root", None)
    if root is None:
        root = getattr(getattr(dataset, "meta", None), "root", None)
    if root is None:
        return dataset
    cache_root = resolve_cache_root(Path(root))
    if cache_root is None:
        log.info("PI05_FRAME_CACHE=off, decoding each sample from the mp4")
        return dataset
    dataset._query_videos = _CachedVideoQuery(dataset, str(cache_root))  # noqa: SLF001
    log.info("episode frame cache on %s", cache_root)
    return dataset


def _episode_from_timestamp(dataset, ep_idx: int, vid_key: str) -> float:
    episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
    if episodes is None:
        return 0.0
    try:
        episode = episodes[ep_idx]
    except (KeyError, IndexError, TypeError):
        return 0.0
    if episode is None:
        return 0.0
    key = f"videos/{vid_key}/from_timestamp"
    try:
        value = episode[key]
    except (KeyError, IndexError, TypeError):
        return 0.0
    if value is None:
        return 0.0
    return float(value)


def _dataset_fps(dataset) -> float:
    fps = getattr(dataset, "fps", None)
    if fps is None:
        fps = dataset.meta.fps
    return float(fps)


def _query_from_cache(dataset, cache_root: str, query_timestamps, ep_idx: int):
    import torch

    cache = EpisodeFrameCache(cache_root)
    fps = _dataset_fps(dataset)
    item = {}
    for vid_key, query_ts in query_timestamps.items():
        video_path = Path(dataset.root) / dataset.meta.get_video_file_path(ep_idx, vid_key)
        origin = _episode_from_timestamp(dataset, ep_idx, vid_key)
        indices = frame_indices(query_ts, fps, origin)
        picked = cache.frames(video_path, np.asarray(indices, dtype=np.int64))
        if picked.shape[0] == 0:
            item[vid_key] = torch.empty(0, 3, 0, 0)
            continue
        frames = torch.from_numpy(picked).permute(0, 3, 1, 2).contiguous()
        frames = frames.to(dtype=torch.float32).div_(255.0)
        item[vid_key] = frames.squeeze(0)
    return item


def _cache_stem(video_path: Path) -> str:
    raw = str(video_path.resolve())
    safe = raw.replace("/", "__")
    if len(safe) > 180:
        import hashlib

        digest = hashlib.sha1(raw.encode()).hexdigest()[:12]
        safe = f"{safe[:160]}_{digest}"
    return safe
