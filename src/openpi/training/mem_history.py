"""Six-frame memory on the dataset clock.

MEM spaces frames one second apart. The stride is ``round(source_fps * 1s)``
in native frames, so a 15 Hz recording uses stride 15. ``target_fps`` only
chooses which timestamps are supervised; it does not set this stride.
"""

from __future__ import annotations

import numpy as np
import torch


class MemoryFrames:
    def __init__(self, dataset, *, frames: int = 6, stride_sec: float = 1.0):
        self._dataset = dataset
        self.frames = int(frames)
        if self.frames < 1:
            raise ValueError(f"memory_frames must be >= 1, got {self.frames}")
        fps = float(dataset.fps)
        if fps <= 0:
            raise ValueError(f"dataset fps must be > 0, got {fps}")
        stride = int(round(float(stride_sec) * fps))
        if stride < 1 or abs(stride / fps - float(stride_sec)) > 1e-6:
            raise ValueError(
                f"memory stride {stride_sec}s is not an integer number of frames at {fps} Hz"
            )
        self.fps = fps
        self.stride = stride
        self.video_keys = list(dataset.meta.video_keys)
        if not self.video_keys:
            raise ValueError("visual memory needs video keys on the dataset")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        dataset = object.__getattribute__(self, "_dataset")
        return getattr(dataset, name)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index):
        item = self._dataset[index]
        if not isinstance(item, dict):
            raise TypeError("memory history expects a dict sample")
        hf_row = int(self._dataset._resolve_sample_index(index.__index__()))
        episode = int(item["episode_index"])
        bounds = getattr(self._dataset, "episode_row_bounds", None)
        if bounds is not None:
            start, _end = bounds(episode)
        else:
            start = int(self._dataset.episode_data_index["from"][episode])
        rows = []
        valid = []
        for age in range(self.frames - 1, -1, -1):
            row = hf_row - age * self.stride
            ok = row >= start
            rows.append(row if ok else start)
            valid.append(ok)
        timestamps = []
        states = []
        for row in rows:
            record = self._dataset.hf_dataset[row]
            stamp = record["timestamp"]
            timestamps.append(float(stamp.item() if hasattr(stamp, "item") else stamp))
            state = record["observation.state"]
            states.append(np.asarray(state, dtype=np.float32).reshape(-1))
        videos = self._dataset._query_videos({key: timestamps for key in self.video_keys}, episode)
        out = dict(item)
        out["observation.state_history"] = np.stack(states).astype(np.float32)
        out["observation.state_history_mask"] = np.asarray(valid, dtype=bool)
        for key in self.video_keys:
            frames = videos[key]
            if isinstance(frames, torch.Tensor) and frames.ndim == 3:
                frames = frames.unsqueeze(0)
            out[f"mem/{key}"] = frames
        return out
