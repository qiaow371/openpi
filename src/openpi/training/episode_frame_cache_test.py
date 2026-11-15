"""Episode frame cache: one decode, then samples are copies."""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

import openpi.training.episode_frame_cache as cache


def _write_clip(path: Path, colors: list[tuple[int, int, int]]) -> None:
    import av

    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("mpeg4", rate=15)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for color in colors:
            image = np.full((16, 16, 3), color, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


class _Meta:
    def __init__(self, root: Path, episodes: dict | None = None) -> None:
        self.root = root
        self.fps = 15
        self.episodes = episodes or {}

    def get_video_file_path(self, ep_idx: int, vid_key: str) -> Path:
        return Path("videos") / vid_key / f"episode_{ep_idx:06d}.mp4"


class _Dataset:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.fps = 15.0
        self.meta = _Meta(root)
        self.decoded_with_mp4 = 0

    def _query_videos(self, query_timestamps, ep_idx):
        self.decoded_with_mp4 += 1
        raise AssertionError("per-sample decoder should not run")

    def __getitem__(self, idx):
        return self._query_videos({"cam": [0.0, 2.0 / 15.0]}, 0)

    def __len__(self) -> int:
        return 4


class EpisodeFrameCacheTest(unittest.TestCase):
    def test_second_read_does_not_decode_again(self) -> None:
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "cam" / "episode_000000.mp4"
            video.parent.mkdir(parents=True)
            _write_clip(video, colors)
            calls = {"n": 0}
            real = cache.decode_all_frames

            def counting(path):
                calls["n"] += 1
                return real(path)

            cache.decode_all_frames = counting
            try:
                store = cache.EpisodeFrameCache(root / ".frame_cache")
                first = store.frames(video, np.array([0, 2, 2]))
                second = store.frames(video, np.array([1, 3]))
            finally:
                cache.decode_all_frames = real
            assert calls["n"] == 1
            decoded = real(video)
            np.testing.assert_array_equal(first, decoded[[0, 2, 2]])
            np.testing.assert_array_equal(second, decoded[[1, 3]])

    def test_dataset_query_copies_frames_and_survives_pickle(self) -> None:
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "videos" / "cam" / "episode_000000.mp4"
            video.parent.mkdir(parents=True)
            _write_clip(video, colors)
            os.environ.pop("PI05_FRAME_CACHE", None)
            dataset = cache.install_episode_frame_cache(_Dataset(root))
            loaded = pickle.loads(pickle.dumps(dataset))
            frames = loaded[0]
            assert tuple(frames["cam"].shape) == (2, 3, 16, 16)
            assert loaded.decoded_with_mp4 == 0
            decoded = cache.decode_all_frames(video)
            got = (frames["cam"].permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            np.testing.assert_array_equal(got, decoded[[0, 2]])
            again = loaded[0]
            assert loaded.decoded_with_mp4 == 0
            assert tuple(again["cam"].shape) == (2, 3, 16, 16)

    def test_off_keeps_the_original_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PI05_FRAME_CACHE"] = "off"
            try:
                dataset = cache.install_episode_frame_cache(_Dataset(Path(tmp)))
            finally:
                os.environ.pop("PI05_FRAME_CACHE", None)
            assert not cache.uses_episode_frame_cache(dataset)

    def test_frame_index_uses_dataset_fps(self) -> None:
        assert cache.frame_indices([0.0, 1.0 / 15.0, 2.0 / 15.0], 15) == [0, 1, 2]
        assert cache.frame_indices([0.0], 15, from_timestamp=2.0 / 15.0) == [2]


if __name__ == "__main__":
    unittest.main()
