#!/usr/bin/env python3
"""π0.5 cigia_lerobot：显示时间塌掉时按帧序号解码，不再用最近帧。

幂等。已经在跑的训练进程不会热加载这份文件。

    python3 scripts/patch_lerobot_video_index.py /path/to/openpi-jiangsuan
    python3 scripts/patch_lerobot_video_index.py /path/to/openpi-jiangsuan --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "def _decode_collapsed_timestamps_by_index("

HELPER = '''
def _decode_collapsed_timestamps_by_index(
    video_path: Path | str,
    timestamps: list[float],
    fps: float,
) -> torch.Tensor:
    """Presentation timestamps are unusable. Frame k is still the k-th decoded frame.

    parquet ``timestamp`` is ``frame_index / dataset_fps``. Do not use the container
    ``average_rate``: a collapsed time base reports a nonsense rate.
    """
    if not fps or float(fps) <= 0:
        raise RuntimeError(
            f"collapsed video timestamps in {video_path} but dataset fps was not passed"
        )
    if not timestamps:
        return torch.empty(0, 3, 0, 0)
    rate = float(fps)
    indices = [max(0, int(round(float(ts) * rate))) for ts in timestamps]
    want: dict[int, list[int]] = {}
    for query_i, frame_i in enumerate(indices):
        want.setdefault(frame_i, []).append(query_i)
    grabbed: dict[int, torch.Tensor] = {}
    limit = max(indices)
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        decoded = 0
        for frame in container.decode(stream):
            if decoded in want:
                rgb = frame.to_ndarray(format="rgb24")
                grabbed[decoded] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()
            decoded += 1
            if decoded > limit and len(grabbed) == len(want):
                break
    finally:
        container.close()
    if not grabbed:
        raise RuntimeError(f"no frames decoded from collapsed video {video_path}")
    fallback = grabbed[max(grabbed)]
    out = []
    for frame_i in indices:
        if frame_i in grabbed:
            out.append(grabbed[frame_i])
            continue
        earlier = [k for k in grabbed if k <= frame_i]
        out.append(grabbed[max(earlier)] if earlier else fallback)
    frames = torch.stack(out).to(dtype=torch.float32) / 255
    if len(frames) != len(timestamps):
        raise RuntimeError(f"frame count mismatch for {video_path}")
    return frames


'''

OLD_DISPATCH_SIG = '''def decode_video_frames(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str | None = None,
) -> torch.Tensor:'''

NEW_DISPATCH_SIG = '''def decode_video_frames(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str | None = None,
    fps: float | None = None,
) -> torch.Tensor:'''

OLD_DISPATCH_CALLS = '''    if backend == "torchcodec":
        return decode_video_frames_torchcodec(video_path, timestamps, tolerance_s)
    elif backend in ["pyav", "video_reader"]:
        return decode_video_frames_torchvision(video_path, timestamps, tolerance_s, backend)'''

NEW_DISPATCH_CALLS = '''    if backend == "torchcodec":
        return decode_video_frames_torchcodec(video_path, timestamps, tolerance_s, fps=fps)
    elif backend in ["pyav", "video_reader"]:
        return decode_video_frames_torchvision(video_path, timestamps, tolerance_s, backend, fps=fps)'''

OLD_TV_SIG = '''def decode_video_frames_torchvision(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str = "pyav",
    log_loaded_timestamps: bool = False,
) -> torch.Tensor:'''

NEW_TV_SIG = '''def decode_video_frames_torchvision(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str = "pyav",
    log_loaded_timestamps: bool = False,
    fps: float | None = None,
) -> torch.Tensor:'''

OLD_TV_LOOP = '''    loaded_frames = []
    loaded_ts = []
    try:
        for frame in reader:
            current_ts = frame["pts"]
            if log_loaded_timestamps:
                logging.info(f"frame loaded at timestamp={current_ts:.4f}")
            loaded_frames.append(frame["data"])
            loaded_ts.append(current_ts)
            if current_ts >= last_ts:
                break
    except Exception as decode_err:'''

NEW_TV_LOOP = '''    loaded_frames = []
    loaded_ts = []
    collapsed = False
    try:
        for frame in reader:
            current_ts = frame["pts"]
            if log_loaded_timestamps:
                logging.info(f"frame loaded at timestamp={current_ts:.4f}")
            loaded_frames.append(frame["data"])
            loaded_ts.append(current_ts)
            # pts 0,1,2 all display as 0 when the time base was kept from the source.
            # Stop and decode by dataset frame index instead of scanning to EOF.
            if (
                len(loaded_ts) >= 2
                and abs(float(loaded_ts[-1]) - float(loaded_ts[0])) <= tolerance_s
                and float(last_ts) > float(loaded_ts[0]) + tolerance_s
            ):
                collapsed = True
                break
            if current_ts >= last_ts:
                break
    except Exception as decode_err:'''

OLD_AFTER_FINALLY = '''        reader = None

    # If no frames loaded or decode failed early, create fallback frames covering requested timestamps'''

NEW_AFTER_FINALLY = '''        reader = None

    if collapsed:
        logging.warning(
            "Video presentation timestamps are collapsed "
            f"(pts stays {loaded_ts[0] if loaded_ts else 'empty'}); "
            f"decoding frame index round(timestamp * fps={fps}).\\nvideo: {video_path}"
        )
        return _decode_collapsed_timestamps_by_index(video_path, timestamps, float(fps or 0))

    # If no frames loaded or decode failed early, create fallback frames covering requested timestamps'''

OLD_TV_MISMATCH = '''    is_within_tol = min_ < tolerance_s
    if not is_within_tol.all():
        logging.warning(
            f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s=}), using closest frames."
            f"\\nvideo: {video_path}"
        )

    # get closest frames to the query timestamps
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]

    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    # convert to the pytorch format which is float32 in [0,1] range (and channel first)
    closest_frames = closest_frames.type(torch.float32) / 255'''

NEW_TV_MISMATCH = '''    is_within_tol = min_ < tolerance_s
    if not is_within_tol.all():
        if fps is not None:
            logging.warning(
                f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s=}); "
                f"decoding frame index round(timestamp * fps={fps}) instead of the closest frame."
                f"\\nvideo: {video_path}"
            )
            return _decode_collapsed_timestamps_by_index(video_path, timestamps, float(fps))
        logging.warning(
            f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s=}), using closest frames."
            f"\\nvideo: {video_path}"
        )

    # get closest frames to the query timestamps
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]

    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    # convert to the pytorch format which is float32 in [0,1] range (and channel first)
    closest_frames = closest_frames.type(torch.float32) / 255'''

OLD_TC_SIG = '''def decode_video_frames_torchcodec(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    device: str = "cpu",
    log_loaded_timestamps: bool = False,
) -> torch.Tensor:'''

NEW_TC_SIG = '''def decode_video_frames_torchcodec(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    device: str = "cpu",
    log_loaded_timestamps: bool = False,
    fps: float | None = None,
) -> torch.Tensor:'''

OLD_TC_INDEX = '''    # convert timestamps to frame indices
    frame_indices = [round(ts * average_fps) for ts in timestamps]'''

NEW_TC_INDEX = '''    # convert timestamps to frame indices. Prefer the dataset fps: container
    # average_fps is wrong when presentation timestamps were collapsed to 0.
    rate = float(fps) if fps is not None else float(average_fps)
    frame_indices = [int(round(float(ts) * rate)) for ts in timestamps]'''

OLD_TC_MISMATCH = '''    is_within_tol = min_ < tolerance_s
    if not is_within_tol.all():
        logging.warning(
            f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s=}), using closest frames."
            f"\\nvideo: {video_path}"
        )

    # get closest frames to the query timestamps
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])'''

NEW_TC_MISMATCH = '''    is_within_tol = min_ < tolerance_s
    if not is_within_tol.all():
        logging.warning(
            f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s=}); "
            f"keeping frame index round(timestamp * {rate}) instead of the closest frame."
            f"\\nvideo: {video_path}"
        )
        closest_frames = torch.stack(loaded_frames)
    else:
        # get closest frames to the query timestamps
        closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])'''

OLD_CALL = (
    "frames = decode_video_frames(video_path, query_ts, self.tolerance_s, self.video_backend)"
)
NEW_CALL = (
    "frames = decode_video_frames("
    "video_path, query_ts, self.tolerance_s, self.video_backend, fps=self.fps)"
)


def _once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        if new in text:
            return text
        raise SystemExit(f"patch anchor missing: {label}")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"patch anchor {label} matched {count} times")
    return text.replace(old, new, 1)


def patch_video_utils(text: str) -> str:
    if MARKER not in text:
        anchor = "def decode_video_frames_torchvision("
        if anchor not in text:
            raise SystemExit("video_utils.py has no decode_video_frames_torchvision")
        text = text.replace(anchor, HELPER + anchor, 1)
    text = _once(text, OLD_DISPATCH_SIG, NEW_DISPATCH_SIG, "dispatch signature")
    text = _once(text, OLD_DISPATCH_CALLS, NEW_DISPATCH_CALLS, "dispatch calls")
    text = _once(text, OLD_TV_SIG, NEW_TV_SIG, "torchvision signature")
    text = _once(text, OLD_TV_LOOP, NEW_TV_LOOP, "torchvision loop")
    text = _once(text, OLD_AFTER_FINALLY, NEW_AFTER_FINALLY, "collapsed return")
    text = _once(text, OLD_TV_MISMATCH, NEW_TV_MISMATCH, "torchvision mismatch")
    text = _once(text, OLD_TC_SIG, NEW_TC_SIG, "torchcodec signature")
    text = _once(text, OLD_TC_INDEX, NEW_TC_INDEX, "torchcodec index")
    text = _once(text, OLD_TC_MISMATCH, NEW_TC_MISMATCH, "torchcodec mismatch")
    if MARKER not in text or "fps=self.fps" in text:
        pass
    if "fps: float | None = None" not in text.split("def decode_video_frames(", 1)[1][:400]:
        raise SystemExit("fps argument was not added to decode_video_frames")
    return text


def patch_dataset(text: str) -> str:
    return _once(text, OLD_CALL, NEW_CALL, "LeRobotDataset._query_videos")


def video_utils_path(root: Path) -> Path:
    direct = root / "cigia_lerobot/src/lerobot/datasets/video_utils.py"
    if direct.is_file():
        return direct
    if root.name == "video_utils.py":
        return root
    raise SystemExit(f"no cigia_lerobot video_utils.py under {root}")


def apply_tree(root: Path, check: bool) -> str:
    video = video_utils_path(root)
    dataset = video.with_name("lerobot_dataset.py")
    if not dataset.is_file():
        raise SystemExit(f"missing {dataset}")
    video_text = video.read_text(encoding="utf-8")
    data_text = dataset.read_text(encoding="utf-8")
    new_video = patch_video_utils(video_text)
    new_data = patch_dataset(data_text)
    changed = new_video != video_text or new_data != data_text
    if check:
        if changed:
            raise SystemExit(f"MISSING frame-index decode: {video}")
        return f"OK frame-index decode {video}"
    if not changed:
        return f"OK already patched {video}"
    if new_video != video_text:
        bak = video.with_suffix(video.suffix + ".pre-videoindex.bak")
        if not bak.exists():
            bak.write_text(video_text, encoding="utf-8")
        video.write_text(new_video, encoding="utf-8")
    if new_data != data_text:
        bak = dataset.with_suffix(dataset.suffix + ".pre-videoindex.bak")
        if not bak.exists():
            bak.write_text(data_text, encoding="utf-8")
        dataset.write_text(new_data, encoding="utf-8")
    return f"PATCHED {video}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(apply_tree(args.root, args.check))


if __name__ == "__main__":
    main()
