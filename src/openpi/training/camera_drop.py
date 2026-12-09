"""Train-time per-camera dropout for π0.5.

Each sample independently drops the cameras named in ``camera_drop_prob``.
A dropped slot is a zero image with ``image_mask=False``, the same contract as
``drop_cameras``. One sample always keeps at least one camera that was present.
"""

from __future__ import annotations

import dataclasses
import random

import numpy as np

SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ALIASES = {
    "base_0_rgb": "base_0_rgb",
    "head": "base_0_rgb",
    "head_camera": "base_0_rgb",
    "left_wrist_0_rgb": "left_wrist_0_rgb",
    "left_wrist": "left_wrist_0_rgb",
    "right_wrist_0_rgb": "right_wrist_0_rgb",
    "right_wrist": "right_wrist_0_rgb",
}
_ORDER = {name: index for index, name in enumerate(SLOTS)}


def default_camera_drop_prob() -> dict[str, float]:
    """Training default: every camera is used."""
    return {"head": 0.0, "left_wrist": 0.0, "right_wrist": 0.0}


def normalize_camera_drop_prob(raw, *, hard_drop=()) -> dict[str, float]:
    """Map YAML camera names to model slots. Zero probabilities are omitted."""
    if not raw:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"camera_drop_prob 必须是相机到概率的映射，得到 {type(raw).__name__}")
    hard = {str(name) for name in hard_drop}
    unknown_hard = [name for name in hard if name not in SLOTS]
    if unknown_hard:
        raise ValueError(f"drop_cameras 只能是 {SLOTS}，得到 {unknown_hard}")
    out: dict[str, float] = {}
    for key, value in raw.items():
        slot = ALIASES.get(str(key))
        if slot is None:
            raise ValueError(
                "camera_drop_prob 的相机只能是 head、left_wrist、right_wrist"
                f"（或 {SLOTS}），得到 {key}"
            )
        prob = float(value)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"{key} 的丢掉概率必须在 0 到 1 之间，得到 {value}")
        if slot in hard:
            raise ValueError(f"{slot} 已经在 drop_cameras 里整段关掉，不要再写 camera_drop_prob")
        if slot in out:
            raise ValueError(f"{slot} 在 camera_drop_prob 里写了两次")
        if prob > 0.0:
            out[slot] = prob
    live = [slot for slot in SLOTS if slot not in hard]
    if live and all(out.get(slot, 0.0) >= 1.0 for slot in live):
        raise ValueError("camera_drop_prob 不能把剩下的每一路相机都设成必定丢掉")
    return out


def _mask_on(mask) -> bool:
    return bool(np.asarray(mask).reshape(-1)[0])


def apply_camera_drop(images: dict, masks: dict, probs: dict[str, float], rng: random.Random):
    """Return new image and mask dicts. ``probs`` values are drop probabilities."""
    live = [slot for slot in SLOTS if slot in images and _mask_on(masks.get(slot, True))]
    dropped = [slot for slot in live if rng.random() < float(probs.get(slot, 0.0))]
    if live and len(dropped) == len(live):
        keep = min(dropped, key=lambda slot: (float(probs.get(slot, 0.0)), _ORDER[slot]))
        dropped = [slot for slot in dropped if slot != keep]
    images = dict(images)
    masks = dict(masks)
    for slot in dropped:
        images[slot] = np.zeros_like(images[slot])
        masks[slot] = np.False_
    return images, masks


@dataclasses.dataclass
class CameraDropProb:
    """Per-sample dropout. Validation and inference leave this transform out."""

    probs: dict[str, float]

    def __call__(self, data: dict) -> dict:
        if not self.probs or "image" not in data or "image_mask" not in data:
            return data
        images, masks = apply_camera_drop(data["image"], data["image_mask"], self.probs, random.Random())
        out = dict(data)
        out["image"] = images
        out["image_mask"] = masks
        return out
