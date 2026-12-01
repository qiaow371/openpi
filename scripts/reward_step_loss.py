"""Per-step reward weights for π0.5 action chunks.

Sampling stays uniform. This module only multiplies the already-sampled
flow-matching error. Dense score 1 weighs 0.1, scores 2 and 3 weigh 1.0,
and a frame with no dense label weighs 1.0. A padded step weighs 0 and
drops out of both the numerator and the denominator.

The action frames are the caller's query indices. For the current π0.5
teleop setup those are image frame + 3 .. + 12 (horizon 10, delay 0.2 s
at 15 Hz). This file does not invent that offset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCORE_WEIGHT = {1: 0.1, 2: 1.0, 3: 1.0}
SCORE_LABEL = {1: "failure", 2: "suboptimal", 3: "normal"}
UNLABELED_WEIGHT = 1.0
SHORT_SCORE1_SEC = 0.5
SHORT_ABSORB_SCORES = {1, 2}
_RELABEL_KEYS = ("original_score", "relabel", "nearest_t0", "nearest_score")


def _restore_reward_score(row: dict) -> None:
    """Undo a previous short-span relabel so the rule can be applied again."""
    if "original_score" not in row:
        return
    score = int(row["original_score"])
    row["score"] = score
    if score in SCORE_WEIGHT:
        row["weight"] = SCORE_WEIGHT[score]
        row["label"] = SCORE_LABEL[score]
    for key in _RELABEL_KEYS:
        row.pop(key, None)


def align_short_score1(rows: list[dict], fps: float = 15.0) -> int:
    """Give score 1 or 2 spans shorter than 0.5 s the nearest stable reward.

    A stable span is anything that is not itself a score 1 or 2 shorter than
    0.5 s. Distance is the gap between the two frame intervals. A tie uses
    the closer midpoint, then the earlier span. Rows already relabeled are
    restored from original_score first, so applying this twice is the same
    as applying it once. The same rows are updated in place.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    for row in rows:
        _restore_reward_score(row)
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["episode"]), []).append(row)
    changed = 0
    for spans in grouped.values():
        spans.sort(key=lambda row: (int(row["t0"]), int(row["t1"])))

        def duration(row: dict) -> float:
            return (int(row["t1"]) - int(row["t0"])) / fps

        stable = [
            index
            for index, row in enumerate(spans)
            if not (int(row["score"]) in SHORT_ABSORB_SCORES and duration(row) < SHORT_SCORE1_SEC)
        ]
        for index, row in enumerate(spans):
            if int(row["score"]) not in SHORT_ABSORB_SCORES or duration(row) >= SHORT_SCORE1_SEC or not stable:
                continue
            start, end = int(row["t0"]), int(row["t1"])
            middle = (start + end) / 2

            def nearer(other_index: int) -> tuple:
                other = spans[other_index]
                other_start, other_end = int(other["t0"]), int(other["t1"])
                gap = max(0, start - other_end, other_start - end)
                center = abs(((other_start + other_end) / 2) - middle)
                return (gap, center, other_start)

            donor = spans[min(stable, key=nearer)]
            new_score = int(donor["score"])
            if new_score == int(row["score"]):
                continue
            row["original_score"] = int(row["score"])
            row["score"] = new_score
            row["weight"] = SCORE_WEIGHT[new_score]
            row["label"] = SCORE_LABEL[new_score]
            row["relabel"] = "short_score12_lt_0.5s"
            row["nearest_t0"] = int(donor["t0"])
            row["nearest_score"] = new_score
            changed += 1
    return changed


def load_reward_table(path: str | Path, fps: float = 15.0) -> dict[int, np.ndarray]:
    """Return episode -> float64 weight per local frame.

    The array length is the max exclusive end in that episode. Frames the
    file never mentions stay at 1.0. Overlaps and scores outside 1/2/3 raise.
    """
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    align_short_score1(rows, fps)
    segments: dict[int, list[tuple[int, int, float]]] = {}
    for row in rows:
        episode = int(row["episode"])
        start = int(row["t0"])
        end = int(row["t1"])
        score = int(row["score"])
        if end <= start:
            raise ValueError(f"empty reward span episode {episode} [{start},{end})")
        if score not in SCORE_WEIGHT:
            raise ValueError(f"reward score {score} is not 1, 2 or 3")
        segments.setdefault(episode, []).append((start, end, SCORE_WEIGHT[score]))

    tables: dict[int, np.ndarray] = {}
    for episode, spans in segments.items():
        spans.sort()
        length = spans[-1][1]
        weights = np.full(length, UNLABELED_WEIGHT, dtype=np.float64)
        covered = np.zeros(length, dtype=bool)
        for start, end, weight in spans:
            if covered[start:end].any():
                raise ValueError(f"overlapping reward spans in episode {episode}")
            weights[start:end] = weight
            covered[start:end] = True
        tables[episode] = weights
    return tables


def weights_for_frames(table: np.ndarray, frames: np.ndarray, padded: np.ndarray) -> np.ndarray:
    """Weight one chunk. `frames` and `padded` have shape [H]. Padded steps are 0."""
    frames = np.asarray(frames, dtype=np.int64)
    padded = np.asarray(padded, dtype=bool)
    if frames.shape != padded.shape:
        raise ValueError(f"frames {frames.shape} and pad {padded.shape} differ")
    out = np.full(frames.shape, UNLABELED_WEIGHT, dtype=np.float64)
    inside = (~padded) & (frames >= 0) & (frames < table.shape[0])
    out[inside] = table[frames[inside]]
    out[padded] = 0.0
    return out


def _numel(array) -> int:
    if hasattr(array, "numel"):
        return int(array.numel())
    return int(np.size(array))


def _broadcast_sum(factor, like):
    """Sum `factor` after it is broadcast to `like`.

    A trailing size-1 axis must be repeated across the action dimension.
    Summing before that repeat divides by H instead of H*D.
    """
    if not hasattr(factor, "ndim"):
        return factor * _numel(like)
    original_ndim = factor.ndim
    while factor.ndim < like.ndim:
        factor = factor[..., None]
    repeats = 1
    for factor_dim, like_dim in zip(factor.shape, like.shape, strict=True):
        if factor_dim == like_dim:
            continue
        if factor_dim != 1:
            raise ValueError(f"cannot broadcast {tuple(factor.shape)} onto {tuple(like.shape)}")
        repeats *= like_dim
    return factor.sum() * repeats, factor, original_ndim


def reduce_reward_loss(error, reward_weight, valid=None):
    """Weighted and unweighted means of a per-step error.

    `error` is [B, H] or [B, H, D]. `reward_weight` is [B, H], already 0 on
    padded steps. `valid` is an optional 0/1 mask broadcast to `error`.
    Both means divide by their own mask mass, so a constant 0.1 weight does
    not change the mean, and a mixed chunk down-weights only the 0.1 steps.
    """
    reward_mass, reward, _ = _broadcast_sum(reward_weight, error)
    if valid is None:
        weighted = (error * reward).sum() / reward_mass
        unweighted = error.sum() / _numel(error)
        return weighted, unweighted
    valid_mass, valid_b, _ = _broadcast_sum(valid, error)
    weighted_mass, _, _ = _broadcast_sum(valid_b * reward, error)
    weighted = (error * valid_b * reward).sum() / weighted_mass
    unweighted = (error * valid_b).sum() / valid_mass
    return weighted, unweighted
