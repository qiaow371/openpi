"""FLORA subtask sampling and per-step reward weights for π0.5.

Sampling and loss stay separate. Loss coefficients are unchanged by the
extra copy below. A subtask rate, a dense score, or a gripper multiplier
still scales the flow loss of a step that was already drawn. Human
ACCEPT or REJECT still only overwrites that loss coefficient.

After the action chunk exists, a whole anchor is listed twice when any
real action frame matches one of these flags. Other anchors stay once.
Several flags on the same anchor still add one copy, not one per flag.
The longer index is shuffled. The next epoch shuffles it again.

- Subtask: the frame's class rate is above 1. The largest class stays 1.
- Grip is a gripper close. Release is a gripper open. The segment hand
  selects the arm. Both use the same peak. smoothstep holds that peak on
  the plateau, then falls to 1 at that event's own radius. The window
  multiplier still only scales the loss.
- Dense: the frame's score is 3. Scores 1 and 2 do not add a copy.

PI05_GRIP_SAMPLE=1 lists every anchor once. A subtask rate above 1 and a
dense score of 3 do not add a second copy. This value stays with the
gripper loss weights. PI05_GRIP_SAMPLE=2 lists each close-window anchor
twice and does not multiply the flow loss. Do not set 2 together with
grip_peak_weight, PI05_GRIP_WEIGHT, or the per-hand weights.
PI05_GRIP_LEFT_WEIGHT and PI05_GRIP_RIGHT_WEIGHT still multiply the flow
loss inside that hand's own gripper-close window when the sample switch
is 1 or unset. PI05_GRIP_WEIGHT alone uses one multiplier for both hands.
Grip rows use grip_left_radius and grip_right_radius. Release rows use
release_left_radius and release_right_radius. The hand field selects the
arm. Both events keep peak 2 and the smoothstep fall. Overlap keeps the
larger multiplier.
PI05_GRIP_WINDOW_FRAMES defaults to 15: t1-7 through t1+7. An even length
uses before=(n-1)//2 and after=n//2. data.grip_weight_schedule chooses
the shape inside that window: constant fills every frame with the peak,
exponential is highest at t1 and is 1 at the radius edge, smoothstep keeps
the peak for grip_plateau frames on each side of t1 and then falls to 1 at
the radius. The smoothstep slope is 0 at both ends of that fall.

Class weights use the largest class as the baseline of 1. A rarer class
is listed twice, not drawn in proportion to the rate. A frame with no
merged subtask stays at 1. The anchor decision is the maximum over its
action frames. Reward weights are 0.1 or 1.0 on those same action frames.
Padded steps are 0 and leave both the numerator and the denominator.

Action frames come from the dataset query: observation row plus the action
delta already used to build the chunk. This module does not add its own delay.
"""

from __future__ import annotations

import contextvars
import json
import math
import os
from pathlib import Path

import numpy as np

_BATCH_REWARD = contextvars.ContextVar("flora_batch_reward", default=None)

SCORE_WEIGHT = {1: 0.1, 2: 1.0, 3: 1.0}
UNLABELED_REWARD = 1.0
UNLABELED_RATE = 1.0

# First word of a FLORA caption. Leftover verbs join move: they are real
# actions, not a sixth class. An empty label stays unlabeled.
_VERB = {
    "pick": "pick",
    "grasp": "pick",
    "put": "place",
    "place": "place",
    "drop": "place",
    "release": "place",
    "lay": "place",
    "open": "open",
    "close": "close",
    "move": "move",
    "return": "move",
    "push": "move",
    "pull": "move",
    "slide": "move",
}


def set_batch_reward(weight):
    """Remember the reward row for the loss reduced later in this same batch."""
    return _BATCH_REWARD.set(weight)


def reset_batch_reward(token) -> None:
    _BATCH_REWARD.reset(token)


def current_reward():
    return _BATCH_REWARD.get()


def merge_subtask(label: str) -> str | None:
    words = str(label or "").lower().replace(",", " ").replace(".", " ").split()
    if not words:
        return None
    mapped = _VERB.get(words[0])
    if mapped is not None:
        return mapped
    if words[0].isalpha():
        return "move"
    return None


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _span(row: dict) -> tuple[int, int]:
    if "t0" in row and "t1" in row:
        start, end = int(row["t0"]), int(row["t1"])
    else:
        start = int(row["start_frame"])
        end = int(row["end_frame"])
    if end <= start:
        raise ValueError(f"empty span [{start}, {end})")
    return start, end


def load_reward_table(path: Path, human_path: Path | None, lengths: dict[int, int], fps: float = 15.0) -> dict[int, np.ndarray]:
    """Episode-local reward. Missing frames stay 1. Human ACCEPT/REJECT overwrite Dense.

    Score 1 or 2 shorter than 0.5 s takes the nearest stable reward before the
    human span is applied.
    """
    from reward_step_loss import align_short_score1

    tables = {episode: np.full(length, UNLABELED_REWARD, dtype=np.float64) for episode, length in lengths.items()}
    covered: dict[int, np.ndarray] = {episode: np.zeros(length, dtype=bool) for episode, length in lengths.items()}
    dense_rows = _read_jsonl(path)
    align_short_score1(dense_rows, fps)
    for row in dense_rows:
        episode = int(row["episode"])
        if episode not in tables:
            continue
        start, end = _span(row)
        score = int(row["score"])
        if score not in SCORE_WEIGHT:
            raise ValueError(f"reward score {score} is not 1, 2 or 3")
        length = tables[episode].shape[0]
        if start < 0 or end > length:
            raise ValueError(f"reward span episode {episode} [{start}, {end}) outside 0..{length}")
        if covered[episode][start:end].any():
            raise ValueError(f"overlapping reward spans in episode {episode}")
        tables[episode][start:end] = SCORE_WEIGHT[score]
        covered[episode][start:end] = True
    if human_path is not None and human_path.is_file():
        for row in _read_jsonl(human_path):
            decision = str(row.get("decision") or "").upper()
            if decision not in {"ACCEPT", "REJECT"}:
                continue
            episode = int(row["episode"])
            if episode not in tables:
                continue
            start, end = _span(row)
            length = tables[episode].shape[0]
            start = max(0, start)
            end = min(length, end)
            if end <= start:
                continue
            tables[episode][start:end] = 1.0 if decision == "ACCEPT" else 0.1
    return tables


def class_weight_overrides() -> dict[str, float] | None:
    """Fixed class multipliers. Unset keeps inverse-frequency rates.

    A name left out of PI05_CLASS_WEIGHTS stays at the unlabeled rate of 1.
    close:2,move:1 does not require pick or place.
    """
    raw = os.environ.get("PI05_CLASS_WEIGHTS", "").strip()
    if not raw:
        return None
    allowed = {"pick", "place", "open", "close", "move"}
    parsed: dict[str, float] = {}
    for part in raw.split(","):
        name, value_text = part.split(":")
        key = name.strip().lower()
        if key not in allowed:
            raise ValueError("PI05_CLASS_WEIGHTS name must be one of %s, got %s" % (sorted(allowed), key))
        if key in parsed:
            raise ValueError("PI05_CLASS_WEIGHTS repeats %s: %s" % (key, raw))
        value = float(value_text)
        if not (value > 0) or value != value or value == float("inf"):
            raise ValueError("PI05_CLASS_WEIGHTS must be finite and positive, got %s" % raw)
        parsed[key] = value
    if not parsed:
        raise ValueError("PI05_CLASS_WEIGHTS is empty: %s" % raw)
    return parsed


def _positive_weight(name: str, raw: str) -> float:
    value = float(raw)
    if not (value > 0) or value != value or value == float("inf"):
        raise ValueError("%s must be finite and positive, got %s" % (name, raw))
    return value


def grip_sample_copies(explicit: int | str | None = None) -> int | None:
    """How many times a train anchor is listed. Unset leaves the old sampler.

    data.grip_sample wins when the loader passes it. Otherwise PI05_GRIP_SAMPLE
    is read. 1 lists every anchor once: a subtask rate above 1 and a dense
    score of 3 do not add a second copy, and the gripper loss weights still
    multiply flow loss. 2 lists each close-window anchor twice and does not
    multiply flow loss. 2 cannot be combined with grip_peak_weight,
    PI05_GRIP_WEIGHT, or the per-hand weights.
    """
    if explicit is not None and str(explicit).strip() not in {"", "None", "null"}:
        raw = str(explicit).strip()
    else:
        raw = os.environ.get("PI05_GRIP_SAMPLE", "").strip()
    if not raw:
        return None
    if raw not in {"1", "2"}:
        raise ValueError("PI05_GRIP_SAMPLE must be 1 or 2, got %s" % raw)
    if raw == "2" and (
        os.environ.get("PI05_GRIP_WEIGHT", "").strip()
        or os.environ.get("PI05_GRIP_LEFT_WEIGHT", "").strip()
        or os.environ.get("PI05_GRIP_RIGHT_WEIGHT", "").strip()
    ):
        raise ValueError("PI05_GRIP_SAMPLE=2 does not multiply loss; unset PI05_GRIP_WEIGHT and the per-hand weights")
    return int(raw)


def grip_window_weights() -> tuple[float, float] | None:
    """Left and right flow-loss multipliers for each hand's close window.

    Set PI05_GRIP_LEFT_WEIGHT and PI05_GRIP_RIGHT_WEIGHT together, or set
    PI05_GRIP_WEIGHT alone for the same multiplier on both hands. Unset
    leaves the subtask loss path in place. The numbers multiply flow loss.
    A close-window anchor is also listed twice. Open is not.
    """
    left_raw = os.environ.get("PI05_GRIP_LEFT_WEIGHT", "").strip()
    right_raw = os.environ.get("PI05_GRIP_RIGHT_WEIGHT", "").strip()
    both_raw = os.environ.get("PI05_GRIP_WEIGHT", "").strip()
    if (left_raw or right_raw) and both_raw:
        raise ValueError("set left and right grip weights, or PI05_GRIP_WEIGHT, not both")
    if left_raw or right_raw:
        if not left_raw or not right_raw:
            raise ValueError("PI05_GRIP_LEFT_WEIGHT and PI05_GRIP_RIGHT_WEIGHT must both be set")
        return (
            _positive_weight("PI05_GRIP_LEFT_WEIGHT", left_raw),
            _positive_weight("PI05_GRIP_RIGHT_WEIGHT", right_raw),
        )
    if not both_raw:
        return None
    value = _positive_weight("PI05_GRIP_WEIGHT", both_raw)
    return value, value


def grip_hands(explicit: str | None = None) -> str | None:
    """Which close windows are raised: left, right, or both."""
    raw = explicit if explicit is not None else os.environ.get("PI05_GRIP_HANDS", "")
    raw = str(raw).strip().lower()
    if not raw or raw == "none":
        return None
    if raw not in {"left", "right", "both"}:
        raise ValueError("grip_hands must be left, right, or both, got %s" % raw)
    return raw


def grip_peak_weight(explicit: float | None = None) -> float | None:
    """Weight at the close frame. Frames outside the radius stay 1."""
    if explicit is not None and str(explicit).strip() not in {"", "None"}:
        return _positive_weight("grip_peak_weight", str(explicit))
    raw = os.environ.get("PI05_GRIP_PEAK_WEIGHT", "").strip()
    if not raw:
        return None
    return _positive_weight("PI05_GRIP_PEAK_WEIGHT", raw)


def grip_plateau(explicit: int | None = None) -> int:
    """Frames on each side of t1 that stay at the peak. The close frame is included.

    Unset uses 3, so t1-3 through t1+3 stay at the peak when the radius is 7.
    """
    if explicit is not None and str(explicit).strip() not in {"", "None"}:
        value = int(explicit)
    else:
        raw = os.environ.get("PI05_GRIP_PLATEAU", "").strip()
        value = 3 if not raw else int(raw)
    if value < 0:
        raise ValueError("grip_plateau must be >= 0, got %s" % value)
    return value


def grip_hand_plateaus(
    plateau: int | None = None,
    left: int | None = None,
    right: int | None = None,
) -> tuple[int, int]:
    """Plateau for each hand. An unset side uses grip_plateau."""
    shared = grip_plateau(plateau)

    def side(explicit: int | None, env_name: str) -> int | None:
        if explicit is not None and str(explicit).strip() not in {"", "None"}:
            value = int(explicit)
        else:
            raw = os.environ.get(env_name, "").strip()
            if not raw:
                return None
            value = int(raw)
        if value < 0:
            raise ValueError("%s must be >= 0, got %s" % (env_name, value))
        return value

    left_plateau = side(left, "PI05_GRIP_LEFT_PLATEAU")
    right_plateau = side(right, "PI05_GRIP_RIGHT_PLATEAU")
    return (
        shared if left_plateau is None else left_plateau,
        shared if right_plateau is None else right_plateau,
    )


def grip_radius(explicit: int | None = None) -> int | None:
    """Frames from the close frame to the edge. Outside this radius the weight is 1."""
    if explicit is not None and str(explicit).strip() not in {"", "None"}:
        value = int(explicit)
    else:
        raw = os.environ.get("PI05_GRIP_RADIUS", "").strip()
        if not raw:
            return None
        value = int(raw)
    if value < 0:
        raise ValueError("grip_radius must be >= 0, got %s" % value)
    return value


def grip_hand_radii(
    radius: int | None = None,
    left: int | None = None,
    right: int | None = None,
) -> tuple[int, int]:
    """Radius for each hand. An unset side uses grip_radius.

    grip_left_radius and grip_right_radius override that shared radius.
    Both unset sides stay on PI05_GRIP_WINDOW_FRAMES when grip_radius is also unset.
    """
    shared = grip_radius(radius)
    if shared is None:
        _, shared_left, shared_right = grip_window_span()
    else:
        shared_left = shared_right = shared

    def side(explicit: int | None, env_name: str) -> int | None:
        if explicit is not None and str(explicit).strip() not in {"", "None"}:
            value = int(explicit)
        else:
            raw = os.environ.get(env_name, "").strip()
            if not raw:
                return None
            value = int(raw)
        if value < 0:
            raise ValueError("%s must be >= 0, got %s" % (env_name, value))
        return value

    left_radius = side(left, "PI05_GRIP_LEFT_RADIUS")
    right_radius = side(right, "PI05_GRIP_RIGHT_RADIUS")
    return (
        shared_left if left_radius is None else left_radius,
        shared_right if right_radius is None else right_radius,
    )


def grip_radius_span(radius: int | None = None) -> tuple[int, int, int]:
    """Window length, frames before t1, and frames after t1.

    A set radius R covers t1-R through t1+R. Unset keeps PI05_GRIP_WINDOW_FRAMES.
    """
    resolved = grip_radius(radius)
    if resolved is None:
        return grip_window_span()
    return 2 * resolved + 1, resolved, resolved


def grip_loss_peaks(peak: float | None = None, hands: str | None = None) -> tuple[float, float] | None:
    """Left and right peaks. Both hands use the same peak. An unselected hand stays 1.

    YAML grip_peak_weight replaces the environment multipliers. Unset peak and
    unset hands keep PI05_GRIP_WEIGHT or the per-hand weights. The fall from
    that peak to 1 is the smoothstep schedule, using each hand's own plateau
    and radius.
    """
    peak_value = grip_peak_weight(peak)
    hand = grip_hands(hands)
    if peak_value is None and hand is None:
        return grip_window_weights()
    if peak_value is None:
        env = grip_window_weights()
        if env is None:
            raise ValueError("grip_hands is set but grip_peak_weight is missing")
        left, right = env
    else:
        left = right = peak_value
    if hand == "left":
        right = 1.0
    elif hand == "right":
        left = 1.0
    return left, right


def grip_weight_schedule(explicit: str | None = None) -> str:
    """constant fills the close window. exponential and smoothstep end at 1.

    YAML data.grip_weight_schedule wins when the loader passes it.
    Otherwise PI05_GRIP_WEIGHT_SCHEDULE is used. Unset stays constant.
    """
    raw = explicit if explicit is not None else os.environ.get("PI05_GRIP_WEIGHT_SCHEDULE", "")
    raw = str(raw).strip().lower()
    if not raw or raw == "none":
        return "constant"
    if raw not in {"constant", "exponential", "smoothstep"}:
        raise ValueError("grip_weight_schedule must be constant, exponential, or smoothstep, got %s" % raw)
    return raw


def grip_exponential_weight(distance: int, radius: int, peak: float) -> float:
    """Peak at the close frame, 1 at the radius edge.

    τ is the radius R: the distance from the peak frame to the frame whose
    weight is 1. It is not a separate setting.

    w(d) = 1 + (peak-1) * (e^{-d/R} - e^{-1}) / (1 - e^{-1}).
    """
    peak = float(peak)
    distance = int(distance)
    radius = int(radius)
    if distance <= 0 or radius <= 0 or peak <= 1.0:
        return peak if distance <= 0 else 1.0
    if distance >= radius:
        return 1.0
    edge = math.exp(-1.0)
    mix = (math.exp(-distance / radius) - edge) / (1.0 - edge)
    return 1.0 + (peak - 1.0) * mix


def grip_smoothstep_weight(distance: int, plateau: int, radius: int, peak: float) -> float:
    """Peak on the close plateau, 1 at the radius edge.

    d <= plateau stays at the peak, including the close frame. d >= radius is 1.
    Between them, t = (d - plateau) / (radius - plateau) and
    w = peak * (1 - s) + s with s = t^2 * (3 - 2t). The slope is 0 at both ends.
    """
    peak = float(peak)
    distance = int(distance)
    plateau = int(plateau)
    radius = int(radius)
    if plateau > radius:
        raise ValueError("grip_plateau must be <= grip_radius, got plateau=%s radius=%s" % (plateau, radius))
    if distance <= plateau or peak <= 1.0:
        return peak if distance <= plateau else 1.0
    if distance >= radius or radius == plateau:
        return 1.0
    t = (distance - plateau) / float(radius - plateau)
    smooth = t * t * (3.0 - 2.0 * t)
    return peak * (1.0 - smooth) + smooth


def grip_window_span() -> tuple[int, int, int]:
    """Inclusive window length, frames before t1, and frames after t1.

    Unset PI05_GRIP_WINDOW_FRAMES keeps 15 frames: t1-7 through t1+7.
    Odd lengths are symmetric. Even lengths use before=(n-1)//2 and after=n//2.
    """
    raw = os.environ.get("PI05_GRIP_WINDOW_FRAMES", "").strip()
    window = 15 if not raw else int(raw)
    if window < 1:
        raise ValueError("PI05_GRIP_WINDOW_FRAMES must be a positive integer, got %s" % raw)
    before = (window - 1) // 2
    after = window // 2
    if before + 1 + after != window:
        raise ValueError("gripper window span does not add up: %s %s %s" % (window, before, after))
    return window, before, after


def load_grip_window_rates(
    path: Path,
    episodes: set[int],
    lengths: dict[int, int],
    left_weight: float,
    right_weight: float,
    before: int,
    after: int,
    schedule: str = "constant",
    plateau: int | None = None,
    left_radius: int | None = None,
    right_radius: int | None = None,
    left_plateau: int | None = None,
    right_plateau: int | None = None,
    release_left_radius: int | None = None,
    release_right_radius: int | None = None,
    release_left_plateau: int | None = None,
    release_right_plateau: int | None = None,
) -> dict[int, np.ndarray]:
    """Per-frame flow-loss multiplier for grip and release windows.

    Grip is gripper close and uses the grip radii and plateaus. Release is
    gripper open and uses the release radii and plateaus. An unset release
    side uses that arm's grip radius or plateau. The row's hand field
    selects the arm. Both events use the same peak. t1 is the key frame.
    A frame covered by several windows keeps the larger multiplier. Frames
    outside every window stay 1. constant writes the peak on every window
    frame. exponential is the peak at t1 and 1 at the radius edge.
    smoothstep holds the peak for plateau frames on each side of t1, then
    falls to 1 at that event's radius. This multiplies flow loss.
    PI05_GRIP_SAMPLE=1 does not list the anchor again. A second listing is
    only PI05_GRIP_SAMPLE=2.
    """
    if before < 0 or after < 0 or before + after < 0:
        raise ValueError("gripper window must cover t1, got before=%s after=%s" % (before, after))
    schedule = grip_weight_schedule(schedule)
    if schedule == "smoothstep":
        flat_left, flat_right = grip_hand_plateaus(plateau, left_plateau, right_plateau)
        release_flat_left, release_flat_right = grip_hand_plateaus(
            plateau,
            left_plateau if release_left_plateau is None else release_left_plateau,
            right_plateau if release_right_plateau is None else release_right_plateau,
        )
    else:
        flat_left = flat_right = release_flat_left = release_flat_right = 0
    def _span(side_radius: int | None) -> tuple[int, int]:
        if side_radius is None:
            return before, after
        return int(side_radius), int(side_radius)

    hand_weight = {"left": float(left_weight), "right": float(right_weight)}
    event_flat = {
        "gripper close": {"left": flat_left, "right": flat_right},
        "gripper open": {"left": release_flat_left, "right": release_flat_right},
    }
    event_span = {
        "gripper close": {"left": _span(left_radius), "right": _span(right_radius)},
        "gripper open": {
            "left": _span(left_radius if release_left_radius is None else release_left_radius),
            "right": _span(right_radius if release_right_radius is None else release_right_radius),
        },
    }
    rates = {
        episode: np.full(lengths[episode], UNLABELED_RATE, dtype=np.float64)
        for episode in episodes
        if episode in lengths
    }
    for row in _read_jsonl(path):
        episode = int(row["episode"])
        rate = rates.get(episode)
        if rate is None:
            continue
        label = str(row.get("label") or "")
        if label not in {"gripper close", "gripper open"}:
            continue
        hand = str(row.get("hand") or "").lower()
        if hand not in hand_weight:
            continue
        key_frame = int(row["t1"])
        span_before, span_after = event_span[label][hand]
        start = max(0, key_frame - span_before)
        end = min(len(rate), key_frame + span_after + 1)
        if end <= start:
            continue
        peak = hand_weight[hand]
        if schedule == "constant":
            rate[start:end] = np.maximum(rate[start:end], peak)
            continue
        for frame in range(start, end):
            distance = abs(frame - key_frame)
            radius = span_before if frame < key_frame else span_after
            if schedule == "smoothstep":
                weight = grip_smoothstep_weight(distance, event_flat[label][hand], radius, peak)
            else:
                weight = grip_exponential_weight(distance, radius, peak)
            if weight > rate[frame]:
                rate[frame] = weight
    return rates


def load_subtask_rates(path: Path, episodes: set[int], lengths: dict[int, int]) -> dict[int, np.ndarray]:
    """Per-frame sampling rate. Train episodes only. Overlap keeps the higher rate."""
    classes: dict[int, list[list[str]]] = {
        episode: [[] for _ in range(lengths[episode])] for episode in episodes if episode in lengths
    }
    for row in _read_jsonl(path):
        episode = int(row["episode"])
        slots = classes.get(episode)
        if slots is None:
            continue
        name = merge_subtask(str(row.get("label") or ""))
        if name is None:
            continue
        start, end = _span(row)
        start = max(0, start)
        end = min(len(slots), end)
        for frame in range(start, end):
            if name not in slots[frame]:
                slots[frame].append(name)
    counts: dict[str, int] = {}
    for slots in classes.values():
        for names in slots:
            for name in names:
                counts[name] = counts.get(name, 0) + 1
    largest = max(counts.values()) if counts else 1
    fixed = class_weight_overrides()
    rates = {}
    for episode, slots in classes.items():
        rate = np.full(len(slots), UNLABELED_RATE, dtype=np.float64)
        for frame, names in enumerate(slots):
            if not names:
                continue
            if fixed is not None:
                chosen = [fixed[name] for name in names if name in fixed]
                rate[frame] = max(chosen) if chosen else UNLABELED_RATE
            else:
                rate[frame] = max(largest / counts[name] for name in names)
        rates[episode] = rate
    return rates


def action_local_frames(frame_column, hf_index, deltas, episode_id, episode_from, episode_to):
    """Local frame_index of each action step, and a pad mask.

    `hf_index` is the resolved dataset row of the observation. Deltas are the
    action key's query deltas. Padding matches LeRobot: a step outside
    [episode_from, episode_to) is padded. Returned frames are the parquet
    frame_index of the queried row; padded positions are -1.
    """
    frame_column = np.asarray(frame_column)
    hf_index = np.asarray(hf_index, dtype=np.int64)
    deltas = np.asarray(deltas, dtype=np.int64)
    episode_id = np.asarray(episode_id, dtype=np.int64)
    query = hf_index[:, None] + deltas[None, :]
    start = np.asarray(episode_from, dtype=np.int64)[episode_id]
    end = np.asarray(episode_to, dtype=np.int64)[episode_id]
    padded = (query < start[:, None]) | (query >= end[:, None])
    clamped = np.clip(query, start[:, None], end[:, None] - 1)
    frames = frame_column[clamped]
    frames = np.array(frames, dtype=np.int64, copy=True)
    frames[padded] = -1
    return frames, padded


def anchor_sample_weights(frames, padded, rates_by_episode, episode_ids) -> np.ndarray:
    """One weight per anchor: max subtask rate on its real action frames."""
    frames = np.asarray(frames)
    padded = np.asarray(padded, dtype=bool)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    weights = np.ones(frames.shape[0], dtype=np.float64)
    for index in range(frames.shape[0]):
        rate = rates_by_episode.get(int(episode_ids[index]))
        chosen = UNLABELED_RATE
        if rate is not None:
            for frame, is_pad in zip(frames[index], padded[index], strict=True):
                if is_pad or frame < 0 or frame >= rate.shape[0]:
                    continue
                chosen = max(chosen, float(rate[int(frame)]))
        weights[index] = chosen
    return weights


def repeat_indices(count: int, double: np.ndarray) -> np.ndarray:
    """List every anchor once, then one extra copy of each flagged anchor."""
    mask = np.asarray(double, dtype=bool)
    if mask.shape != (count,):
        raise ValueError(f"double mask {mask.shape} does not match {count}")
    base = np.arange(count, dtype=np.int64)
    if not bool(mask.any()):
        return base
    return np.concatenate([base, base[mask]])


def double_sample_weights(frames, padded, rate_tables, episode_ids) -> np.ndarray | None:
    """1 or 2 per anchor. None when every anchor stays once.

    A table value above 1 on any real action frame lists that anchor twice.
    Extra tables do not add further copies.
    """
    frames = np.asarray(frames)
    weights = np.ones(frames.shape[0], dtype=np.float64)
    for table in rate_tables:
        if not table:
            continue
        found = anchor_sample_weights(frames, padded, table, episode_ids)
        weights = np.maximum(weights, np.where(found > 1.0, 2.0, 1.0))
    if np.all(weights == 1.0):
        return None
    return weights


def load_score3_double_rates(
    path: Path, episodes: set[int], lengths: dict[int, int], fps: float = 15.0
) -> dict[int, np.ndarray]:
    """2 on dense score-3 frames, 1 elsewhere. Scores 1 and 2 stay 1.

    Short score-1 and score-2 spans follow the same alignment as the loss
    table. A score of 3 that lands on a frame stays 2 even if another span
    overlaps it. Human ACCEPT and REJECT are not read here.
    """
    from reward_step_loss import align_short_score1

    rows = _read_jsonl(path)
    align_short_score1(rows, fps)
    tables = {
        episode: np.ones(lengths[episode], dtype=np.float64)
        for episode in episodes
        if episode in lengths
    }
    for row in rows:
        episode = int(row["episode"])
        table = tables.get(episode)
        if table is None or int(row["score"]) != 3:
            continue
        start, end = _span(row)
        start = max(0, start)
        end = min(len(table), end)
        if end <= start:
            continue
        table[start:end] = 2.0
    return tables


def loss_source() -> str:
    """Which per-step coefficient multiplies the flow loss."""
    source = os.environ.get("PI05_LOSS_SOURCE", "subtask").strip().lower()
    if source not in {"reward", "subtask"}:
        raise ValueError("PI05_LOSS_SOURCE must be reward or subtask, got {0}".format(source))
    return source


def subtask_loss_for_anchors(frames, padded, rates_by_episode, episode_ids) -> np.ndarray:
    """Per-step loss coefficient from the subtask rate. Reward is not used.

    A padded step is 0. A frame with no merged subtask is 1. An annotated
    frame uses largest_class_frames / class_frames, the same rate as sampling.
    """
    frames = np.asarray(frames)
    padded = np.asarray(padded, dtype=bool)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    out = np.ones(frames.shape, dtype=np.float32)
    for index in range(frames.shape[0]):
        rate = rates_by_episode.get(int(episode_ids[index]))
        for step, (frame, is_pad) in enumerate(zip(frames[index], padded[index], strict=True)):
            if is_pad or frame < 0:
                out[index, step] = 0.0
            elif rate is None or frame >= rate.shape[0]:
                out[index, step] = UNLABELED_RATE
            else:
                out[index, step] = float(rate[int(frame)])
    return out


def reward_for_anchors(frames, padded, reward_by_episode, episode_ids) -> np.ndarray:
    frames = np.asarray(frames)
    padded = np.asarray(padded, dtype=bool)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    out = np.ones(frames.shape, dtype=np.float32)
    for index in range(frames.shape[0]):
        table = reward_by_episode.get(int(episode_ids[index]))
        for step, (frame, is_pad) in enumerate(zip(frames[index], padded[index], strict=True)):
            if is_pad or frame < 0:
                out[index, step] = 0.0
            elif table is None or frame >= table.shape[0]:
                out[index, step] = UNLABELED_REWARD
            else:
                out[index, step] = float(table[int(frame)])
    return out


def weighted_flow_loss(losses, reward_weight, *, real_dims: int | None):
    """Mean of elementwise flow MSE, each step multiplied by its reward.

    `losses` is [B, H, D]. `reward_weight` is [B, H]. A constant weight does
    not change the mean. `real_dims` limits the average to the leading action
    channels; None averages every channel, including pad.
    """
    import torch

    if not isinstance(losses, torch.Tensor) or losses.ndim != 3:
        raise ValueError("flow loss must be [B, H, D]")
    selected = losses if real_dims is None else losses[..., :real_dims]
    weight = torch.as_tensor(reward_weight, device=selected.device, dtype=selected.dtype)
    if weight.shape != selected.shape[:2]:
        raise ValueError(f"reward weight {tuple(weight.shape)} does not match {tuple(selected.shape[:2])}")
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("reward weights must be finite and nonnegative")
    factor = weight.detach().unsqueeze(-1)
    denominator = factor.expand_as(selected).sum()
    if float(denominator.detach()) <= 0:
        raise ValueError("no positively weighted action steps")
    return (selected * factor).sum() / denominator


class RewardTaggedDataset:
    """Attach [H] reward weights without changing the underlying sample."""

    def __init__(self, dataset, rewards: np.ndarray):
        self._dataset = dataset
        self._rewards = np.asarray(rewards, dtype=np.float32)
        if len(dataset) != self._rewards.shape[0]:
            raise ValueError("reward rows do not match the dataset")

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        position = index.__index__()
        item = self._dataset[position]
        if not isinstance(item, dict):
            raise TypeError("FLORA reward tagging expects a dict sample")
        tagged = dict(item)
        tagged["reward_weight"] = self._rewards[position]
        return tagged


class DistributedWeightedSampler:
    """Same doubled index on every rank, shuffled, then a stride shard.

    A weight above 1 lists that anchor twice. Weight 1 lists it once.
    One epoch has floor(expanded / world) samples per rank, so the step
    count matches DistributedSampler(drop_last=True) on the longer index.
    set_epoch shuffles that index again.
    """

    def __init__(self, weights, num_replicas: int, rank: int, seed: int):
        import torch

        self.weights = torch.as_tensor(weights, dtype=torch.double)
        if self.weights.ndim != 1 or int(self.weights.numel()) < 1:
            raise ValueError("sample weights must be a non-empty vector")
        if not torch.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError("sample weights must be finite and positive")
        if num_replicas < 1 or not 0 <= rank < num_replicas:
            raise ValueError(f"bad rank {rank} of {num_replicas}")
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        expanded = int(self.weights.numel()) + int((self.weights > 1).sum().item())
        self.num_samples = expanded // self.num_replicas
        if self.num_samples < 1:
            raise ValueError("dataset is smaller than the number of ranks")

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        import torch

        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        listed = repeat_indices(int(self.weights.numel()), (self.weights > 1).detach().cpu().numpy())
        order = torch.randperm(int(listed.shape[0]), generator=generator).numpy()
        shuffled = listed[order]
        total = self.num_samples * self.num_replicas
        drawn = shuffled[:total]
        return iter(drawn[self.rank : total : self.num_replicas].tolist())


def unwrap_index_chain(dataset):
    """Return the LeRobot dataset and index maps from outer wrapper to it."""
    chain = []
    node = dataset
    for _ in range(8):
        name = type(node).__name__
        if name == "TransformedDataset":
            node = node._dataset
        elif name == "FilterByEpisode":
            chain.append(list(node._idxs))
            node = node._dataset
        elif name == "IndexedSubset":
            chain.append(list(node._indices))
            node = node._dataset
        elif name == "MemoryFrames":
            node = node._dataset
        else:
            return node, chain
    raise RuntimeError("dataset wrappers are nested too deeply")


def resolve_index(chain: list[list[int]], index: int) -> int:
    for table in chain:
        index = table[index]
    return index


def _as_int_array(column) -> np.ndarray:
    if hasattr(column, "to_pylist"):
        column = column.to_pylist()
    values = []
    for item in column:
        values.append(int(item.item() if hasattr(item, "item") else item))
    return np.asarray(values, dtype=np.int64)


def build_for_dataset(
    raw,
    chain: list[list[int]],
    length: int,
    action_key: str,
    split: str,
    schedule: str | None = None,
    peak: float | None = None,
    radius: int | None = None,
    hands: str | None = None,
    plateau: int | None = None,
    left_radius: int | None = None,
    right_radius: int | None = None,
    left_plateau: int | None = None,
    right_plateau: int | None = None,
    grip_sample: int | str | None = None,
    release_left_radius: int | None = None,
    release_right_radius: int | None = None,
    release_left_plateau: int | None = None,
    release_right_plateau: int | None = None,
):
    """Reward rows and a doubled anchor index for one loader split.

    Validation is unchanged: it returns no reward rows and no sampling weights.
    Missing sidecars also leave the loader unchanged. A returned weight of 2
    lists that anchor twice. The loss rows are not expanded.
    """
    if split != "train" or length < 1:
        return None, None
    root = Path(raw.meta.root)
    reward_path = root / "meta" / "reward_segments.jsonl"
    subtask_path = root / "meta" / "subtask_segments_flora.jsonl"
    grip_path = root / "meta" / "gripper_open_close_segments.jsonl"
    if not grip_path.is_file():
        grip_path = root / "meta" / "gripper_close_segments.jsonl"
    human_path = root / "meta" / "reward_human.jsonl"
    sample_copies = grip_sample_copies(grip_sample)
    # Sample 2 lists the window again and does not multiply flow loss.
    # A dataclass default peak must not turn that into a loss weight.
    if sample_copies == 2:
        grip = None
    else:
        grip = grip_loss_peaks(peak, hands)
    if grip is not None and not grip_path.is_file():
        raise ValueError("gripper window weights are set but %s is missing" % grip_path)
    if sample_copies == 2 and not grip_path.is_file():
        raise ValueError("PI05_GRIP_SAMPLE=2 needs %s" % grip_path)
    if grip is None and sample_copies is None and not reward_path.is_file() and not subtask_path.is_file():
        return None, None
    import logging

    logging.getLogger(__name__).info("FLORA sidecars from %s", root)
    deltas = (getattr(raw, "delta_indices", None) or {}).get(action_key)
    if not deltas:
        raise ValueError(f"no action query deltas for {action_key}")

    hf_index = np.asarray([raw._resolve_sample_index(resolve_index(chain, i)) for i in range(length)], dtype=np.int64)
    frame_column = _as_int_array(raw.hf_dataset["frame_index"])
    episode_column = _as_int_array(raw.hf_dataset["episode_index"])
    episode_id = episode_column[hf_index]
    bounds = raw.episode_data_index
    frames, padded = action_local_frames(
        frame_column,
        hf_index,
        deltas,
        episode_id,
        _as_int_array(bounds["from"]),
        _as_int_array(bounds["to"]),
    )
    train_episodes = {int(episode) for episode in episode_id.tolist()}
    lengths = {}
    info_episodes = root / "meta" / "episodes.jsonl"
    if info_episodes.is_file():
        for row in _read_jsonl(info_episodes):
            episode = int(row["episode_index"])
            if episode in train_episodes:
                lengths[episode] = int(row.get("length") or row["num_frames"])
    for episode in train_episodes:
        lengths.setdefault(episode, int(frame_column[episode_column == episode].max()) + 1)

    if sample_copies == 2:
        if not grip_path.is_file():
            raise ValueError("PI05_GRIP_SAMPLE=2 needs %s" % grip_path)
        window, before, after = grip_radius_span(radius)
        sample_left, sample_right = grip_hand_radii(radius, left_radius, right_radius)
        sample_rates = load_grip_window_rates(
            grip_path, train_episodes, lengths, 2.0, 2.0, before, after,
            left_radius=sample_left, right_radius=sample_right,
            release_left_radius=release_left_radius, release_right_radius=release_right_radius,
            release_left_plateau=release_left_plateau, release_right_plateau=release_right_plateau,
        )
        sample_weights = double_sample_weights(frames, padded, [sample_rates], episode_id)
        doubled = int(np.count_nonzero(sample_weights > 1.0)) if sample_weights is not None else 0
        logging.getLogger(__name__).info(
            "gripper sample x2 window=%s before=%s after=%s doubled=%s/%s left_radius=%s right_radius=%s; close and open of both arms are listed; loss is not multiplied",
            window,
            before,
            after,
            doubled,
            length,
            sample_left,
            sample_right,
        )
        return None, sample_weights

    subtask_rates = load_subtask_rates(subtask_path, train_episodes, lengths) if subtask_path.is_file() else None
    grip_rates = None
    grip_log = None
    if grip is not None:
        left_weight, right_weight = grip
        window, before, after = grip_radius_span(radius)
        side_left, side_right = grip_hand_radii(radius, left_radius, right_radius)
        flat_left, flat_right = grip_hand_plateaus(plateau, left_plateau, right_plateau)
        schedule_name = grip_weight_schedule(schedule)
        grip_rates = load_grip_window_rates(
            grip_path,
            train_episodes,
            lengths,
            left_weight,
            right_weight,
            before,
            after,
            schedule_name,
            plateau,
            side_left,
            side_right,
            flat_left,
            flat_right,
            release_left_radius,
            release_right_radius,
            release_left_plateau,
            release_right_plateau,
        )
        grip_log = (
            left_weight, right_weight, window, before, after, schedule_name,
            flat_left, flat_right, side_left, side_right,
        )
    if sample_copies == 1:
        sample_weights = None
        logging.getLogger(__name__).info(
            "PI05_GRIP_SAMPLE=1 lists each anchor once; subtask rate>1 and dense score 3 are not listed again"
        )
    else:
        dense_rates = (
            load_score3_double_rates(reward_path, train_episodes, lengths) if reward_path.is_file() else None
        )
        sample_weights = double_sample_weights(
            frames, padded, [subtask_rates, dense_rates], episode_id
        )
        if sample_weights is not None:
            doubled = int(np.count_nonzero(sample_weights > 1.0))
            logging.getLogger(__name__).info(
                "sample index lists %s/%s anchors twice (subtask rate>1, dense score 3); gripper loss weight does not add a copy; loss coefficients are unchanged",
                doubled,
                length,
            )
    if grip_rates is not None:
        left_weight, right_weight, window, before, after, schedule_name, flat_left, flat_right, side_left, side_right = grip_log
        rewards = subtask_loss_for_anchors(frames, padded, grip_rates, episode_id)
        logging.getLogger(__name__).info(
            "gripper loss multiplier left=%s right=%s window=%s before=%s after=%s schedule=%s left_plateau=%s right_plateau=%s left_radius=%s right_radius=%s; hand is read from the segment; min=%s max=%s",
            left_weight,
            right_weight,
            window,
            before,
            after,
            schedule_name,
            flat_left,
            flat_right,
            side_left,
            side_right,
            float(rewards.min()) if rewards.size else None,
            float(rewards.max()) if rewards.size else None,
        )
        return rewards, sample_weights
    rates = subtask_rates

    source = loss_source()
    rewards = None
    if source == "subtask":
        if rates is None:
            logging.getLogger(__name__).warning("PI05_LOSS_SOURCE=subtask but no subtask rates; loss stays unweighted")
        else:
            rewards = subtask_loss_for_anchors(frames, padded, rates, episode_id)
            logging.getLogger(__name__).info(
                "subtask loss weights on action frames; dense reward is not applied; class_weights=%s min=%s max=%s",
                class_weight_overrides(),
                float(rewards.min()),
                float(rewards.max()),
            )
    elif reward_path.is_file():
        table = load_reward_table(reward_path, human_path, lengths)
        rewards = reward_for_anchors(frames, padded, table, episode_id)
    return rewards, sample_weights
