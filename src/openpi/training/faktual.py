"""Train on a precomputed FAKTUAL episode list.

The signature-kernel selection is not rerun here. ``data.faktual: true`` reads
the dataset annotation ``meta/faktual_selected.json`` (or ``data.faktual_selected``
when that path is set), holds out 10% of those episodes for validation, and
fits ``norm_stats`` on the remaining train episodes.

The fit uses the same action contract as this switch's training transforms:
15 Hz, action horizon 10, 0.2 s delay (3 frames), order L7 LG R7 RG, joints
delta, both grippers absolute. The file is written to ``{repo_id}/faktual/``
and the in-memory assets path is pointed there. The dataset root
``norm_stats.json`` is left untouched.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Any

import numpy as np

import openpi.shared.normalize as _normalize
import openpi.transforms as _transforms

logger = logging.getLogger(__name__)

# Raw dataset order is L7, R7, left gripper, right gripper.
# Training order for this switch is L7, left gripper, R7, right gripper.
ORDER = (0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15)
DELTA_DIMS = (7, -1, 7, -1)
HORIZON = 10
DELAY_SEC = 0.2
FPS = 15
DELAY_FRAMES = 3
VAL_RATIO = 0.1
SEED = 42
# Episode-level annotation written next to the dataset. Training reads this
# when ``data.faktual_selected`` is empty.
ANNOTATION_RELPATH = pathlib.Path("meta") / "faktual_selected.json"

_ORDER = np.asarray(ORDER, dtype=np.int64)
_INV_ORDER = np.argsort(_ORDER)


@dataclasses.dataclass(frozen=True)
class InterleaveGripperDims(_transforms.DataTransformFn):
    """Reorder raw L7 R7 LG RG into L7 LG R7 RG on state and actions."""

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        if "state" in data:
            state = np.asarray(data["state"])
            data["state"] = state[..., _ORDER]
        if "actions" in data:
            actions = np.asarray(data["actions"])
            data["actions"] = actions[..., _ORDER]
        return data


@dataclasses.dataclass(frozen=True)
class UndoInterleaveGripperDims(_transforms.DataTransformFn):
    """Invert :class:`InterleaveGripperDims` on model outputs."""

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        if "actions" in data:
            actions = np.asarray(data["actions"])
            data["actions"] = actions[..., _INV_ORDER]
        return data


def parse_selected(path: pathlib.Path | str) -> list[int]:
    """Read episode ids from a JSON list or from selected/episodes/indices."""
    payload = json.loads(pathlib.Path(path).read_text())
    if isinstance(payload, list):
        raw = payload
    elif isinstance(payload, dict):
        for key in ("selected", "episodes", "episode_index", "indices"):
            if key in payload:
                raw = payload[key]
                break
        else:
            raise ValueError(
                f"{path} 里没有 selected / episodes / episode_index / indices"
            )
    else:
        raise ValueError(f"{path} 必须是 episode 列表或包含列表的 JSON 对象")
    ids = sorted({int(x) for x in raw})
    if not ids:
        raise ValueError(f"{path} 没有 episode")
    return ids


def split_train_val(
    selected: list[int],
    *,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
) -> tuple[list[int], list[int]]:
    """Hold out ``val_ratio`` of the selected episodes. The rest train."""
    ids = sorted({int(x) for x in selected})
    if len(ids) < 2:
        raise ValueError("FAKTUAL 选中的 episode 至少要 2 条，才能留出验证")
    n_val = int(round(float(val_ratio) * len(ids)))
    n_val = min(max(n_val, 1), len(ids) - 1)
    chosen = np.random.default_rng(seed).choice(ids, size=n_val, replace=False)
    val = {int(x) for x in np.asarray(chosen).tolist()}
    train = [i for i in ids if i not in val]
    return train, [i for i in ids if i in val]


def _feature_names(info: dict, key: str) -> list[str]:
    feature = info.get("features", {}).get(key, {})
    names = feature.get("names")
    if names is None:
        raise ValueError(f"meta/info.json 的 {key} 没有 names")
    if names and isinstance(names[0], list):
        names = names[0]
    return [str(x) for x in names]


def _load_info(repo: pathlib.Path) -> dict:
    path = repo / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}")
    return json.loads(path.read_text())


def _episode_parquet(repo: pathlib.Path, episode_id: int) -> pathlib.Path:
    path = repo / "data" / "chunk-000" / f"episode_{episode_id:06d}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"选中的 episode {episode_id} 没有 {path}")
    return path


def _matrix(table, name: str) -> np.ndarray:
    if name not in table.column_names:
        raise ValueError(f"parquet 缺少列 {name}")
    return np.asarray(table.column(name).to_pylist(), dtype=np.float64)


def iter_train_vectors(
    repo: pathlib.Path,
    train_ids: list[int],
    *,
    horizon: int = HORIZON,
    delay_frames: int = DELAY_FRAMES,
):
    """Yield ``(state, action_chunk)`` in the training transform's space."""
    import pyarrow.parquet as pq

    mask = np.asarray(_transforms.make_bool_mask(*DELTA_DIMS))
    for episode_id in train_ids:
        table = pq.read_table(_episode_parquet(repo, episode_id))
        state = _matrix(table, "observation.state")[:, _ORDER]
        action = _matrix(table, "action")[:, _ORDER]
        if state.shape[-1] != 16 or action.shape[-1] != 16:
            raise ValueError(f"episode {episode_id} 不是 16 维动作")
        n = state.shape[0]
        for step in range(n - delay_frames - horizon + 1):
            chunk = action[delay_frames + step : delay_frames + step + horizon].copy()
            chunk -= np.where(mask, state[step], 0)
            yield state[step], chunk


def fit_train_stats(
    repo: pathlib.Path,
    train_ids: list[int],
    out_dir: pathlib.Path,
    *,
    horizon: int = HORIZON,
    delay_frames: int = DELAY_FRAMES,
) -> int:
    """Fit state and action stats on the train split and write ``out_dir``.

    Returns the number of observation anchors that entered the fit.
    """
    if out_dir.name != "faktual" or out_dir.parent.resolve() != repo.resolve():
        raise ValueError(f"统计只能写到 {repo / 'faktual'}，不能写到 {out_dir}")
    state_stats = _normalize.RunningStats()
    action_stats = _normalize.RunningStats()
    n = 0
    for state, chunk in iter_train_vectors(
        repo, train_ids, horizon=horizon, delay_frames=delay_frames
    ):
        state_stats.update(state[None, :])
        action_stats.update(chunk)
        n += 1
    if n < 2:
        raise ValueError(f"训练划分只有 {n} 个有效动作块，无法计算统计")
    _normalize.save(
        out_dir,
        {
            "state": state_stats.get_statistics(),
            "actions": action_stats.get_statistics(),
        },
    )
    return n


def _provenance(
    *,
    selected: list[int],
    train_ids: list[int],
    val_ids: list[int],
    val_ratio: float,
    seed: int,
    n_samples: int,
) -> dict[str, Any]:
    return {
        "method": "faktual_train_split",
        "fps": FPS,
        "action_horizon": HORIZON,
        "delay_sec": DELAY_SEC,
        "delay_frames": DELAY_FRAMES,
        "order": list(ORDER),
        "delta_action_dims": list(DELTA_DIMS),
        "val_ratio": val_ratio,
        "seed": seed,
        "selected": selected,
        "train_episodes": train_ids,
        "val_episodes": val_ids,
        "n_samples": n_samples,
        "normalized": True,
        "space": "interleaved L7 LG R7 RG; joints delta; grippers absolute",
    }


def _same_split(saved: dict, fresh: dict) -> bool:
    keys = (
        "selected",
        "train_episodes",
        "val_episodes",
        "action_horizon",
        "delay_frames",
        "order",
        "delta_action_dims",
        "seed",
        "val_ratio",
    )
    return all(saved.get(key) == fresh.get(key) for key in keys)


def prepare(config):
    """When ``data.faktual`` is set, write the train-split stats and point assets there."""
    factory = config.data
    if not getattr(factory, "faktual", False):
        return config
    repo = pathlib.Path(str(factory.repo_id))
    if not repo.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {repo}")
    selected_path = getattr(factory, "faktual_selected", None) or (repo / ANNOTATION_RELPATH)
    selected_path = pathlib.Path(selected_path)
    if not selected_path.is_file():
        raise FileNotFoundError(
            f"FAKTUAL 标注不存在: {selected_path}。"
            f"默认文件是数据集里的 {ANNOTATION_RELPATH}"
        )
    info = _load_info(repo)
    fps = float(info.get("fps", 0))
    if fps != FPS:
        raise ValueError(f"FAKTUAL 这一路要求 {FPS} Hz，数据集是 {fps} Hz")
    horizon = int(config.model.action_horizon)
    if horizon != HORIZON:
        raise ValueError(
            f"FAKTUAL 这一路的动作块是 {HORIZON}，当前 model.action_horizon={horizon}"
        )
    for key in ("observation.state", "action"):
        names = _feature_names(info, key)
        if len(names) < 16 or names[14] != "gripper" or names[15] != "right_gripper":
            raise ValueError(f"{key} 第 15、16 维必须是 gripper、right_gripper，读到 {names}")

    selected = parse_selected(selected_path)
    total = int(info.get("total_episodes", 0))
    if any(i < 0 or i >= total for i in selected):
        raise ValueError(f"选中的 episode 超出数据集 0..{total - 1}: {selected}")
    val_ratio = float(getattr(factory, "faktual_val_ratio", VAL_RATIO))
    seed = int(getattr(factory, "faktual_seed", SEED))
    train_ids, val_ids = split_train_val(selected, val_ratio=val_ratio, seed=seed)

    out_dir = repo / "faktual"
    out_dir.mkdir(parents=True, exist_ok=True)
    fresh = _provenance(
        selected=selected,
        train_ids=train_ids,
        val_ids=val_ids,
        val_ratio=val_ratio,
        seed=seed,
        n_samples=0,
    )
    provenance_path = out_dir / "stats_provenance.json"
    stats_path = out_dir / "norm_stats.json"
    reuse = False
    if provenance_path.is_file() and stats_path.is_file():
        saved = json.loads(provenance_path.read_text())
        reuse = _same_split(saved, fresh)
    if reuse:
        logger.info("复用已有 FAKTUAL 统计 %s", stats_path)
        fresh["n_samples"] = json.loads(provenance_path.read_text()).get("n_samples")
    else:
        fresh["n_samples"] = fit_train_stats(repo, train_ids, out_dir)
        n_samples = fresh["n_samples"]
        logger.info(
            "已写入 FAKTUAL 统计 %s，训练 %s 条，验证 %s 条，样本 %s",
            stats_path,
            len(train_ids),
            len(val_ids),
            n_samples,
        )
    (out_dir / "episode_split.json").write_text(
        json.dumps(
            {
                "selected": selected,
                "train": train_ids,
                "val": val_ids,
                "val_ratio": val_ratio,
                "seed": seed,
            },
            indent=2,
        )
    )
    provenance_path.write_text(json.dumps(fresh, indent=2))

    assets = dataclasses.replace(
        factory.assets,
        assets_dir=str(out_dir),
        asset_id=".",
    )
    return dataclasses.replace(config, data=dataclasses.replace(factory, assets=assets))


def train_allowlist(config) -> set[int] | None:
    """Train episode ids after ``prepare``. ``None`` when FAKTUAL is off."""
    factory = config.data
    if not getattr(factory, "faktual", False):
        return None
    repo = pathlib.Path(str(factory.repo_id))
    path = repo / "faktual" / "episode_split.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，先调用 prepare")
    payload = json.loads(path.read_text())
    return {int(x) for x in payload["train"]}
