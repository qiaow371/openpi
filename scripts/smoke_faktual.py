#!/usr/bin/env python3
"""Smoke test for data.faktual: split, stats, and the training transform.

Uses a synthetic 16-d dataset in a temp directory. Does not read a robot
dataset and does not start training.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import openpi.shared.normalize as normalize
import openpi.training.faktual as faktual
import openpi.transforms as transforms


@dataclasses.dataclass(frozen=True)
class _Assets:
    assets_dir: str | None = None
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class _Factory:
    repo_id: str
    assets: _Assets
    faktual: bool = False
    faktual_selected: str | None = None
    faktual_val_ratio: float = 0.1
    faktual_seed: int = 42


@dataclasses.dataclass(frozen=True)
class _Model:
    action_horizon: int = 10


@dataclasses.dataclass(frozen=True)
class _Config:
    data: _Factory
    model: _Model


def _names() -> list[str]:
    return [f"j{i}" for i in range(14)] + ["gripper", "right_gripper"]


def _write_episode(root: Path, episode_id: int, state: np.ndarray, action: np.ndarray) -> None:
    table = pa.table(
        {
            "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float64())),
            "action": pa.array(action.tolist(), type=pa.list_(pa.float64())),
        }
    )
    path = root / "data" / "chunk-000" / f"episode_{episode_id:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _make_dataset(root: Path, n_episodes: int = 10, n_frames: int = 30) -> np.ndarray:
    names = _names()
    info = {
        "fps": 15,
        "total_episodes": n_episodes,
        "features": {
            "observation.state": {"names": names},
            "action": {"names": names},
        },
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    raw_state = np.arange(1, 17, dtype=np.float64) * 0.01
    frames = np.arange(n_frames, dtype=np.float64)[:, None]
    raw_action = raw_state[None, :] + 0.05 * (frames + 1)
    for episode_id in range(n_episodes - 1):
        _write_episode(root, episode_id, np.broadcast_to(raw_state, (n_frames, 16)).copy(), raw_action)
    _write_episode(root, n_episodes - 1, np.full((n_frames, 16), 1000.0), np.full((n_frames, 16), 1000.0))
    return raw_state


def _expected_action_mean(raw_state: np.ndarray) -> np.ndarray:
    order = np.asarray(faktual.ORDER)
    state = raw_state[order]
    frames = np.arange(30, dtype=np.float64)[:, None]
    action = state[None, :] + 0.05 * (frames + 1)
    mask = np.asarray(transforms.make_bool_mask(*faktual.DELTA_DIMS))
    rows = []
    for step in range(30 - faktual.DELAY_FRAMES - faktual.HORIZON + 1):
        chunk = action[faktual.DELAY_FRAMES + step : faktual.DELAY_FRAMES + step + faktual.HORIZON].copy()
        chunk -= np.where(mask, state, 0)
        rows.append(chunk)
    return np.concatenate(rows, axis=0).mean(axis=0)


def _check_transforms(raw_state: np.ndarray) -> None:
    from openpi.training.config import LeRobotAlohaDataConfig

    off = LeRobotAlohaDataConfig(
        faktual=False,
        adapt_to_pi=False,
        use_delta_joint_actions=True,
        delta_action_dims=(7, 7, -1, -1),
    )
    off_group = off.build_aloha_data_transforms()
    assert [type(item).__name__ for item in off_group.inputs] == ["AlohaInputs", "DeltaActions"]
    assert list(off_group.inputs[-1].mask) == [True] * 14 + [False, False]
    assert off.action_delay_sec_for_run() == 0.0

    on = LeRobotAlohaDataConfig(
        faktual=True,
        adapt_to_pi=False,
        use_delta_joint_actions=True,
        delta_action_dims=(7, 7, -1, -1),
    )
    on_group = on.build_aloha_data_transforms()
    assert [type(item).__name__ for item in on_group.inputs] == [
        "AlohaInputs",
        "InterleaveGripperDims",
        "DeltaActions",
    ]
    assert list(on_group.inputs[-1].mask) == [True] * 7 + [False] + [True] * 7 + [False]
    assert [type(item).__name__ for item in on_group.outputs] == [
        "AbsoluteActions",
        "UndoInterleaveGripperDims",
        "AlohaOutputs",
    ]
    assert on.action_delay_sec_for_run() == faktual.DELAY_SEC

    frames = np.arange(30, dtype=np.float64)[:, None]
    raw_action = raw_state[None, :] + 0.05 * (frames + 1)
    window = raw_action[faktual.DELAY_FRAMES : faktual.DELAY_FRAMES + faktual.HORIZON]
    sample = {"state": raw_state.copy(), "actions": window.copy()}
    for fn in on_group.inputs[1:]:
        sample = fn(sample)
    first_state, first_chunk = next(faktual.iter_train_vectors(_DATASET, [0]))
    np.testing.assert_allclose(sample["state"], first_state)
    np.testing.assert_allclose(sample["actions"], first_chunk)


_DATASET: Path


def main() -> None:
    global _DATASET
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        root.mkdir()
        raw_state = _make_dataset(root)
        _DATASET = root
        selected = root / "selected.json"
        selected.write_text(json.dumps({"selected": list(range(8))}))

        off = _Config(
            data=_Factory(repo_id=str(root), assets=_Assets(assets_dir=str(root), asset_id=".")),
            model=_Model(),
        )
        assert faktual.prepare(off) is off or faktual.prepare(off).data.faktual is False
        unchanged = faktual.prepare(off)
        assert unchanged.data.assets.assets_dir == str(root)
        assert not (root / "faktual").exists()
        assert faktual.train_allowlist(off) is None

        bad = dataclasses.replace(
            off,
            data=dataclasses.replace(off.data, faktual=True, faktual_selected=str(selected)),
            model=_Model(action_horizon=50),
        )
        try:
            faktual.prepare(bad)
        except ValueError as exc:
            assert "动作块" in str(exc)
        else:
            raise AssertionError("horizon 50 should be rejected")

        cfg = dataclasses.replace(bad, model=_Model(action_horizon=10))
        prepared = faktual.prepare(cfg)
        out = root / "faktual"
        assert prepared.data.assets.assets_dir == str(out)
        assert prepared.data.assets.asset_id == "."
        assert not (root / "norm_stats.json").exists()
        assert (out / "norm_stats.json").is_file()

        split = json.loads((out / "episode_split.json").read_text())
        assert split["selected"] == list(range(8))
        assert len(split["val"]) == 1
        assert len(split["train"]) == 7
        assert set(split["train"]).isdisjoint(split["val"])
        assert 9 not in split["train"] and 9 not in split["val"]

        allow = faktual.train_allowlist(prepared)
        assert allow == set(split["train"])

        stats = normalize.load(out)
        expected_state = raw_state[np.asarray(faktual.ORDER)]
        np.testing.assert_allclose(np.asarray(stats["state"].mean), expected_state, atol=1e-8)
        np.testing.assert_allclose(np.asarray(stats["state"].std), 0, atol=1e-8)
        np.testing.assert_allclose(np.asarray(stats["actions"].mean), _expected_action_mean(raw_state), atol=1e-8)
        assert float(np.max(np.asarray(stats["state"].mean))) < 1

        first = (out / "norm_stats.json").read_bytes()
        again = faktual.prepare(cfg)
        assert again.data.assets.assets_dir == str(out)
        assert (out / "norm_stats.json").read_bytes() == first

        listed = root / "listed.json"
        listed.write_text(json.dumps([0, 1, 1, 2]))
        assert faktual.parse_selected(listed) == [0, 1, 2]

        default_cfg = dataclasses.replace(
            cfg,
            data=dataclasses.replace(cfg.data, faktual_selected=None),
        )
        try:
            faktual.prepare(default_cfg)
        except FileNotFoundError as exc:
            assert "meta/faktual_selected.json" in str(exc)
        else:
            raise AssertionError("missing annotation should be rejected")
        annotation = root / faktual.ANNOTATION_RELPATH
        annotation.write_text(selected.read_text())
        from_meta = faktual.prepare(default_cfg)
        assert from_meta.data.assets.assets_dir == str(out)
        assert faktual.train_allowlist(from_meta) == allow

        _check_transforms(raw_state)
    print("smoke_faktual ok")


if __name__ == "__main__":
    main()
