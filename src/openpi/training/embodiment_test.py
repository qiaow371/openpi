"""工位表和训练开关。不启动训练。"""

from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path

from openpi.training.embodiment import (
    dataset_ids_in_repo,
    load_model_input,
    load_station_embodiments,
    resolve_train_embodiment,
    station_for_dataset,
)


@dataclasses.dataclass(frozen=True)
class _Embodiment:
    needed: bool = False
    tags: str = "configs/embodiment_tags.yaml"
    id: int | None = None
    tag: str | None = None


@dataclasses.dataclass(frozen=True)
class _Data:
    repo_id: str | None = None


@dataclasses.dataclass(frozen=True)
class _Cfg:
    embodiment: _Embodiment = dataclasses.field(default_factory=_Embodiment)
    data: _Data = dataclasses.field(default_factory=_Data)


ROOT = Path(__file__).resolve().parents[3]


class EmbodimentTest(unittest.TestCase):
    def test_table_ids(self) -> None:
        self.assertTrue(load_model_input().needed)
        self.assertEqual(load_model_input().max_num_embodiments, 32)
        table = load_station_embodiments()
        self.assertEqual(table["rm01"].embodiment_id, 12)
        self.assertIsNone(table["rm02"].embodiment_id)
        self.assertEqual(table["rm03"].embodiment_id, 13)
        self.assertEqual(table["rm04"].embodiment_id, 14)
        self.assertEqual(station_for_dataset(table, "00126").tag, "rm03")

    def test_needed_false_skips_the_table(self) -> None:
        cfg = _Cfg(data=_Data(repo_id="/data/no_such_dataset"))
        got = resolve_train_embodiment(cfg, repo_root=ROOT)
        self.assertIs(got, cfg)
        self.assertIsNone(got.embodiment.id)

    def test_needed_true_fills_id_from_repo(self) -> None:
        cfg = _Cfg(
            embodiment=_Embodiment(needed=True),
            data=_Data(repo_id="/data/00135_pi05"),
        )
        got = resolve_train_embodiment(cfg, repo_root=ROOT)
        self.assertEqual(got.embodiment.id, 13)
        self.assertEqual(got.embodiment.tag, "rm03")

    def test_unknown_dataset_raises(self) -> None:
        cfg = _Cfg(
            embodiment=_Embodiment(needed=True),
            data=_Data(repo_id="/data/00093_20260908_RM_02_DQ_21"),
        )
        with self.assertRaises(ValueError):
            resolve_train_embodiment(cfg, repo_root=ROOT)

    def test_repo_id_numbers(self) -> None:
        self.assertEqual(
            dataset_ids_in_repo("/nvme2n1/dataset/00093_20260908_RM_02_DQ_21"),
            ("00093",),
        )


if __name__ == "__main__":
    unittest.main()
