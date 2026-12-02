"""工位 embodiment_id。叠在 π0.5 grip-release 训练配置上。

训练 YAML 的 ``embodiment.needed`` 为 false 时，不读工位表，调用链不进入。
为 true 时，用数据集编号在 ``configs/embodiment_tags.yaml`` 里查出 id。
π0.5 仍是一套权重。这个 id 不选择 CategorySpecificMLP。
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Mapping, Optional

DEFAULT_EMBODIMENT_TAGS = Path(__file__).resolve().parents[3] / "configs" / "embodiment_tags.yaml"

_REQUIRED = ("tag", "registry_id", "station", "hardware_status", "action_dim", "state_dim")
_DATASET_ID = re.compile(r"(?<!\d)(\d{5})(?!\d)")


@dataclasses.dataclass(frozen=True)
class EmbodimentIdSpace:
    needed: bool
    max_num_embodiments: int
    occupied_ids: frozenset[int]


@dataclasses.dataclass(frozen=True)
class StationEmbodiment:
    tag: str
    registry_id: int
    embodiment_id: Optional[int]
    station: str
    hardware_status: str
    robot: str
    action_dim: int
    state_dim: int
    policy_cameras: tuple[str, ...]
    cameras: tuple[Mapping[str, Any], ...]
    hosts: tuple[Mapping[str, Any], ...]
    color_size: Optional[tuple[int, int]]
    collect_config: Optional[str]
    infer_dir: Optional[str]
    note: str
    source: str
    datasets: tuple[str, ...]

    @property
    def hardware_ready(self) -> bool:
        return self.hardware_status == "checked" and len(self.cameras) > 0


def _as_str_tuple(value: Any, field: str, tag: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{tag}.{field} 必须是列表")
    return tuple(str(item) for item in value)


def _as_map_tuple(value: Any, field: str, tag: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{tag}.{field} 必须是列表")
    rows = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"{tag}.{field} 的每一项必须是映射")
        rows.append(dict(item))
    return tuple(rows)


def _parse_one(key: str, raw: Mapping[str, Any]) -> StationEmbodiment:
    missing = [name for name in _REQUIRED if name not in raw]
    if missing:
        raise ValueError(f"embodiment {key} 缺少字段: {', '.join(missing)}")
    tag = str(raw["tag"]).strip().lower()
    if tag != str(key).strip().lower():
        raise ValueError(f"embodiment 键 {key} 与 tag {tag} 不一致")
    color = raw.get("color_size")
    color_size = None
    if color is not None:
        if not isinstance(color, list) or len(color) != 2:
            raise ValueError(f"{tag}.color_size 必须是 [宽, 高]")
        color_size = (int(color[0]), int(color[1]))
    embodiment_id = raw.get("embodiment_id")
    if embodiment_id is not None:
        embodiment_id = int(embodiment_id)
    return StationEmbodiment(
        tag=tag,
        registry_id=int(raw["registry_id"]),
        embodiment_id=embodiment_id,
        station=str(raw["station"]),
        hardware_status=str(raw["hardware_status"]),
        robot=str(raw.get("robot") or ""),
        action_dim=int(raw["action_dim"]),
        state_dim=int(raw["state_dim"]),
        policy_cameras=_as_str_tuple(raw.get("policy_cameras"), "policy_cameras", tag),
        cameras=_as_map_tuple(raw.get("cameras"), "cameras", tag),
        hosts=_as_map_tuple(raw.get("hosts"), "hosts", tag),
        color_size=color_size,
        collect_config=(str(raw["collect_config"]) if raw.get("collect_config") else None),
        infer_dir=(str(raw["infer_dir"]) if raw.get("infer_dir") else None),
        note=str(raw.get("note") or "").strip(),
        source=str(raw.get("source") or "").strip(),
        datasets=_as_str_tuple(raw.get("datasets"), "datasets", tag),
    )


def _load_raw(path: str | Path | None) -> tuple[Path, Mapping[str, Any]]:
    import yaml

    yaml_path = Path(path) if path is not None else DEFAULT_EMBODIMENT_TAGS
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"YAML 顶层必须是映射: {yaml_path}")
    return yaml_path, raw


def _parse_id_space(raw: Mapping[str, Any], yaml_path: Path) -> EmbodimentIdSpace:
    block = raw.get("model_input")
    if not isinstance(block, Mapping):
        raise ValueError(f"{yaml_path} 缺少 model_input")
    if block.get("kind") != "embodiment_id":
        raise ValueError(f"{yaml_path} model_input.kind 必须是 embodiment_id")
    if "needed" not in block or not isinstance(block["needed"], bool):
        raise ValueError(f"{yaml_path} model_input.needed 必须写明 true 或 false")
    maximum = int(block["max_num_embodiments"])
    occupied = block.get("occupied_ids")
    if not isinstance(occupied, list) or not occupied:
        raise ValueError(f"{yaml_path} model_input.occupied_ids 必须是非空列表")
    return EmbodimentIdSpace(
        needed=bool(block["needed"]),
        max_num_embodiments=maximum,
        occupied_ids=frozenset(int(item) for item in occupied),
    )


def _check_embodiment_ids(
    loaded: Mapping[str, StationEmbodiment],
    space: EmbodimentIdSpace,
) -> None:
    seen: list[int] = []
    for item in loaded.values():
        if item.hardware_status == "unused":
            if item.embodiment_id is not None:
                raise ValueError(f"{item.tag} 已停用，不能分配 embodiment_id")
            continue
        if item.embodiment_id is None:
            raise ValueError(f"{item.tag} 缺少 embodiment_id")
        number = item.embodiment_id
        if not 0 <= number < space.max_num_embodiments:
            raise ValueError(
                f"{item.tag} 的 embodiment_id {number} 超出 0..{space.max_num_embodiments - 1}"
            )
        if number in space.occupied_ids:
            raise ValueError(f"{item.tag} 的 embodiment_id {number} 与已有 GR00T 号码冲突")
        seen.append(number)
    if len(seen) != len(set(seen)):
        raise ValueError(f"embodiment_id 重复: {seen}")
    seen_datasets: list[str] = []
    for item in loaded.values():
        for dataset_id in item.datasets:
            if not (len(dataset_id) == 5 and dataset_id.isdigit()):
                raise ValueError(f"{item.tag} 的数据集编号 {dataset_id} 必须是 5 位数字")
            seen_datasets.append(dataset_id)
    if len(seen_datasets) != len(set(seen_datasets)):
        raise ValueError(f"数据集编号重复: {seen_datasets}")


def load_model_input(path: str | Path | None = None) -> EmbodimentIdSpace:
    yaml_path, raw = _load_raw(path)
    return _parse_id_space(raw, yaml_path)


def load_station_embodiments(path: str | Path | None = None) -> dict[str, StationEmbodiment]:
    yaml_path, raw = _load_raw(path)
    space = _parse_id_space(raw, yaml_path)
    block = raw.get("embodiments")
    if not isinstance(block, Mapping) or not block:
        raise ValueError(f"{yaml_path} 缺少 embodiments")
    loaded = {str(key): _parse_one(str(key), value) for key, value in block.items()}
    ids = [item.registry_id for item in loaded.values()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"registry_id 重复: {ids}")
    tags = [item.tag for item in loaded.values()]
    if len(tags) != len(set(tags)):
        raise ValueError(f"tag 重复: {tags}")
    _check_embodiment_ids(loaded, space)
    return loaded


def dataset_ids_in_repo(repo_id: str | None) -> tuple[str, ...]:
    if not repo_id:
        return ()
    return tuple(_DATASET_ID.findall(str(repo_id)))


def station_for_dataset(
    table: Mapping[str, StationEmbodiment],
    dataset_id: str,
) -> StationEmbodiment:
    matches = [item for item in table.values() if dataset_id in item.datasets]
    if not matches:
        known = ", ".join(
            f"{item.tag}:{','.join(item.datasets) or '-'}" for item in table.values()
        )
        raise ValueError(f"数据集 {dataset_id} 不在工位表里。已登记: {known}")
    if len(matches) != 1:
        names = ", ".join(item.tag for item in matches)
        raise ValueError(f"数据集 {dataset_id} 对应多个工位: {names}")
    return matches[0]


def resolve_train_embodiment(cfg: Any, *, repo_root: Path) -> Any:
    """``embodiment.needed`` 为 false 时原样返回。为 true 时写入查出的 id 和 tag。"""
    emb = cfg.embodiment
    if not emb.needed:
        return cfg
    tags_path = Path(emb.tags)
    if not tags_path.is_absolute():
        tags_path = repo_root / tags_path
    space = load_model_input(tags_path)
    if not space.needed:
        raise ValueError(f"{tags_path} model_input.needed 为 false，训练不能打开 embodiment")
    table = load_station_embodiments(tags_path)
    repo_id = getattr(cfg.data, "repo_id", None)
    found = dataset_ids_in_repo(None if repo_id is None else str(repo_id))
    matched = []
    for dataset_id in found:
        try:
            matched.append((dataset_id, station_for_dataset(table, dataset_id)))
        except ValueError:
            continue
    if len(matched) != 1:
        raise ValueError(
            f"embodiment.needed 为 true，data.repo_id={repo_id!r} 里要有且只有一个已登记数据集编号，"
            f"找到 {list(found)}"
        )
    dataset_id, station = matched[0]
    if station.embodiment_id is None:
        raise ValueError(f"数据集 {dataset_id} 的工位 {station.tag} 没有 embodiment_id")
    if emb.id is not None and int(emb.id) != station.embodiment_id:
        raise ValueError(
            f"YAML embodiment.id={emb.id} 与数据集 {dataset_id} 的 {station.embodiment_id} 不一致"
        )
    if emb.tag is not None and str(emb.tag) != station.tag:
        raise ValueError(f"YAML embodiment.tag={emb.tag} 与数据集 {dataset_id} 的 {station.tag} 不一致")
    filled = dataclasses.replace(emb, id=station.embodiment_id, tag=station.tag)
    return dataclasses.replace(cfg, embodiment=filled)
