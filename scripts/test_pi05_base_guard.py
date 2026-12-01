#!/usr/bin/env python3
"""基座完整性硬校验的离线单元测试（不需要 GPU/NPU，也不读大权重文件）。

从 train_pytorch.py 源码里用 ast 抽出 `_safetensors_keys` / `_assert_base_complete`
及两个常量，在轻量命名空间里执行，再用伪造的 safetensors 头部做判定测试。

用法：
    python3 -m pytest scripts/test_pi05_base_guard.py -q
    PI05_TRAIN_PY=/path/to/scripts/train_pytorch.py python3 -m pytest scripts/test_pi05_base_guard.py -q
"""

from __future__ import annotations

import ast
import json
import logging
import os
import struct
import sys
import tempfile
import types

TRAIN_PY = os.environ.get(
    "PI05_TRAIN_PY", "/home/xk/VLA/openpi/cigai-agilex-train-openpi/scripts/train_pytorch.py"
)
NEEDED = ("_safetensors_keys", "_assert_base_complete", "_BASE_MISSING_ALLOWLIST", "_BASE_REQUIRED_PREFIXES")


def load_guard() -> types.ModuleType:
    """只抽取校验相关定义，避免 import 整个训练脚本（它依赖 jax/torch/wandb）。"""
    with open(TRAIN_PY, encoding="utf-8") as f:
        tree = ast.parse(f.read(), TRAIN_PY)
    picked = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in NEEDED)
        or (isinstance(node, ast.Assign) and any(getattr(t, "id", "") in NEEDED for t in node.targets))
    ]
    names: set[str] = set()
    for node in picked:
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        else:
            names.update(getattr(t, "id", "") for t in node.targets)
    assert set(NEEDED) <= names, f"{TRAIN_PY} 里缺少 {sorted(set(NEEDED) - names)} —— 补丁未生效？"

    mod = types.ModuleType("guard")
    mod.__dict__.update({"json": json, "struct": struct, "logging": logging, "annotations": None})
    exec(compile(ast.Module(body=picked, type_ignores=[]), TRAIN_PY, "exec"), mod.__dict__)  # noqa: S102
    return mod


def write_fake_safetensors(path: str, keys: list[str]) -> None:
    """写一个只含合法头部、数据段为空的 safetensors（校验只读头部）。"""
    header = {k: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    blob = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + b"\x00" * 2)


def model_keys() -> list[str]:
    """一个完整 π0.5 基座应有的 key（按事故复盘的真实分类）。"""
    return [
        "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.gate_proj.weight",
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
        "paligemma_with_expert.gemma_expert.model.layers.0.mlp.gate_proj.weight",
        "paligemma_with_expert.gemma_expert.model.norm.weight",
        "action_in_proj.bias",
        "action_in_proj.weight",
        "action_out_proj.bias",
        "action_out_proj.weight",
        "time_mlp_in.bias",
        "time_mlp_out.weight",
    ]


PALIGEMMA_ONLY_KEYS = [k for k in model_keys() if k.startswith("paligemma_with_expert.paligemma.")]


def test_full_base_passes():
    guard = load_guard()
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
        write_fake_safetensors(f.name, model_keys())
        guard._assert_base_complete(f.name)  # 不抛异常即通过
        guard._assert_base_complete(
            f.name, ["paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"]
        )


def test_paligemma_only_base_is_rejected():
    """华为事故复现：只含 PaliGemma 的半成品必须在起训前被拦下。"""
    guard = load_guard()
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
        write_fake_safetensors(f.name, PALIGEMMA_ONLY_KEYS)
        try:
            guard._assert_base_complete(f.name)
        except RuntimeError as e:
            assert "基座权重不完整" in str(e) and "gemma_expert" in str(e)
        else:
            raise AssertionError("只含 PaliGemma 的基座竟然通过了校验")


def test_action_head_missing_is_rejected():
    """key 存在但加载时报缺（如被重命名/结构漂移）也要拦下。"""
    guard = load_guard()
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
        write_fake_safetensors(f.name, model_keys())
        try:
            guard._assert_base_complete(f.name, ["action_out_proj.weight"])
        except RuntimeError as e:
            assert "非白名单张量" in str(e)
        else:
            raise AssertionError("缺失动作头竟然通过了校验")


def test_tied_embed_tokens_still_allowed():
    """vendor PaliGemma 的 tied embed_tokens 是已知缺失，不能误报。"""
    guard = load_guard()
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
        write_fake_safetensors(f.name, model_keys())
        guard._assert_base_complete(f.name, [])  # 无缺失
        guard._assert_base_complete(
            f.name,
            ["paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"],
        )


if __name__ == "__main__":
    for fn in (
        test_full_base_passes,
        test_paligemma_only_base_is_rejected,
        test_action_head_missing_is_rejected,
        test_tied_embed_tokens_still_allowed,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print(f"train_pytorch.py = {TRAIN_PY}")
    sys.exit(0)
