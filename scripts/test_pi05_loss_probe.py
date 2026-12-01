#!/usr/bin/env python3
"""离线单测：从 train_pytorch.py 里抽出 loss 探针函数，用合成矩阵验证判读。

不需要 torch / GPU / 数据集：ast 抽取 + numpy 合成。直接 python3 跑（无 pytest 也行）。
    python3 scripts/test_pi05_loss_probe.py [path/to/train_pytorch.py]
"""
from __future__ import annotations

import ast
import json
import os
import sys
import tempfile

import numpy as np

DEFAULT_TARGET = "/home/xk/VLA/openpi/cigai-agilex-train-openpi/scripts/train_pytorch.py"
WANT = ("_loss_probe_stats", "_write_loss_probe", "_PROBE_REAL_DIM", "_PROBE_PAD_MEAN_COLD")


def extract(path: str):
    """只把探针相关的顶层定义 exec 进一个轻量命名空间（避开训练脚本的重依赖）。"""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"np": np, "json": json, "os": os, "logging": __import__("logging")}
    found = set()
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, (ast.FunctionDef,)) and name in WANT:
            exec(compile(ast.Module([node], []), path, "exec"), ns)
            found.add(name)
        if isinstance(node, ast.Assign):
            code = ast.unparse(node)
            if any(t in code for t in WANT):
                exec(compile(ast.Module([node], []), path, "exec"), ns)
                found.add(code.split("=")[0].strip())
    missing = [w for w in WANT if w not in found]
    if missing:
        raise SystemExit(f"探针未安装/抽取失败，缺 {missing}（文件 {path}）")
    return ns


def cold_matrix(h=15, d=32, real=1.24, pad=1.0):
    m = np.full((h, d), pad, dtype=np.float32)
    m[:, :16] = real
    return m


def warm_matrix(h=15, d=32, real=0.19, pad=0.004):
    m = np.full((h, d), pad, dtype=np.float32)
    m[:, :16] = real
    return m


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TARGET
    ns = extract(target)
    stats, write = ns["_loss_probe_stats"], ns["_write_loss_probe"]
    fails = []

    def check(name, cond, detail=""):
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
        if not cond:
            fails.append(name)

    # 1) 冷动作专家：pad 维 ≈1（等价于完全没学）→ 必须判 cold-expert
    c = stats(cold_matrix())
    check("冷启动矩阵判为 cold-expert", c["verdict"] == "cold-expert", f"pad_mean={c['pad_mean']}")

    # 2) 热加载：pad 维已被预训练压到 ≈0 → 判 warm
    w = stats(warm_matrix())
    check("热加载矩阵判为 warm", w["verdict"] == "warm", f"pad_mean={w['pad_mean']}")

    # 3) 标量 loss 相同、结构不同也必须区分（这正是本次事故被漏掉的形状）
    same_scalar = np.full((15, 32), 0.625, dtype=np.float32)  # mean=0.625
    other = cold_matrix(real=1.25, pad=0.0)  # mean=0.625
    check("同标量均值下仍能区分结构", stats(same_scalar)["verdict"] != stats(other)["verdict"],
          f"{stats(same_scalar)['verdict']} vs {stats(other)['verdict']}")

    # 4) 定位能力：某一维坏了，worst_dim 必须指到它
    one_bad = warm_matrix()
    one_bad[:, 9] = 3.0
    o = stats(one_bad)
    check("单维异常能指到列号", o["worst_dim"] == 9, f"worst_dim={o['worst_dim']} d9={o['dim_real'][9]}")

    # 5) 时间维形状：只有最后几步坏（RTC/末端未学会的典型形状）
    tail_bad = warm_matrix()
    tail_bad[-3:, :16] = 2.5
    ts = stats(tail_bad)["per_step"]
    check("per_step 保留时间维结构", ts[-1] > ts[0] * 5, f"ts[0]={ts[0]} ts[-1]={ts[-1]}")

    # 6) 落盘格式：一行合法 JSON + 完整矩阵 + 不吞 step
    with tempfile.TemporaryDirectory() as td:
        write(td, 100, cold_matrix())
        write(td, 150, warm_matrix())
        lines = open(os.path.join(td, "loss_probe.jsonl")).read().strip().splitlines()
        recs = [json.loads(x) for x in lines]
        check("jsonl 每 step 一行", len(recs) == 2 and recs[1]["step"] == 150, f"{len(lines)} 行")
        check("矩阵完整落盘", len(recs[0]["matrix"]) == 15 and len(recs[0]["matrix"][0]) == 32)
        check("字段齐备（可直接喂 LLM）",
              {"dim_real", "per_step", "real_mean", "pad_mean", "verdict"} <= set(recs[0]))

    # 7) 探针故障不许影响训练（目录不可写 → 只 warning）
    bad_dir = "/proc/1/nope/deep"
    try:
        write(bad_dir, 1, cold_matrix())
        check("写盘异常被吞掉（不抛出）", True)
    except Exception as e:  # noqa: BLE001
        check("写盘异常被吞掉（不抛出）", False, f"抛出了 {type(e).__name__}: {e}")

    print("\n" + ("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
