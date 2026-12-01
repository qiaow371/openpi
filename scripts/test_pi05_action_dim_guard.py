#!/usr/bin/env python3
"""逐维门禁单测：合成矩阵 + 真实 loss_probe.jsonl 回放。无需 torch/GPU。

    python3 scripts/test_pi05_action_dim_guard.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patch_pi05_loss_probe import patched_source  # noqa: E402
from pi05_action_dim_guard import (  # noqa: E402
    ABS_ABORT,
    GUARD_UNTIL_STEP,
    ActionDimAbort,
    evaluate,
    first_abort,
    replay_jsonl,
    write_report,
)

POISON_NPU8 = HERE.parent / "experiments/ledger/huawei_pi05_npu8_fixbase_20260915/server_side/00036/loss_probe.jsonl"
POISON_AH16 = pathlib.Path("/media/xk/T9_4/checkpoint/00036_pi05_npu4_ah16_fixbase_step16000/loss_probe.jsonl")
HEALTHY_73 = pathlib.Path("/media/xk/T9_4/checkpoint/00073_pi05_npu4_ah100_fixbase_step14500/loss_probe.jsonl")
HEALTHY_86 = pathlib.Path("/media/xk/T9_4/checkpoint/00086_pi05_a2npu8_ah15_fixbase_step18000/loss_probe.jsonl")

MINIMAL_TRAIN = '''
import os
import numpy as np
import torch
import torch.distributed as dist
import logging
import json

            # Backward pass
            loss.backward()
                if ce_loss_v is not None:
                    info["ce_loss"] = ce_loss_v
                infos.append(info)
                while loss_steps and loss_steps[-1] >= int(global_step):
                    loss_steps.pop()

def load_pytorch_weight_path(model, weight_path: str, device: str | None = None) -> None:
    pass
'''


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    return [] if cond else [name]


def mat_from_dim(dim, h=15, pad=0.01, d=32):
    m = np.full((h, d), pad, dtype=np.float64)
    m[:, : len(dim)] = dim
    return m


def main() -> int:
    fails = []

    # 1) 健康：夹爪略高、比值 ~3
    healthy = [0.32, 0.34, 0.30, 0.26, 0.28, 0.33, 0.38, 0.31, 0.20, 0.19, 0.21, 0.23, 0.27, 0.18, 0.71, 0.56]
    r = evaluate(mat_from_dim(healthy), step=0, scalar_loss=0.18)
    fails += check("健康 step0 放行", not r["abort"], f"codes={r['codes']} ratio={r['ratio']}")

    # 2) 00036 有毒形状：R1=12.2
    poison = list(healthy)
    poison[7] = 12.224
    r = evaluate(mat_from_dim(poison), step=0, scalar_loss=0.57)
    fails += check(
        "R1=12.2 在 step0 停训",
        r["abort"] and "dim_abs" in r["codes"] and "dim_ratio" in r["codes"],
        f"codes={r['codes']} worst={r['worst_name']}={r['worst_val']}",
    )
    fails += check("标量 0.57 不够当通行证", "scalar_cold" not in r["codes"])

    # 3) 冷专家：pad≈1、各真实维 ~1.2
    cold = mat_from_dim([1.2] * 16, pad=0.99)
    r = evaluate(cold, step=0, scalar_loss=1.43)
    fails += check(
        "冷专家 pad+标量 停训",
        r["abort"] and "pad_cold" in r["codes"] and "scalar_cold" in r["codes"],
        f"codes={r['codes']}",
    )

    # 4) NaN
    nan_m = mat_from_dim(healthy)
    nan_m[0, 3] = np.nan
    r = evaluate(nan_m, step=3)
    fails += check("NaN 停训", r["abort"] and "nan" in r["codes"], f"codes={r['codes']}")

    # 5) 窗口外：npu8 有毒到 step 150 已降到 0.76，比值 4.4 —— 不应再用比值误杀
    late = list(healthy)
    late[7] = 0.764
    r = evaluate(mat_from_dim(late, pad=0.001), step=150, scalar_loss=0.05)
    fails += check(
        f"step>{GUARD_UNTIL_STEP} 且绝对值 <{ABS_ABORT} 放行（信号窗口已过）",
        not r["abort"],
        f"codes={r['codes']} ratio={r['ratio']}",
    )

    # 6) 写 report
    with tempfile.TemporaryDirectory() as td:
        path = write_report(td, evaluate(mat_from_dim(poison), step=0, scalar_loss=0.57))
        fails += check("report md 落盘", os.path.isfile(path) and "R1" in open(path).read())
        js = json.loads(open(os.path.join(td, "action_dim_abort.json")).read())
        fails += check("report json 含 codes", "dim_abs" in js["codes"])

    # 7) 真实探针回放
    def replay_check(tag, path, want_abort, want_codes=()):
        if not path.is_file():
            print(f"SKIP  {tag}  缺 {path}")
            return []
        hit = first_abort(replay_jsonl(str(path)))
        if want_abort:
            ok = hit is not None and hit["step"] <= GUARD_UNTIL_STEP
            extra = "" if hit is None else f"step={hit['step']} codes={hit['codes']} {hit['worst_name']}={hit['worst_val']}"
            return check(f"{tag} 应在 {GUARD_UNTIL_STEP} 步内停", ok, extra) + (
                check(f"{tag} 含 {want_codes}", all(c in (hit or {}).get("codes", []) for c in want_codes))
                if want_codes
                else []
            )
        return check(f"{tag} 应放行", hit is None, f"hit={hit}")

    fails += replay_check("00036 npu8 有毒 stats", POISON_NPU8, True, ("dim_abs", "dim_ratio"))
    fails += replay_check("00036 AH16 有毒 stats", POISON_AH16, True, ("dim_abs",))
    fails += replay_check("00073 健康", HEALTHY_73, False)
    fails += replay_check("00086 健康", HEALTHY_86, False)

    # 8) 补丁：空树装齐；已有探针只补门禁；再跑幂等
    from patch_pi05_loss_probe import _apply_guard, _apply_probe

    once = patched_source(MINIMAL_TRAIN)
    fails += check("空树注入探针", "_write_loss_probe" in once)
    fails += check("空树注入门禁", "def _guard_action_dims(" in once and "ActionDimAbort" in once)
    fails += check("反传前调用门禁", "_guard_action_dims(" in once.split("loss.backward()")[0])
    fails += check("齐全后幂等", patched_source(once) == once)

    probed = _apply_probe(MINIMAL_TRAIN)
    fails += check("只装探针时还没有门禁 def", "def _guard_action_dims(" not in probed)
    guarded = _apply_guard(probed)
    fails += check("旧探针树可补门禁", "def _guard_action_dims(" in guarded)
    fails += check("补门禁后调用在 backward 前", guarded.find("_guard_action_dims(") < guarded.find("loss.backward()"))
    fails += check("补门禁幂等", _apply_guard(guarded) == guarded)

    fails += check("ActionDimAbort 是 RuntimeError", issubclass(ActionDimAbort, RuntimeError))

    print("\n" + ("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}"))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
