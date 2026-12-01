#!/usr/bin/env python3
"""π0.5 逐维 FM-MSE 门禁：盯全部 action dim，异常则停训并写 report。

标量 loss = mean([B,H,32]) 会把单维炸掉摊掉。00036 旧 stats 把 R1 当绝对肩角，
step 0 该维 loss=12.2~14.9，其它关节 ~0.3，标量却只有 0.57——看起来像热启动。
网络接着把错误标签拟合到 0.02，真机第一步右肩 +50°~70°。

本模块不依赖 torch，训练循环里由 ``patch_pi05_loss_probe.py`` 注入调用。
前 ``GUARD_UNTIL_STEP``（100）步每步检查；之后仍拦 NaN 和单维绝对值爆炸。
提醒通道暂不做，只落 ``<ckpt>/action_dim_abort.{json,md}``。

回放历史探针：
    python3 scripts/pi05_action_dim_guard.py <loss_probe.jsonl>
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

# BEGIN_INJECT
class ActionDimAbort(RuntimeError):
    """逐维 loss 门禁触发。训练循环应让它冒泡退出，不要吞掉。"""


DIM_NAMES = [f"L{j}" for j in range(1, 8)] + [f"R{j}" for j in range(1, 8)] + ["Lgrip", "Rgrip"]
REAL_DIM = 16
GUARD_UNTIL_STEP = 100
# 健康 run 起训单维 <1.4、max/median ≤3.1；有毒 00036 起训单维 12~15、比值 35~40。
ABS_ABORT = 5.0
RATIO_ABORT = 8.0
RATIO_MIN_MEDIAN = 0.05
PAD_ABORT = 0.1
SCALAR_ABORT = 1.0


def _evaluate_action_dims(mat, step=0, scalar_loss=None) -> dict:
    """[H, D] 矩阵 → {abort, codes, reasons, ...}。不抛错。"""
    arr = np.asarray(mat, dtype=np.float64)
    step = int(step)
    codes: list[str] = []
    reasons: list[str] = []

    if arr.ndim != 2 or arr.size == 0:
        codes.append("bad_shape")
        reasons.append(f"探针矩阵形状异常：{getattr(arr, 'shape', None)}")
        return {
            "abort": True,
            "step": step,
            "codes": codes,
            "reasons": reasons,
            "dim_real": [],
            "pad_mean": None,
            "real_mean": None,
            "scalar_loss": None if scalar_loss is None else float(scalar_loss),
            "worst_dim": None,
            "worst_name": None,
            "worst_val": None,
            "median": None,
            "ratio": None,
            "window": step <= GUARD_UNTIL_STEP,
        }

    if not np.isfinite(arr).all():
        codes.append("nan")
        reasons.append("逐维 loss 出现 NaN/Inf")

    n_real = min(REAL_DIM, arr.shape[1])
    real = arr[:, :n_real]
    dim = real.mean(axis=0)
    pad = arr[:, n_real:] if arr.shape[1] > n_real else None
    pad_mean = float(pad.mean()) if pad is not None and pad.size else None
    real_mean = float(real.mean())
    worst = int(dim.argmax()) if dim.size else 0
    worst_val = float(dim[worst]) if dim.size else None
    median = float(np.median(dim)) if dim.size else None
    ratio = (
        float(worst_val / median)
        if worst_val is not None and median is not None and median >= RATIO_MIN_MEDIAN
        else None
    )
    name = DIM_NAMES[worst] if worst < len(DIM_NAMES) else f"d{worst}"
    scalar = None if scalar_loss is None else float(scalar_loss)

    if worst_val is not None and worst_val >= ABS_ABORT:
        codes.append("dim_abs")
        reasons.append(
            f"{name}(d{worst})={worst_val:.3f} ≥ {ABS_ABORT}，单维爆炸"
            "（stats/掩码拆开的典型形状，标量会被 pad 摊掉）"
        )

    in_window = step <= GUARD_UNTIL_STEP
    if in_window and ratio is not None and ratio >= RATIO_ABORT:
        codes.append("dim_ratio")
        reasons.append(
            f"前 {GUARD_UNTIL_STEP} 步 {name}/median = {ratio:.1f} ≥ {RATIO_ABORT}"
            f"（median={median:.3f}）"
        )

    if pad_mean is not None and pad_mean >= PAD_ABORT:
        codes.append("pad_cold")
        reasons.append(
            f"pad_mean={pad_mean:.4f} ≥ {PAD_ABORT}，动作专家冷启动（热基座应接近 0）"
        )

    if scalar is not None and scalar >= SCALAR_ABORT:
        codes.append("scalar_cold")
        reasons.append(f"标量 loss={scalar:.4f} ≥ {SCALAR_ABORT}，坏基座哨兵")

    dim_real = [round(float(v), 5) for v in dim]
    return {
        "abort": bool(codes),
        "step": step,
        "codes": codes,
        "reasons": reasons,
        "dim_real": dim_real,
        "dim_names": DIM_NAMES[:n_real],
        "pad_mean": None if pad_mean is None else round(pad_mean, 5),
        "real_mean": round(real_mean, 5),
        "scalar_loss": None if scalar is None else round(scalar, 5),
        "worst_dim": worst,
        "worst_name": name,
        "worst_val": None if worst_val is None else round(worst_val, 5),
        "median": None if median is None else round(median, 5),
        "ratio": None if ratio is None else round(ratio, 3),
        "window": in_window,
        "thresholds": {
            "abs": ABS_ABORT,
            "ratio": RATIO_ABORT,
            "until_step": GUARD_UNTIL_STEP,
            "pad": PAD_ABORT,
            "scalar": SCALAR_ABORT,
        },
    }


def _format_action_dim_abort_md(result: dict) -> str:
    names = result.get("dim_names") or DIM_NAMES
    dims = result.get("dim_real") or []
    lines = [
        "# π0.5 action-dim 门禁：训练已停止",
        "",
        f"- step: {result.get('step')}",
        f"- codes: {', '.join(result.get('codes') or []) or '（无）'}",
        f"- worst: {result.get('worst_name')}(d{result.get('worst_dim')})={result.get('worst_val')}",
        f"- max/median: {result.get('ratio')}  (median={result.get('median')})",
        f"- real_mean: {result.get('real_mean')}  pad_mean: {result.get('pad_mean')}",
        f"- scalar_loss: {result.get('scalar_loss')}",
        "",
        "## 原因",
        "",
    ]
    for r in result.get("reasons") or []:
        lines.append(f"- {r}")
    lines += ["", "## 前 16 维 FM-MSE（batch×chunk 均值）", "", "| dim | name | loss |", "|---:|---|---:|"]
    for i, v in enumerate(dims):
        n = names[i] if i < len(names) else f"d{i}"
        mark = "  ← worst" if i == result.get("worst_dim") else ""
        lines.append(f"| {i} | {n} | {v}{mark} |")
    lines += [
        "",
        "提醒通道这次没接。看本文件和同目录 `action_dim_abort.json` / `loss_probe.jsonl`。",
        "常见根因：`norm_stats` 与 `delta_action_dims` 掩码不一致，或动作专家没热加载。",
        "",
    ]
    return "\n".join(lines)


def _write_action_dim_abort_report(checkpoint_dir: str, result: dict) -> str:
    """写 json + md，返回 md 路径。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    base = os.path.join(checkpoint_dir, "action_dim_abort")
    json_path = base + ".json"
    md_path = base + ".md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_format_action_dim_abort_md(result))
    return md_path


# END_INJECT


evaluate = _evaluate_action_dims
write_report = _write_action_dim_abort_report
format_report = _format_action_dim_abort_md


def mat_from_record(rec: dict) -> np.ndarray:
    if "matrix" in rec:
        return np.asarray(rec["matrix"], dtype=np.float64)
    dim = np.asarray(rec["dim_real"], dtype=np.float64)
    pad = float(rec.get("pad_mean") or 0.0)
    h = max(1, len(rec.get("per_step") or [1]))
    d = max(REAL_DIM, int(rec.get("action_dim") or REAL_DIM * 2))
    mat = np.full((h, d), pad, dtype=np.float64)
    mat[:, : len(dim)] = dim
    return mat


def evaluate_record(rec: dict, scalar_loss=None) -> dict:
    return _evaluate_action_dims(
        mat_from_record(rec),
        step=rec.get("step", 0),
        scalar_loss=scalar_loss,
    )


def replay_jsonl(path: str) -> list[dict]:
    """按时间顺序回放，返回每条的 evaluate 结果。"""
    text = sys.stdin.read() if path == "-" else pathlib.Path(path).read_text()
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out.append(evaluate_record(rec))
    return out


def first_abort(results: list[dict]) -> dict | None:
    for r in results:
        if r["abort"]:
            return r
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="回放 loss_probe.jsonl，看哪一步会被门禁停掉")
    ap.add_argument("jsonl", help="loss_probe.jsonl，或 - 表示 stdin")
    ap.add_argument("--all", action="store_true", help="打印每一条，不只第一条 abort")
    args = ap.parse_args()
    results = replay_jsonl(args.jsonl)
    if not results:
        raise SystemExit(f"{args.jsonl} 是空的")
    hit = first_abort(results)
    if args.all:
        for r in results:
            flag = "ABORT" if r["abort"] else "ok"
            print(
                f"  {flag:5} step={r['step']:<6} worst={r['worst_name']}={r['worst_val']} "
                f"ratio={r['ratio']} pad={r['pad_mean']} codes={r['codes']}"
            )
    if hit is None:
        last = results[-1]
        print(
            f"PASS  {len(results)} 条 step {results[0]['step']}→{last['step']} "
            f"均未触发（最后 worst={last['worst_name']}={last['worst_val']} ratio={last['ratio']}）"
        )
        return 0
    print(
        f"ABORT step={hit['step']} codes={hit['codes']} "
        f"{hit['worst_name']}={hit['worst_val']} ratio={hit['ratio']}"
    )
    for r in hit["reasons"]:
        print(f"  - {r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
