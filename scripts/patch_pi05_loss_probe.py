#!/usr/bin/env python3
"""给 openpi 的 PyTorch 训练脚本装「per-joint loss 探针 + 前 100 步逐维门禁 + TB」。

动机（2026-09-14 华为 16 NPU π0.5 事故复盘的第二层，2026-09-20 补上门禁，
2026-09-20 再补 TensorBoard，对齐 LingBot-VLA AsyncTBWriter）：
日志里那个标量 ``loss`` 是 ``mean([B, H, D])``，把全部结构压扁了。"动作专家随机初始化"、
"某几维索引错位"、"夹爪维不学"、"左右臂反接"、"pad 维泄漏"、"stats 与 delta 掩码拆开"
在标量曲线上一模一样 —— 都会正常下降。00036 旧 stats 把 R1 打到 12~15，标量却是 0.57。

本补丁在 ``loss.backward()`` 之前抓 ``losses`` 这个 ``[B, H, D]`` 未降维张量（不参与反传），
每个 log_interval：
  * 把 ``[H, D]`` 均值矩阵 + 与 TB 同源的标量（loss/lr/grad_norm/steptime/cat_losses）
    以及 ``cat_hists``（固定 bin 直方图）追加到 ``<checkpoint_dir>/loss_probe.jsonl``（AI / 门禁回放）
  * rank0 异步写 ``<checkpoint_dir>/tb/``（人看均值曲线；``PI05_TB=0`` 可关）
前 100 步**每步**跑 ``_guard_action_dims``：单维 ≥5 或 max/median ≥8 或 pad 冷或标量 ≥1
或 NaN → 写 ``action_dim_abort.md`` 并 ``raise ActionDimAbort`` 停训。
已装探针、未装门禁 / 未装 TB 的树会只补缺的那段（幂等）。

用法：
    python3 patch_pi05_loss_probe.py <path/to/scripts/train_pytorch.py> [--check]
幂等、纯文本插入；锚点不唯一即拒绝改动；先写临时文件，py_compile 通过才替换。
``--check`` 必须打出 ``cat_hists``、``subtask_sidecar_only`` 和 ``annotation_segments``。
若只看到旧的 ``OK 已含 loss 探针 + action-dim 门禁``，磁盘上还是旧脚本，apply 会被跳过。
华为镜像是 ``torch 2.x+cpu``：本补丁还会在 ``import torch`` 后插入
``torch_npu.contrib.transfer_to_npu``（江算 ImportError 则跳过）。没有这步
``setup_ddp`` 会把 8 个 rank 全放到 CPU，npu-smi 看起来像堆在一张卡上。
"""

from __future__ import annotations

import argparse
import os
import pathlib
import py_compile
import re
import shutil
import sys


def episode_part_from_frame(frame_index, episode_length, n_parts: int = 5) -> int:
    """Equal time bins 1..n_parts inside one episode. Last frame always lands in n_parts."""
    n = int(episode_length)
    if n <= 0:
        return 0
    fr = int(frame_index)
    if fr < 0:
        fr = 0
    if fr >= n:
        fr = n - 1
    return min(int(n_parts), max(1, int(fr * int(n_parts) / n) + 1))


# FM-MSE histogram: last bin is ≥ 10. Same edges in jsonl so AI and humans share one table.
LOSS_HIST_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0)


def hist_from_vals(vals) -> dict:
    """Per-sample FM → {n, mean, edges, counts}. counts[i] is [edges[i], edges[i+1]); last is ≥ 10."""
    xs = [float(v) for v in list(vals) if v == v]
    edges = list(LOSS_HIST_EDGES)
    counts = [0] * len(edges)
    for x in xs:
        idx = len(edges) - 1
        for i in range(len(edges) - 1):
            if x < edges[i + 1]:
                idx = i
                break
        counts[idx] += 1
    n = len(xs)
    return {
        "n": n,
        "mean": round((sum(xs) / n) if n else 0.0, 5),
        "edges": edges,
        "counts": counts,
    }


def merge_hists(hists) -> dict:
    """Sum counts across micro-batches. edges must match."""
    hs = [h for h in hists if isinstance(h, dict) and h.get("counts")]
    if not hs:
        return {"n": 0, "mean": 0.0, "edges": list(LOSS_HIST_EDGES), "counts": [0] * len(LOSS_HIST_EDGES)}
    edges = list(hs[0].get("edges") or LOSS_HIST_EDGES)
    counts = [0] * max(len(edges), len(hs[0]["counts"]))
    n = 0
    acc = 0.0
    for h in hs:
        c = h.get("counts") or []
        for i in range(min(len(counts), len(c))):
            counts[i] += int(c[i])
        ni = int(h.get("n") or 0)
        n += ni
        acc += float(h.get("mean") or 0.0) * ni
    return {
        "n": n,
        "mean": round(acc / n, 5) if n else 0.0,
        "edges": edges,
        "counts": counts,
    }


FUNC_ANCHOR = "def load_pytorch_weight_path("
BACKWARD_ANCHOR = "            # Backward pass\n            loss.backward()\n"
# 无 CE 的 tongbot 训练循环（infos.append 直接塞 dict）
INFO_ANCHOR_HEAD = (
    "            if is_main:\n"
    "                infos.append(\n"
    "                    {\n"
    '                        "loss": loss.item(),\n'
    '                        "learning_rate": optim.param_groups[0]["lr"],\n'
    '                        "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,\n'
    "                    }\n"
    "                )\n"
)
INFO_ANCHOR_HEAD_REPL = (
    "            if is_main:\n"
    "                info = {\n"
    '                    "loss": loss.item(),\n'
    '                    "learning_rate": optim.param_groups[0]["lr"],\n'
    '                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,\n'
    "                }\n"
    "                if fm_probe is not None:\n"
    '                    info["fm_probe"] = fm_probe\n'
    "                infos.append(info)\n"
)
# 带 CE 的工作树（先组 info，再 append）
INFO_ANCHOR_CE = (
    '                if ce_loss_v is not None:\n'
    '                    info["ce_loss"] = ce_loss_v\n'
    "                infos.append(info)\n"
)
LOG_ANCHOR = "                while loss_steps and loss_steps[-1] >= int(global_step):\n"
PROBE_WRITE_ANCHOR = (
    '                probe_mats = [i["fm_probe"] for i in infos if "fm_probe" in i]\n'
    "                if probe_mats:\n"
    "                    _write_loss_probe(config.checkpoint_dir, global_step, sum(probe_mats) / len(probe_mats))\n"
)
PROBE_WRITE_REPL = (
    PROBE_WRITE_ANCHOR
    + "                _write_tb_debug(\n"
    + "                    checkpoint_dir=config.checkpoint_dir,\n"
    + "                    step=global_step,\n"
    + "                    infos=infos,\n"
    + "                    elapsed=elapsed,\n"
    + "                    log_interval=config.log_interval,\n"
    + "                )\n"
)
WANDB_FINISH_ANCHOR = "    if is_main and config.wandb_enabled:\n        wandb.finish()\n"
WANDB_FINISH_REPL = (
    "    if is_main:\n"
    "        _close_tb_writer()\n"
    "    if is_main and config.wandb_enabled:\n"
    "        wandb.finish()\n"
)
FM_PROBE_LINE = "                    fm_probe = losses.detach().float().mean(dim=0).cpu().numpy()  # [H, D]\n"
GUARD_CALL = (
    FM_PROBE_LINE
    + "            if fm_probe is not None:\n"
    + "                _guard_action_dims(\n"
    + "                    checkpoint_dir=config.checkpoint_dir,\n"
    + "                    step=global_step,\n"
    + "                    mat=fm_probe,\n"
    + "                    scalar_loss=float(loss.detach()),\n"
    + "                    is_main=is_main,\n"
    + "                    device=device,\n"
    + "                )\n"
)
GUARD_WRAPPER = '''
def _guard_action_dims(checkpoint_dir, step, mat, scalar_loss, is_main, device) -> None:
    """前 100 步盯全部 action dim；异常写 report 并停训。PI05_ACTION_DIM_GUARD=0 可关。"""
    if os.environ.get("PI05_ACTION_DIM_GUARD", "1").strip().lower() in ("0", "false", "off", "no"):
        return
    result = _evaluate_action_dims(mat, step=int(step), scalar_loss=scalar_loss)
    abort = bool(result["abort"])
    try:
        if dist.is_available() and dist.is_initialized():
            flag = torch.tensor([1 if abort else 0], device=device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            abort = bool(int(flag.item()))
    except Exception:  # noqa: BLE001 - 集合失败时仍用本 rank 的判断
        pass
    if not abort:
        return
    if is_main:
        try:
            md = _write_action_dim_abort_report(checkpoint_dir, result)
            logging.error("ACTION-DIM ABORT report=%s", md)
        except Exception as e:  # noqa: BLE001
            logging.error("ACTION-DIM ABORT 写 report 失败：%s", e)
        try:
            _write_loss_probe(checkpoint_dir, step, mat)
        except Exception:  # noqa: BLE001
            pass
    msg = "; ".join(result.get("reasons") or ["action-dim guard abort"])
    logging.error("ACTION-DIM ABORT step=%s %s", step, msg)
    raise ActionDimAbort(f"step={step} {msg}  (report: {checkpoint_dir}/action_dim_abort.md)")


'''

# Helpers inserted before class _Pi05AsyncTBWriter on already-patched trees.
TB_FALLBACK_HELPERS = r'''
def _crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
    return crc ^ 0xFFFFFFFF


def _masked_crc32c(data: bytes) -> int:
    crc = _crc32c(data) & 0xFFFFFFFF
    return (((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def _tb_varint(n: int) -> bytes:
    out = bytearray()
    n = int(n) & ((1 << 64) - 1)
    while n > 0x7F:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _tb_key(field: int, wire: int) -> bytes:
    return _tb_varint((field << 3) | wire)


def _tb_len_delim(field: int, payload: bytes) -> bytes:
    return _tb_key(field, 2) + _tb_varint(len(payload)) + payload


def _tb_event_bytes(wall_time, step=None, file_version=None, tag=None, value=None) -> bytes:
    import struct

    body = _tb_key(1, 1) + struct.pack("<d", float(wall_time))
    if step is not None:
        body += _tb_key(2, 0) + _tb_varint(int(step))
    if file_version is not None:
        raw = str(file_version).encode("utf-8")
        body += _tb_len_delim(3, raw)
    if tag is not None:
        tag_b = str(tag).encode("utf-8")
        val = _tb_len_delim(1, tag_b) + _tb_key(2, 5) + struct.pack("<f", float(value))
        body += _tb_len_delim(5, _tb_len_delim(1, val))
    return body


def _tb_tfrecord(payload: bytes) -> bytes:
    import struct

    header = struct.pack("<Q", len(payload))
    return header + struct.pack("<I", _masked_crc32c(header)) + payload + struct.pack("<I", _masked_crc32c(payload))


class _Pi05FallbackTBWriter:
    """Valid tfevents scalars without the `tensorboard` pip extra."""

    def __init__(self, log_dir):
        import time

        os.makedirs(log_dir, exist_ok=True)
        fname = "events.out.tfevents.%s.%s.pi05" % (int(time.time()), os.getpid())
        self._path = os.path.join(log_dir, fname)
        self._fp = open(self._path, "wb")
        self._fp.write(_tb_tfrecord(_tb_event_bytes(time.time(), file_version="brain.Event:2")))
        self._fp.flush()

    def add_scalar(self, tag, scalar_value, global_step):
        import time

        payload = _tb_event_bytes(time.time(), step=int(global_step), tag=str(tag), value=float(scalar_value))
        self._fp.write(_tb_tfrecord(payload))

    def flush(self):
        self._fp.flush()

    def close(self):
        try:
            self.flush()
            self._fp.close()
        except Exception:
            pass


def _open_tb_backend(log_dir):
    force = os.environ.get("PI05_TB_BACKEND", "").strip().lower()
    if force not in ("fallback", "raw"):
        try:
            from torch.utils.tensorboard import SummaryWriter

            return SummaryWriter(log_dir=log_dir)
        except Exception as e:
            logging.warning("SummaryWriter 不可用（%s）；改用无依赖 tfevents 回退", e)
    return _Pi05FallbackTBWriter(log_dir)


'''

TB_BLOCK = r'''
# ---------------------------------------------------------------------------
# TensorBoard debug log（LingBot AsyncTBWriter 同款：rank0 异步标量）
# jsonl 仍留给门禁回放；TB 给人看曲线。PI05_TB=0 可关。写失败只 warning。
# 训练 venv 经常没有 `tensorboard` 包：SummaryWriter 失败则写同格式 tfevents 回退。
# ---------------------------------------------------------------------------
_TB_WRITER = None
_TB_DIM_NAMES = [f"L{j}" for j in range(1, 8)] + [f"R{j}" for j in range(1, 8)] + ["Lgrip", "Rgrip"]

''' + TB_FALLBACK_HELPERS + r'''
class _Pi05AsyncTBWriter:
    _QUEUE_WARN_THRESHOLD = 500

    def __init__(self, log_dir):
        import queue
        import threading

        self._writer = _open_tb_backend(log_dir)
        self._queue = queue.Queue()
        self._warn_logged = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def add_scalar(self, tag, scalar_value, global_step):
        try:
            if self._queue.qsize() > self._QUEUE_WARN_THRESHOLD and not self._warn_logged:
                logging.warning("pi05 TB: queue backlog=%s", self._queue.qsize())
                self._warn_logged = True
        except Exception:
            pass
        self._queue.put(("add_scalar", (tag, float(scalar_value), int(global_step))))

    def flush(self):
        self._queue.join()
        try:
            self._writer.flush()
        except Exception:
            pass

    def close(self):
        try:
            self.flush()
            self._queue.put(None)
            self._thread.join(timeout=10)
            self._writer.close()
        except Exception:
            pass

    def _worker(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                method, args = item
                getattr(self._writer, method)(*args)
            except Exception as e:
                logging.warning("pi05 TB write failed: %s", e)
            finally:
                self._queue.task_done()


def _get_tb_writer(checkpoint_dir):
    global _TB_WRITER
    if os.environ.get("PI05_TB", "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    if _TB_WRITER is False:
        return None
    if _TB_WRITER is not None:
        return _TB_WRITER
    try:
        log_dir = os.path.join(str(checkpoint_dir), "tb")
        os.makedirs(log_dir, exist_ok=True)
        _TB_WRITER = _Pi05AsyncTBWriter(log_dir)
        backend = type(getattr(_TB_WRITER, "_writer", None)).__name__
        logging.info("TensorBoard debug log → %s (%s)", log_dir, backend)
    except Exception as e:
        logging.warning("TensorBoard writer 创建失败（忽略）：%s", e)
        _TB_WRITER = False
    return _TB_WRITER if _TB_WRITER else None


def _close_tb_writer() -> None:
    global _TB_WRITER
    w = _TB_WRITER
    _TB_WRITER = False
    if w and w is not False:
        try:
            w.close()
        except Exception:
            pass


def _write_tb_debug(checkpoint_dir, step, infos, elapsed, log_interval) -> None:
    """分项 / 逐维 / lr / grad_norm / 步时 → TB。失败只 warning。"""
    try:
        writer = _get_tb_writer(checkpoint_dir)
        if writer is None or not infos:
            return
        n = max(1, len(infos))
        avg_loss = sum(float(i["loss"]) for i in infos) / n
        avg_lr = sum(float(i["learning_rate"]) for i in infos) / n
        gn = [float(i["grad_norm"]) for i in infos if i.get("grad_norm") is not None]
        avg_gn = (sum(gn) / len(gn)) if gn else None
        fm_vals = [float(i["fm_loss"]) for i in infos if "fm_loss" in i]
        ce_vals = [float(i["ce_loss"]) for i in infos if "ce_loss" in i]
        writer.add_scalar("training/loss", avg_loss, step)
        if fm_vals:
            writer.add_scalar("training/action_loss", sum(fm_vals) / len(fm_vals), step)
        else:
            writer.add_scalar("training/action_loss", avg_loss, step)
        if ce_vals:
            writer.add_scalar("training/ce_loss", sum(ce_vals) / len(ce_vals), step)
        if avg_gn is not None:
            writer.add_scalar("training/grad_norm", avg_gn, step)
        writer.add_scalar("training/lr", avg_lr, step)
        writer.add_scalar("steptime", float(elapsed) / max(1, int(log_interval)), step)
        cat_acc = {}
        for i in infos:
            for k, v in (i.get("cat_losses") or {}).items():
                cat_acc.setdefault(k, []).append(float(v))
        for k, vs in cat_acc.items():
            writer.add_scalar("detailed_loss/%s" % k, sum(vs) / len(vs), step)
        probe_mats = [i["fm_probe"] for i in infos if "fm_probe" in i]
        if not probe_mats:
            return
        mat = sum(probe_mats) / len(probe_mats)
        n_real = _probe_n_real(int(mat.shape[1]))
        names = _probe_names(n_real)
        real = mat[:, :n_real]
        dim = real.mean(axis=0)
        for name, v in zip(names, dim.tolist()):
            writer.add_scalar("Action loss dim/%s" % name, float(v), step)
        writer.add_scalar("training/real_mean", float(real.mean()), step)
        writer.add_scalar("training/unpad_loss", float(real.mean()), step)
        writer.add_scalar("training/unpad_dims", float(real.shape[1]), step)
        if mat.shape[1] > n_real:
            writer.add_scalar("training/pad_mean", float(mat[:, n_real:].mean()), step)
        if n_real >= 16:
            writer.add_scalar("Action loss group/joints", float(dim[:14].mean()), step)
            writer.add_scalar("Action loss group/gripper", float(dim[14:16].mean()), step)
        per_step = mat.mean(axis=1)
        writer.add_scalar("Action loss step/first", float(per_step[0]), step)
        writer.add_scalar("Action loss step/last", float(per_step[-1]), step)
        writer.add_scalar(
            "Action loss step/tail_head_ratio",
            float(per_step[-1]) / (float(per_step[0]) + 1e-8),
            step,
        )
    except Exception as e:
        logging.warning("TB debug 写入失败（忽略）：%s", e)


'''


def _inject_region() -> str:
    """从 pi05_action_dim_guard.py 抽出 BEGIN_INJECT..END_INJECT，避免两份逻辑。"""
    path = pathlib.Path(__file__).with_name("pi05_action_dim_guard.py")
    text = path.read_text(encoding="utf-8")
    start = text.find("# BEGIN_INJECT\n")
    end = text.find("# END_INJECT")
    if start < 0 or end < 0 or end <= start:
        raise SystemExit(f"!! {path} 缺少 BEGIN_INJECT/END_INJECT 标记")
    return text[start + len("# BEGIN_INJECT\n") : end].strip("\n") + "\n\n"

PROBE_BLOCK = '''
# ---------------------------------------------------------------------------
# per-joint × per-timestep loss 探针（2026-09-14 华为 π0.5 事故复盘）
# ---------------------------------------------------------------------------
# 标量 loss = mean([B, H, D]) 会掩盖所有结构性问题。这里保留 [H, D] 矩阵落盘。
# 判据：D=32 中后 16 维是 pad 0，其目标 u = ε，而 x_t = t·ε 使 ε 完全可知，
# 所以预训练好的 π0.5 pad 维 loss 已接近 0 —— pad_mean ≈ 1 等价于"动作专家是冷的"。
_PROBE_REAL_DIM = 16
_PROBE_PAD_MEAN_COLD = 0.5


def _loss_probe_stats(mat) -> dict:
    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。宽度来自已连接的数据集。"""
    n_real = _probe_n_real(int(mat.shape[1]))
    real = mat[:, :n_real]
    pad = mat[:, n_real:]
    dim = real.mean(axis=0)
    per_step = mat.mean(axis=1)
    first = float(per_step[0]) if per_step.size else 0.0
    last = float(per_step[-1]) if per_step.size else 0.0
    pad_dim = pad.mean(axis=0) if pad.size else np.asarray([])
    return {
        "dim_real": [round(float(v), 5) for v in dim],
        "dim_names": _probe_names(int(real.shape[1])),
        "dim_pad": [round(float(v), 5) for v in pad_dim],
        "probe_connected": bool(_PROBE_LAYOUT.get("connected")),
        "probe_source": _PROBE_LAYOUT.get("source"),
        "per_step": [round(float(v), 5) for v in per_step],
        "matrix": [[round(float(v), 5) for v in row] for row in mat],
        "real_mean": round(float(real.mean()), 5),
        "unpad_loss": round(float(real.mean()), 5),
        "unpad_dims": int(real.shape[1]),
        "pad_mean": round(float(pad.mean()), 5),
        "group_joints": round(float(dim[:14].mean()), 5) if dim.size >= 14 else None,
        "group_gripper": round(float(dim[14:16].mean()), 5) if dim.size >= 16 else None,
        "step_first": round(first, 5),
        "step_last": round(last, 5),
        "tail_head_ratio": round(last / (first + 1e-8), 5),
        "worst_dim": int(dim.argmax()),
        "best_dim": int(dim.argmin()),
        "verdict": "cold-expert" if float(pad.mean()) > _PROBE_PAD_MEAN_COLD else "warm",
    }


def _debug_info_scalars(infos, elapsed=None, log_interval=None) -> dict:
    """Average the same infos TensorBoard reads. Omit missing keys."""
    out = {}
    if not infos:
        return out
    n = max(1, len(infos))
    out["loss"] = round(sum(float(i["loss"]) for i in infos) / n, 5)
    out["lr"] = round(sum(float(i["learning_rate"]) for i in infos) / n, 8)
    gn = [float(i["grad_norm"]) for i in infos if i.get("grad_norm") is not None]
    if gn:
        out["grad_norm"] = round(sum(gn) / len(gn), 5)
    fm_vals = [float(i["fm_loss"]) for i in infos if "fm_loss" in i]
    ce_vals = [float(i["ce_loss"]) for i in infos if "ce_loss" in i]
    if fm_vals:
        out["fm_loss"] = round(sum(fm_vals) / len(fm_vals), 5)
    if ce_vals:
        out["ce_loss"] = round(sum(ce_vals) / len(ce_vals), 5)
    if elapsed is not None and log_interval is not None:
        out["steptime"] = round(float(elapsed) / max(1, int(log_interval)), 5)
    cat_acc = {}
    for i in infos:
        for k, v in (i.get("cat_losses") or {}).items():
            cat_acc.setdefault(k, []).append(float(v))
    if cat_acc:
        out["cat_losses"] = {k: round(sum(vs) / len(vs), 5) for k, vs in cat_acc.items()}
    hist_acc = {}
    for i in infos:
        for k, h in (i.get("cat_hists") or {}).items():
            if isinstance(h, dict):
                hist_acc.setdefault(k, []).append(h)
    if hist_acc:
        try:
            out["cat_hists"] = {k: _merge_hists(hs) for k, hs in hist_acc.items()}
        except NameError:
            pass
    return out


def _write_loss_probe(checkpoint_dir: str, step, mat, extras=None) -> None:
    """[H, D] 矩阵 + 与 TB 同源标量 → 一行 JSON。失败只 warning。"""
    try:
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, "loss_probe.jsonl")
        rec = {"step": int(step)}
        rec.update(_loss_probe_stats(mat))
        if extras:
            rec.update(extras)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\\n")
        extra = ""
        cats = rec.get("cat_losses") or {}
        if cats:
            extra = " cats=%s" % len(cats)
        logging.info(
            "PROBE step=%s real=%.4f pad=%.4f unpad=%.4f dims=%d worst=d%d(%.3f) best=d%d(%.3f) verdict=%s%s",
            step,
            rec["real_mean"],
            rec["pad_mean"],
            rec["unpad_loss"],
            rec["unpad_dims"],
            rec["worst_dim"],
            rec["dim_real"][rec["worst_dim"]],
            rec["best_dim"],
            rec["dim_real"][rec["best_dim"]],
            rec["verdict"],
            extra,
        )
    except Exception as e:  # noqa: BLE001 - 探针失败不能影响训练
        logging.warning("loss probe 写入失败（忽略）：%s", e)


'''

NEW_PROBE_STATS = (
    PROBE_BLOCK[PROBE_BLOCK.find("def _loss_probe_stats(") : PROBE_BLOCK.find("def _debug_info_scalars(")].strip()
    + "\n"
)
NEW_PROBE_WRITE = PROBE_BLOCK[PROBE_BLOCK.find("def _debug_info_scalars(") :].strip() + "\n"


def _require_anchor(src: str, anchor: str, what: str) -> None:
    n = src.count(anchor)
    if n != 1:
        raise SystemExit(f"!! 锚点不唯一（找到 {n} 处）：{what} —— 拒绝修改，请人工处理")


TORCH_IMPORT_ANCHOR = "import torch\nimport torch.distributed as dist\n"
NPU_TRANSFER_MARK = "torch_npu.contrib.transfer_to_npu"
NPU_TRANSFER_BLOCK = (
    "import torch\n"
    "try:\n"
    "    import torch_npu.contrib.transfer_to_npu  # noqa: F401\n"
    "except Exception:\n"
    "    pass\n"
    "import torch.distributed as dist\n"
)


def _apply_npu_transfer(src: str) -> str:
    """华为 torch 是 cpu 包；导入 transfer_to_npu 后 cuda:* / nccl 走 NPU+HCCL。"""
    if NPU_TRANSFER_MARK in src:
        return src
    _require_anchor(src, TORCH_IMPORT_ANCHOR, "import torch + torch.distributed")
    return src.replace(TORCH_IMPORT_ANCHOR, NPU_TRANSFER_BLOCK, 1)


def _apply_probe(src: str) -> str:
    """装 [H,D] 探针。已有则原样返回。"""
    if "_write_loss_probe" in src:
        return src
    for anchor, what in (
        (FUNC_ANCHOR, "load_pytorch_weight_path 函数定义"),
        (BACKWARD_ANCHOR, "backward 调用块"),
        (LOG_ANCHOR, "loss 历史写入处"),
    ):
        _require_anchor(src, anchor, what)
    if src.count(INFO_ANCHOR_HEAD) == 1:
        info_anchor, info_repl = INFO_ANCHOR_HEAD, INFO_ANCHOR_HEAD_REPL
    elif src.count(INFO_ANCHOR_CE) == 1:
        info_anchor = INFO_ANCHOR_CE
        info_repl = INFO_ANCHOR_CE.replace(
            "                infos.append(info)\n",
            '                if fm_probe is not None:\n'
            '                    info["fm_probe"] = fm_probe\n'
            "                infos.append(info)\n",
        )
    else:
        raise SystemExit(
            "!! 锚点不唯一（找到 0 处）：info 收集 / infos.append —— 拒绝修改，请人工处理"
        )
    if "\nimport os\n" not in src and not src.startswith("import os\n"):
        raise SystemExit("!! 找不到 import os —— 文件结构与预期不符，拒绝修改")
    if "\nimport numpy as np\n" not in src:
        raise SystemExit("!! 找不到 'import numpy as np' —— 文件结构与预期不符，拒绝修改")

    src = src.replace(FUNC_ANCHOR, PROBE_BLOCK.lstrip("\n") + FUNC_ANCHOR, 1)
    src = src.replace(
        BACKWARD_ANCHOR,
        "            # per-joint × per-timestep 探针：不进反传，只取 batch 均值\n"
        "            fm_probe = None\n"
        "            if isinstance(losses, torch.Tensor) and losses.dim() == 3:\n"
        "                with torch.no_grad():\n"
        + FM_PROBE_LINE
        + "\n"
        + BACKWARD_ANCHOR,
        1,
    )
    src = src.replace(info_anchor, info_repl, 1)
    src = src.replace(
        LOG_ANCHOR,
        "                probe_mats = [i[\"fm_probe\"] for i in infos if \"fm_probe\" in i]\n"
        "                if probe_mats:\n"
        "                    _write_loss_probe(config.checkpoint_dir, global_step, sum(probe_mats) / len(probe_mats))\n"
        + LOG_ANCHOR,
        1,
    )
    return src


def _apply_guard(src: str) -> str:
    """在已有探针上装逐维门禁。已有则原样返回。"""
    if "def _guard_action_dims(" in src:
        return src
    if "_write_loss_probe" not in src:
        raise SystemExit("!! 门禁依赖 loss 探针，请先装探针")
    _require_anchor(src, FUNC_ANCHOR, "load_pytorch_weight_path 函数定义")
    _require_anchor(src, FM_PROBE_LINE, "fm_probe 赋值行")
    block = _inject_region() + GUARD_WRAPPER
    src = src.replace(FUNC_ANCHOR, block + FUNC_ANCHOR, 1)
    src = src.replace(FM_PROBE_LINE, GUARD_CALL, 1)
    return src


def _upgrade_tb_fallback(src: str) -> str:
    """已有 TB 但缺无依赖 tfevents 回退时补上。已有则原样返回。"""
    if "class _Pi05FallbackTBWriter" in src:
        return src
    old_init = (
        "        from torch.utils.tensorboard import SummaryWriter\n"
        "\n"
        "        self._writer = SummaryWriter(log_dir=log_dir)\n"
    )
    new_init = "        self._writer = _open_tb_backend(log_dir)\n"
    if old_init not in src:
        raise SystemExit("!! TB fallback 升级找不到旧 SummaryWriter 初始化")
    src = src.replace(old_init, new_init, 1)
    needle = "class _Pi05AsyncTBWriter:\n"
    if needle not in src:
        raise SystemExit("!! TB fallback 升级找不到 _Pi05AsyncTBWriter")
    src = src.replace(needle, TB_FALLBACK_HELPERS.lstrip("\n") + needle, 1)
    return src


def _apply_tb(src: str) -> str:
    """在已有探针上装 TensorBoard debug log。已有则补 fallback，齐全则原样返回。"""
    if "def _write_tb_debug(" in src:
        return _upgrade_tb_fallback(src)
    if "_write_loss_probe" not in src:
        raise SystemExit("!! TB debug log 依赖 loss 探针，请先装探针")
    _require_anchor(src, FUNC_ANCHOR, "load_pytorch_weight_path 函数定义")
    _require_anchor(src, PROBE_WRITE_ANCHOR, "loss_probe.jsonl 写入处")
    src = src.replace(FUNC_ANCHOR, TB_BLOCK.lstrip("\n") + FUNC_ANCHOR, 1)
    src = src.replace(PROBE_WRITE_ANCHOR, PROBE_WRITE_REPL, 1)
    if src.count(WANDB_FINISH_ANCHOR) == 1:
        src = src.replace(WANDB_FINISH_ANCHOR, WANDB_FINISH_REPL, 1)
    return src


CAT_BLOCK = r'''
def _sanitize_loss_cat(raw) -> str:
    """Short closed-set phrase → TB tag piece. Long task prompts become empty (dataset bucket only)."""
    s = str(raw or "").strip()
    if not s or "\n" in s or len(s) > 80:
        return ""
    out = []
    for ch in s.lower():
        out.append(ch if (ch.isalnum() or ch in " -_") else "_")
    s = "_".join("".join(out).split())
    return s[:64]


_LOSS_HIST_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0)


def _hist_from_vals(vals) -> dict:
    xs = [float(v) for v in list(vals) if v == v]
    edges = list(_LOSS_HIST_EDGES)
    counts = [0] * len(edges)
    for x in xs:
        idx = len(edges) - 1
        for i in range(len(edges) - 1):
            if x < edges[i + 1]:
                idx = i
                break
        counts[idx] += 1
    n = len(xs)
    return {
        "n": n,
        "mean": round((sum(xs) / n) if n else 0.0, 5),
        "edges": edges,
        "counts": counts,
    }


def _merge_hists(hists) -> dict:
    hs = [h for h in hists if isinstance(h, dict) and h.get("counts")]
    if not hs:
        return {"n": 0, "mean": 0.0, "edges": list(_LOSS_HIST_EDGES), "counts": [0] * len(_LOSS_HIST_EDGES)}
    edges = list(hs[0].get("edges") or _LOSS_HIST_EDGES)
    counts = [0] * max(len(edges), len(hs[0]["counts"]))
    n = 0
    acc = 0.0
    for h in hs:
        c = h.get("counts") or []
        for i in range(min(len(counts), len(c))):
            counts[i] += int(c[i])
        ni = int(h.get("n") or 0)
        n += ni
        acc += float(h.get("mean") or 0.0) * ni
    return {
        "n": n,
        "mean": round(acc / n, 5) if n else 0.0,
        "edges": edges,
        "counts": counts,
    }


def _group_detailed_loss(losses, debug_cats, data_config, hists_out=None) -> dict:
    """LingBot detailed_loss: per-sample FM grouped by dataset / subtask / ep_part. Not a sampling ratio."""
    out = {}
    try:
        repo = ""
        if isinstance(debug_cats, dict) and debug_cats.get("dataset"):
            repo = str(debug_cats["dataset"])
        elif data_config is not None:
            repo = str(getattr(data_config, "repo_id", "") or "")
        repo = os.path.basename(str(repo).rstrip("/")) or "dataset"
        repo = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in repo)[:64] or "dataset"
        if not isinstance(losses, torch.Tensor) or losses.dim() != 3:
            return out
        with torch.no_grad():
            per = losses.detach().float()
            d = min(16, per.shape[-1])
            per = per[..., :d].mean(dim=tuple(range(1, per.ndim))).cpu().numpy()
        buckets = {repo: [float(x) for x in per]}
        if isinstance(debug_cats, dict):
            names = debug_cats.get("subtask")
            if names:
                for i, name in enumerate(list(names)[: len(per)]):
                    tag = _sanitize_loss_cat(name)
                    if tag:
                        buckets.setdefault("subtask/" + tag, []).append(float(per[i]))
            steps = debug_cats.get("annotation_steps")
            if steps and isinstance(losses, torch.Tensor) and losses.ndim == 3:
                per_h = losses.detach().float().mean(dim=-1).cpu().numpy()
                for i, blob in enumerate(list(steps)[: len(per_h)]):
                    records = str(blob or "").split(chr(31))
                    width = int(per_h.shape[1])
                    for h, rec in enumerate(records[:width]):
                        for tag in _annotation_tags(rec):
                            buckets.setdefault("annotation/" + tag, []).append(float(per_h[i, h]))
            parts = debug_cats.get("ep_part")
            if parts:
                for i, part in enumerate(list(parts)[: len(per)]):
                    tag = str(part).strip()
                    if tag in ("1", "2", "3", "4", "5"):
                        buckets.setdefault("ep_part/" + tag, []).append(float(per[i]))
        for k, vs in buckets.items():
            if vs:
                out[k] = sum(vs) / len(vs)
        if hists_out is not None:
            for k, vs in buckets.items():
                if vs:
                    hists_out[k] = _hist_from_vals(vs)
    except Exception:
        return {}
    return out


'''

CAT_CAPTURE = (
    "            cat_hists = {}\n"
    "            cat_losses = _group_detailed_loss(\n"
    "                losses if isinstance(losses, torch.Tensor) else None,\n"
    '                getattr(loader, "_debug_loss_cats", None),\n'
    "                data_config,\n"
    "                hists_out=cat_hists,\n"
    "            )\n"
    "            # Backward pass\n"
    "            loss.backward()\n"
)

INFO_CAT_ANCHOR = (
    '                if fm_probe is not None:\n'
    '                    info["fm_probe"] = fm_probe\n'
    "                infos.append(info)\n"
)
INFO_CAT_REPL = (
    '                if fm_probe is not None:\n'
    '                    info["fm_probe"] = fm_probe\n'
    "                if cat_losses:\n"
    '                    info["cat_losses"] = cat_losses\n'
    "                if cat_hists:\n"
    '                    info["cat_hists"] = cat_hists\n'
    "                infos.append(info)\n"
)
STEPTIME_THEN_PROBE = (
    '        writer.add_scalar("steptime", float(elapsed) / max(1, int(log_interval)), step)\n'
    '        probe_mats = [i["fm_probe"] for i in infos if "fm_probe" in i]\n'
)
STEPTIME_THEN_CAT = (
    '        writer.add_scalar("steptime", float(elapsed) / max(1, int(log_interval)), step)\n'
    "        cat_acc = {}\n"
    "        for i in infos:\n"
    '            for k, v in (i.get("cat_losses") or {}).items():\n'
    "                cat_acc.setdefault(k, []).append(float(v))\n"
    "        for k, vs in cat_acc.items():\n"
    '            writer.add_scalar("detailed_loss/%s" % k, sum(vs) / len(vs), step)\n'
    '        probe_mats = [i["fm_probe"] for i in infos if "fm_probe" in i]\n'
)


def _apply_cat(src: str) -> str:
    """按数据集 / subtask 分组动作 FM，写 detailed_loss/*。已有则原样返回。"""
    if "def _group_detailed_loss(" in src:
        return src
    if "_write_loss_probe" not in src:
        raise SystemExit("!! detailed_loss 依赖 loss 探针，请先装探针")
    _require_anchor(src, FUNC_ANCHOR, "load_pytorch_weight_path 函数定义")
    _require_anchor(src, BACKWARD_ANCHOR, "backward 调用块")
    _require_anchor(src, INFO_CAT_ANCHOR, "fm_probe 写入 info")
    src = src.replace(FUNC_ANCHOR, CAT_BLOCK.lstrip("\n") + FUNC_ANCHOR, 1)
    src = src.replace(BACKWARD_ANCHOR, CAT_CAPTURE, 1)
    src = src.replace(INFO_CAT_ANCHOR, INFO_CAT_REPL, 1)
    if src.count(STEPTIME_THEN_PROBE) == 1:
        src = src.replace(STEPTIME_THEN_PROBE, STEPTIME_THEN_CAT, 1)
    return src


def _find_data_loader(train_pytorch: str) -> pathlib.Path | None:
    p = pathlib.Path(train_pytorch).resolve()
    cand = p.parent.parent / "src/openpi/training/data_loader.py"
    return cand if cand.is_file() else None


LOADER_HELPERS = r'''
_LOSS_CAT_MAX = 96


def _drop_non_numeric(tree):
    """torch.as_tensor cannot take numpy.str_ / object leaves (e.g. leftover ep_part text)."""
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S", "O"):
                continue
            out[key] = _drop_non_numeric(value)
        return out
    return tree


def _item_cat_str(item, key: str) -> str:
    if not isinstance(item, dict):
        return ""
    v = item.get(key, "")
    if v is None:
        return ""
    if hasattr(v, "item"):
        try:
            v = v.item()
        except Exception:
            v = str(v)
    return str(v).strip()


def _encode_loss_cat_batch(strs, max_len: int = _LOSS_CAT_MAX):
    arr = np.zeros((len(strs), max_len), dtype=np.uint8)
    for i, s in enumerate(strs):
        b = (s or "").encode("utf-8", errors="replace")[:max_len]
        if b:
            arr[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
    return arr


def _decode_loss_cat_batch(tensor):
    if tensor is None:
        return None
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    arr = np.asarray(tensor)
    if arr.ndim != 2:
        return None
    out = []
    for row in arr:
        text = bytes(int(x) for x in row.tolist()).split(b"\x00", 1)[0]
        out.append(text.decode("utf-8", errors="replace").strip())
    return out


def _pack_loss_cats(items) -> dict:
    packed = {}
    prompts = [_item_cat_str(it, "prompt") for it in items]
    subtasks = [_item_cat_str(it, "subtask") for it in items]
    if any(prompts):
        packed["loss_cat_prompt"] = _encode_loss_cat_batch(prompts)
    if any(subtasks):
        packed["loss_cat_subtask"] = _encode_loss_cat_batch(subtasks)
    parts = [_item_cat_str(it, "ep_part") for it in items]
    if any(parts):
        packed["loss_cat_ep_part"] = _encode_loss_cat_batch(parts)
    anns = [_item_cat_str(it, "annotation") for it in items]
    if any(anns):
        packed["loss_cat_annotation"] = _encode_loss_cat_batch(anns)
    return packed


def _unpack_loss_cats(batch, data_config) -> dict:
    repo = ""
    if data_config is not None:
        repo = str(getattr(data_config, "repo_id", "") or "")
    repo = os.path.basename(str(repo).rstrip("/")) or "dataset"
    cats = {"dataset": repo}
    if isinstance(batch, dict):
        decoded = _decode_loss_cat_batch(batch.get("loss_cat_subtask"))
        if decoded:
            cats["subtask"] = decoded
        decoded_p = _decode_loss_cat_batch(batch.get("loss_cat_prompt"))
        if decoded_p:
            cats["prompt"] = decoded_p
        decoded_e = _decode_loss_cat_batch(batch.get("loss_cat_ep_part"))
        if decoded_e:
            cats["ep_part"] = decoded_e
        decoded_a = _decode_loss_cat_batch(batch.get("loss_cat_annotation"))
        if decoded_a:
            cats["annotation"] = decoded_a
    return cats


'''

COLLATE_OLD = (
    "def _collate_fn(items):\n"
    '    """Collate the batch elements into batched numpy arrays."""\n'
    "    # Make sure to convert to numpy arrays before stacking since some of the incoming elements\n"
    "    # may be JAX arrays.\n"
    "    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
    "    return _drop_non_numeric(batched)\n"
)
COLLATE_NEW = (
    "def _collate_fn(items):\n"
    '    """Collate the batch elements into batched numpy arrays."""\n'
    "    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
    "    batched = _drop_non_numeric(batched)\n"
    "    if isinstance(batched, dict):\n"
    "        batched.update(_pack_loss_cats(items))\n"
    "    return batched\n"
)
# 江算/华为树常见：collate 直接 return tree.map，没有 _drop_non_numeric。
COLLATE_OLD_BARE = (
    "def _collate_fn(items):\n"
    '    """Collate the batch elements into batched numpy arrays."""\n'
    "    # Make sure to convert to numpy arrays before stacking since some of the incoming elements\n"
    "    # may be JAX arrays.\n"
    "    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
)
COLLATE_NEW_BARE = (
    "def _collate_fn(items):\n"
    '    """Collate the batch elements into batched numpy arrays."""\n'
    "    # Make sure to convert to numpy arrays before stacking since some of the incoming elements\n"
    "    # may be JAX arrays.\n"
    "    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
    "    batched = _drop_non_numeric(batched)\n"
    "    if isinstance(batched, dict):\n"
    "        batched.update(_pack_loss_cats(items))\n"
    "    return batched\n"
)
COLLATE_BARE_NO_DROP = (
    "    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
    "    if isinstance(batched, dict):\n"
    "        batched.update(_pack_loss_cats(items))\n"
    "    return batched\n"
)
COLLATE_BARE_WITH_DROP = (
    "    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)\n"
    "    batched = _drop_non_numeric(batched)\n"
    "    if isinstance(batched, dict):\n"
    "        batched.update(_pack_loss_cats(items))\n"
    "    return batched\n"
)
LOADER_ITER_OLD = (
    "    def __iter__(self):\n"
    "        for batch in self._data_loader:\n"
    "            yield _model.Observation.from_dict(batch), batch[\"actions\"]\n"
)
LOADER_ITER_NEW = (
    "    def __iter__(self):\n"
    "        for batch in self._data_loader:\n"
    "            self._debug_loss_cats = _unpack_loss_cats(batch, self._data_config)\n"
    "            yield _model.Observation.from_dict(batch), batch[\"actions\"]\n"
)
DEBUG_ATTACH = '''
    # Debug log: keep per-frame subtask text for detailed_loss/subtask/* even when
    # it is not the action prompt and CE is off. Does not overwrite ``prompt``.
    if not getattr(data_config, "subtask_ce", False):
        root = pathlib.Path(dataset_meta.root) / "meta"
        spans_file = None
        for name in ("episodes_detailed_task.jsonl", "subtask_spans.jsonl"):
            cand = root / name
            if cand.is_file():
                spans_file = cand
                break
        if spans_file is not None:
            dataset = TransformedDataset(dataset, [_transforms.AttachSubtaskFromSpans.from_jsonl(spans_file)])

'''


DROP_HELPER = '''
def _drop_non_numeric(tree):
    """torch.as_tensor cannot take numpy.str_ / object leaves (e.g. leftover ep_part text)."""
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S", "O"):
                continue
            out[key] = _drop_non_numeric(value)
        return out
    return tree


'''


def _apply_drop_non_numeric(src: str) -> str:
    """Bare collate stacks ep_part strings → torch.as_tensor TypeError. Already dropping → no-op."""
    if "def _drop_non_numeric(" not in src:
        needle = "def _collate_fn(items):\n"
        _require_anchor(src, needle, "_collate_fn 插入 _drop_non_numeric")
        src = src.replace(needle, DROP_HELPER.lstrip("\n") + needle, 1)
    if src.count(COLLATE_BARE_NO_DROP) == 1:
        src = src.replace(COLLATE_BARE_NO_DROP, COLLATE_BARE_WITH_DROP, 1)
    return src


def patched_loader_source(src: str) -> str:
    if "def _pack_loss_cats(" not in src:
        if src.count(COLLATE_OLD) == 1:
            collate_old, collate_new = COLLATE_OLD, COLLATE_NEW
        elif src.count(COLLATE_OLD_BARE) == 1:
            collate_old, collate_new = COLLATE_OLD_BARE, COLLATE_NEW_BARE
        else:
            _require_anchor(src, COLLATE_OLD, "data_loader _collate_fn")
            collate_old, collate_new = COLLATE_OLD, COLLATE_NEW
        _require_anchor(src, LOADER_ITER_OLD, "DataLoaderImpl.__iter__")
        src = src.replace(collate_old, LOADER_HELPERS.lstrip("\n") + collate_new, 1)
        src = src.replace(LOADER_ITER_OLD, LOADER_ITER_NEW, 1)
        marker = (
            '                "data.subtask_ce=true but meta/episodes_detailed_task.jsonl missing; '
            'CE labels will be empty"\n'
            "            )\n\n"
            "    return dataset\n"
        )
        if src.count(marker) == 1:
            src = src.replace(
                marker,
                '                "data.subtask_ce=true but meta/episodes_detailed_task.jsonl missing; '
                'CE labels will be empty"\n'
                "            )\n"
                + DEBUG_ATTACH
                + "    return dataset\n",
                1,
            )
    return _apply_task_loss_loader(_apply_annotation_loader(_apply_drop_non_numeric(_apply_loader_ep_part(src))))


OLD_PACK_CATS = '''def _pack_loss_cats(items) -> dict:
    """Keep prompt/subtask through collate as uint8 so debug log can group FM by category."""
    packed = {}
    prompts = [_item_cat_str(it, "prompt") for it in items]
    subtasks = [_item_cat_str(it, "subtask") for it in items]
    if any(prompts):
        packed["loss_cat_prompt"] = _encode_loss_cat_batch(prompts)
    if any(subtasks):
        packed["loss_cat_subtask"] = _encode_loss_cat_batch(subtasks)
    return packed
'''

NEW_PACK_CATS = '''def _pack_loss_cats(items) -> dict:
    """Keep prompt/subtask/ep_part through collate as uint8 so debug log can group FM by category."""
    packed = {}
    prompts = [_item_cat_str(it, "prompt") for it in items]
    subtasks = [_item_cat_str(it, "subtask") for it in items]
    if any(prompts):
        packed["loss_cat_prompt"] = _encode_loss_cat_batch(prompts)
    if any(subtasks):
        packed["loss_cat_subtask"] = _encode_loss_cat_batch(subtasks)
    parts = [_item_cat_str(it, "ep_part") for it in items]
    if any(parts):
        packed["loss_cat_ep_part"] = _encode_loss_cat_batch(parts)
    anns = [_item_cat_str(it, "annotation") for it in items]
    if any(anns):
        packed["loss_cat_annotation"] = _encode_loss_cat_batch(anns)
    return packed
'''

OLD_UNPACK_CATS = '''    if isinstance(batch, dict):
        decoded = _decode_loss_cat_batch(batch.get("loss_cat_subtask"))
        if decoded:
            cats["subtask"] = decoded
        decoded_p = _decode_loss_cat_batch(batch.get("loss_cat_prompt"))
        if decoded_p:
            cats["prompt"] = decoded_p
    return cats
'''

NEW_UNPACK_CATS = '''    if isinstance(batch, dict):
        decoded = _decode_loss_cat_batch(batch.get("loss_cat_subtask"))
        if decoded:
            cats["subtask"] = decoded
        decoded_p = _decode_loss_cat_batch(batch.get("loss_cat_prompt"))
        if decoded_p:
            cats["prompt"] = decoded_p
        decoded_e = _decode_loss_cat_batch(batch.get("loss_cat_ep_part"))
        if decoded_e:
            cats["ep_part"] = decoded_e
        decoded_a = _decode_loss_cat_batch(batch.get("loss_cat_annotation"))
        if decoded_a:
            cats["annotation"] = decoded_a
    return cats
'''

EP_PART_HELPERS = r'''
def _load_episode_lengths(repo_id) -> dict:
    """LeRobot meta/episodes.jsonl → {episode_index: length}."""
    import json

    if not repo_id or str(repo_id) == "fake":
        return {}
    candidates = [pathlib.Path(str(repo_id)) / "meta" / "episodes.jsonl"]
    try:
        meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
        candidates.append(pathlib.Path(meta.root) / "meta" / "episodes.jsonl")
    except Exception:
        pass
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {}
    out = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ep = int(obj.get("episode_index", obj.get("episode_id", -1)))
            n = obj.get("length", obj.get("num_frames"))
            if ep >= 0 and n:
                out[ep] = int(n)
    return out


# BEGIN_ANNOTATION_LOSS
def _load_annotation_segments(repo_id) -> dict:
    """meta/subtask_segments.jsonl → {episode: ((hand, t0, t1, label), ...)}."""
    import json

    if not repo_id or str(repo_id) == "fake":
        return {}
    path = pathlib.Path(str(repo_id)) / "meta" / "subtask_segments.jsonl"
    if not path.is_file():
        return {}
    by = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            hand = str(obj.get("hand") or "").strip().lower()
            label = str(obj.get("label") or obj.get("skill") or obj.get("action_text") or "").strip().lower()
            if hand not in ("left", "right", "") or not label:
                continue
            try:
                ep = int(obj.get("episode", obj.get("episode_index")))
                t0 = int(obj["t0"] if "t0" in obj else obj["start_frame"])
                t1 = int(obj["t1"] if "t1" in obj else obj["end_frame"])
            except (KeyError, TypeError, ValueError):
                continue
            if t1 <= t0:
                continue
            by.setdefault(ep, []).append((hand, t0, t1, label))
    return {ep: tuple(rows) for ep, rows in by.items()}


class AttachAnnotationSegments:
    """Tag every action-chunk step from subtask_segments.jsonl. Does not change the prompt.

    One frame often hits several annotations (both hands, overlapping spans).
    ``annotation_steps`` has one field per action step, joined by chr(31).
    Tags inside a step are ``left_pick|right_move``, joined by ``|``.
    The probe puts each step's own loss into every tag active on that step.
    """

    def __init__(self, spans, horizon=1):
        self._spans = spans or {}
        self._horizon = max(1, int(horizon or 1))

    def _hits(self, ep, fr):
        hits = []
        for hand, t0, t1, label in self._spans.get(ep, ()):
            if t0 <= fr < t1:
                tag = (hand + "_" + label) if hand else label
                if tag not in hits:
                    hits.append(tag)
        hits.sort()
        return hits

    def __call__(self, data):
        if not isinstance(data, dict) or not self._spans:
            return data
        ep = data.get("episode_index", data.get("episode"))
        fr = data.get("frame_index")
        if ep is None or fr is None:
            return data
        try:
            ep = int(ep.item() if hasattr(ep, "item") else ep)
            fr = int(fr.item() if hasattr(fr, "item") else fr)
        except Exception:
            return data
        steps = ["|".join(self._hits(ep, fr + h)) for h in range(self._horizon)]
        if not any(steps):
            return data
        data = dict(data)
        if steps[0]:
            data["annotation"] = steps[0]
        data["annotation_steps"] = chr(31).join(steps)
        return data


# END_ANNOTATION_LOSS
class AttachEpisodePart:
    """Tag sample with ep_part in {1..5}: equal time quintile of its episode. No VLM."""

    def __init__(self, lengths, n_parts: int = 5):
        self._lengths = {int(k): int(v) for k, v in (lengths or {}).items()}
        self._n = int(n_parts)

    def __call__(self, data):
        if not isinstance(data, dict) or not self._lengths:
            return data
        ep = data.get("episode_index", data.get("episode"))
        fr = data.get("frame_index")
        if ep is None or fr is None:
            return data
        try:
            ep = int(ep.item() if hasattr(ep, "item") else ep)
            fr = int(fr.item() if hasattr(fr, "item") else fr)
        except Exception:
            return data
        n = self._lengths.get(ep)
        if not n:
            return data
        if fr < 0:
            fr = 0
        if fr >= n:
            fr = n - 1
        part = min(self._n, max(1, int(fr * self._n / n) + 1))
        data = dict(data)
        data["ep_part"] = str(part)
        # Only the string label goes downstream. 0-d frame_index/episode_index
        # are in some LeRobot norm_stats.json; Normalize would IndexError.
        data.pop("frame_index", None)
        data.pop("episode_index", None)
        return data


'''

TRANSFORM_DS_OLD = (
    "    return TransformedDataset(\n"
    "        dataset,\n"
    "        [\n"
    "            *data_config.repack_transforms.inputs,\n"
    "            *data_config.data_transforms.inputs,\n"
    "            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),\n"
    "            *data_config.model_transforms.inputs,\n"
    "        ],\n"
    "    )\n"
)
TRANSFORM_DS_NEW = (
    "    tfs = [*data_config.repack_transforms.inputs]\n"
    "    ann = _load_annotation_segments(getattr(data_config, \"repo_id\", None))\n"
    "    if ann:\n"
    "        logging.info(\n"
    "            \"annotation loss groups: %s episodes from meta/subtask_segments.jsonl\",\n"
    "            len(ann),\n"
    "        )\n"
    "        tfs.append(AttachAnnotationSegments(ann, action_horizon))\n"
    "    lengths = _load_episode_lengths(data_config.repo_id)\n"
    "    if lengths:\n"
    "        tfs.append(AttachEpisodePart(lengths))\n"
    "    tfs += [\n"
    "        *data_config.data_transforms.inputs,\n"
    "        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),\n"
    "        *data_config.model_transforms.inputs,\n"
    "    ]\n"
    "    return TransformedDataset(\n"
    "        dataset,\n"
    "        tfs,\n"
    "    )\n"
)
TRANSFORM_DS_LATE = (
    "    tfs = [\n"
    "        *data_config.repack_transforms.inputs,\n"
    "        *data_config.data_transforms.inputs,\n"
    "        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),\n"
    "        *data_config.model_transforms.inputs,\n"
    "    ]\n"
    "    lengths = _load_episode_lengths(data_config.repo_id)\n"
    "    if lengths:\n"
    "        tfs.append(AttachEpisodePart(lengths))\n"
    "    return TransformedDataset(\n"
    "        dataset,\n"
    "        tfs,\n"
    "    )\n"
)
TRANSFORM_ITERABLE_OLD = (
    "    return IterableTransformedDataset(\n"
    "        dataset,\n"
    "        [\n"
    "            *data_config.repack_transforms.inputs,\n"
    "            *data_config.data_transforms.inputs,\n"
    "            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),\n"
    "            *data_config.model_transforms.inputs,\n"
    "        ],\n"
    "        is_batched=is_batched,\n"
    "    )\n"
)
TRANSFORM_ITERABLE_NEW = (
    "    tfs = [*data_config.repack_transforms.inputs]\n"
    "    ann = _load_annotation_segments(getattr(data_config, \"repo_id\", None))\n"
    "    if ann:\n"
    "        logging.info(\n"
    "            \"annotation loss groups: %s episodes from meta/subtask_segments.jsonl\",\n"
    "            len(ann),\n"
    "        )\n"
    "        tfs.append(AttachAnnotationSegments(ann, action_horizon))\n"
    "    lengths = _load_episode_lengths(data_config.repo_id)\n"
    "    if lengths:\n"
    "        tfs.append(AttachEpisodePart(lengths))\n"
    "    tfs += [\n"
    "        *data_config.data_transforms.inputs,\n"
    "        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),\n"
    "        *data_config.model_transforms.inputs,\n"
    "    ]\n"
    "    return IterableTransformedDataset(\n"
    "        dataset,\n"
    "        tfs,\n"
    "        is_batched=is_batched,\n"
    "    )\n"
)
REPACK_KEEP_OLD = '        for k in ("prompt", "subtask", "episode_index", "frame_index"):\n'
REPACK_KEEP_NEW = '        for k in ("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation"):\n'
REPACK_BARE_OLD = (
    "        result = jax.tree.map(get_value, self.structure)\n"
    "        return result\n"
)
REPACK_BARE_NEW = (
    "        result = jax.tree.map(get_value, self.structure)\n"
    "        # Keep language/CE fields that the LeRobot sample already has; the\n"
    "        # structure map usually only lists images/state/actions.\n"
    '        for k in ("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation"):\n'
    "            if k in data and k not in result:\n"
    "                result[k] = data[k]\n"
    "        return result\n"
)
OLD_ATTACH_TAIL = (
    "        n = self._lengths.get(ep)\n"
    "        if not n:\n"
    "            return data\n"
    "        part = min(self._n, max(1, int(fr * self._n / n) + 1))\n"
    "        data = dict(data)\n"
    '        data["ep_part"] = str(part)\n'
    "        return data\n"
)
NEW_ATTACH_TAIL = (
    "        n = self._lengths.get(ep)\n"
    "        if not n:\n"
    "            return data\n"
    "        if fr < 0:\n"
    "            fr = 0\n"
    "        if fr >= n:\n"
    "            fr = n - 1\n"
    "        part = min(self._n, max(1, int(fr * self._n / n) + 1))\n"
    "        data = dict(data)\n"
    '        data["ep_part"] = str(part)\n'
    "        # Only the string label goes downstream. 0-d frame_index/episode_index\n"
    "        # are in some LeRobot norm_stats.json; Normalize would IndexError.\n"
    '        data.pop("frame_index", None)\n'
    '        data.pop("episode_index", None)\n'
    "        return data\n"
)
NORM_Q_OLD = (
    "    def _normalize_quantile(self, x, stats: NormStats):\n"
    "        assert stats.q01 is not None\n"
    "        assert stats.q99 is not None\n"
    "        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]\n"
    "        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0\n"
)
NORM_Q_NEW = (
    "    def _normalize_quantile(self, x, stats: NormStats):\n"
    "        assert stats.q01 is not None\n"
    "        assert stats.q99 is not None\n"
    "        x = np.asarray(x)\n"
    "        if x.ndim == 0:\n"
    "            return x\n"
    "        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]\n"
    "        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0\n"
)
NORM_Z_OLD = (
    "    def _normalize(self, x, stats: NormStats):\n"
    "        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]\n"
    "        return (x - mean) / (std + 1e-6)\n"
)
NORM_Z_NEW = (
    "    def _normalize(self, x, stats: NormStats):\n"
    "        x = np.asarray(x)\n"
    "        if x.ndim == 0:\n"
    "            return x\n"
    "        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]\n"
    "        return (x - mean) / (std + 1e-6)\n"
)
NORM_SKIP_MARK = "        if x.ndim == 0:\n            return x\n"


def _apply_loader_ep_part(src: str) -> str:
    """Attach equal episode quintiles (ep_part/1..5). Already complete → no-op."""
    if TRANSFORM_DS_LATE in src:
        src = src.replace(TRANSFORM_DS_LATE, TRANSFORM_DS_NEW, 1)
    if "def _pack_loss_cats(" not in src:
        raise SystemExit("!! ep_part 依赖 data_loader category pack")
    if "class AttachEpisodePart:" not in src:
        needle = "def _drop_non_numeric(tree):\n"
        if src.count(needle) == 1:
            src = src.replace(needle, EP_PART_HELPERS.lstrip("\n") + needle, 1)
        else:
            needle = "def _collate_fn(items):\n"
            _require_anchor(src, needle, "_collate_fn 插入 ep_part helpers")
            src = src.replace(needle, EP_PART_HELPERS.lstrip("\n") + needle, 1)
    elif OLD_ATTACH_TAIL in src:
        src = src.replace(OLD_ATTACH_TAIL, NEW_ATTACH_TAIL, 1)
    if "loss_cat_ep_part" not in src:
        if src.count(OLD_PACK_CATS) == 1:
            src = src.replace(OLD_PACK_CATS, NEW_PACK_CATS, 1)
        else:
            alt = OLD_PACK_CATS.replace(
                '    """Keep prompt/subtask through collate as uint8 so debug log can group FM by category."""\n',
                "",
            )
            if src.count(alt) == 1:
                src = src.replace(alt, NEW_PACK_CATS, 1)
            else:
                raise SystemExit("!! ep_part 找不到旧 _pack_loss_cats")
        _require_anchor(src, OLD_UNPACK_CATS, "_unpack_loss_cats 旧实现")
        src = src.replace(OLD_UNPACK_CATS, NEW_UNPACK_CATS, 1)
    if src.count(TRANSFORM_DS_OLD) == 1:
        src = src.replace(TRANSFORM_DS_OLD, TRANSFORM_DS_NEW, 1)
    if src.count(TRANSFORM_ITERABLE_OLD) == 1:
        src = src.replace(TRANSFORM_ITERABLE_OLD, TRANSFORM_ITERABLE_NEW, 1)
    return src


def _find_transforms(train_pytorch: str) -> pathlib.Path | None:
    p = pathlib.Path(train_pytorch).resolve()
    cand = p.parent.parent / "src/openpi/transforms.py"
    return cand if cand.is_file() else None


def _find_aloha_policy(train_pytorch: str) -> pathlib.Path | None:
    p = pathlib.Path(train_pytorch).resolve()
    cand = p.parent.parent / "src/openpi/policies/aloha_policy.py"
    return cand if cand.is_file() else None


ALOHA_KEEP_OLD = (
    '        if "prompt" in data:\n'
    '            inputs["prompt"] = data["prompt"]\n'
    '        if "subtask" in data:\n'
    '            inputs["subtask"] = data["subtask"]\n'
    "\n"
    "        return inputs\n"
)
ALOHA_KEEP_NEW = (
    '        if "prompt" in data:\n'
    '            inputs["prompt"] = data["prompt"]\n'
    '        if "subtask" in data:\n'
    '            inputs["subtask"] = data["subtask"]\n'
    '        if "ep_part" in data:\n'
    '            inputs["ep_part"] = data["ep_part"]\n'
    '        if "annotation" in data:\n'
    '            inputs["annotation"] = data["annotation"]\n'
    "\n"
    "        return inputs\n"
)


ALOHA_KEEP_PROMPT_ONLY = (
    '        if "prompt" in data:\n'
    '            inputs["prompt"] = data["prompt"]\n'
    "\n"
    "        return inputs\n"
)


def _apply_annotation_steps_aloha(src: str) -> str:
    if 'inputs["annotation_steps"]' in src:
        return src
    block = ""
    if 'inputs["annotation"]' not in src:
        block += (
            '        if "annotation" in data:\n'
            '            inputs["annotation"] = data["annotation"]\n'
        )
    block += (
        '        if "annotation_steps" in data:\n'
        '            inputs["annotation_steps"] = data["annotation_steps"]\n'
    )
    anchor = (
        '        if "task" in data:\n'
        '            inputs["task"] = data["task"]\n'
    )
    if src.count(anchor) == 1:
        return src.replace(anchor, anchor + block, 1)
    ep = (
        '        if "ep_part" in data:\n'
        '            inputs["ep_part"] = data["ep_part"]\n'
    )
    if src.count(ep) == 1:
        return src.replace(ep, ep + block, 1)
    return src


def _apply_task_loss_aloha(src: str) -> str:
    old = (
        '        if "ep_part" in data:\n'
        '            inputs["ep_part"] = data["ep_part"]\n'
    )
    new = (
        '        if "ep_part" in data:\n'
        '            inputs["ep_part"] = data["ep_part"]\n'
        '        if "task" in data:\n'
        '            inputs["task"] = data["task"]\n'
    )
    if 'inputs["task"]' in src or old not in src:
        return _apply_annotation_steps_aloha(src)
    if src.count(old) != 1:
        raise SystemExit(f"!! task 转发锚点不唯一（{src.count(old)}）")
    return _apply_annotation_steps_aloha(src.replace(old, new, 1))


def patched_aloha_source(src: str) -> str:
    if 'inputs["annotation"]' in src and 'inputs["ep_part"]' in src:
        return _apply_task_loss_aloha(src)
    if 'if "ep_part" in data:' in src and 'inputs["ep_part"]' in src and 'inputs["annotation"]' not in src:
        old = (
            '        if "ep_part" in data:\n'
            '            inputs["ep_part"] = data["ep_part"]\n'
        )
        new = (
            '        if "ep_part" in data:\n'
            '            inputs["ep_part"] = data["ep_part"]\n'
            '        if "annotation" in data:\n'
            '            inputs["annotation"] = data["annotation"]\n'
        )
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"!! annotation 转发锚点不唯一（{n}）")
        src = src.replace(old, new, 1)
        return _apply_task_loss_aloha(src)
    if src.count(ALOHA_KEEP_OLD) == 1:
        return _apply_task_loss_aloha(src.replace(ALOHA_KEEP_OLD, ALOHA_KEEP_NEW, 1))
    if src.count(ALOHA_KEEP_PROMPT_ONLY) == 1:
        return _apply_task_loss_aloha(src.replace(ALOHA_KEEP_PROMPT_ONLY, ALOHA_KEEP_NEW, 1))
    return _apply_task_loss_aloha(src)


def _apply_task_loss_loader(src: str) -> str:
    """Carry the task sentence through collate so train/valid loss can split on it."""
    if "def _pack_loss_cats(" not in src:
        return src
    src = src.replace("_LOSS_CAT_MAX = 96\n", "_LOSS_CAT_MAX = 512\n")
    if "loss_cat_task" in src:
        return src
    pack_old = '    parts = [_item_cat_str(it, "ep_part") for it in items]\n'
    pack_new = (
        '    tasks = [_item_cat_str(it, "task") for it in items]\n'
        "    if any(tasks):\n"
        '        packed["loss_cat_task"] = _encode_loss_cat_batch(tasks)\n'
        + pack_old
    )
    n = src.count(pack_old)
    if n != 1:
        raise SystemExit(f"!! task loss pack 锚点不唯一（{n}）")
    src = src.replace(pack_old, pack_new, 1)
    unpack_old = (
        '        if decoded_e:\n'
        '            cats["ep_part"] = decoded_e\n'
    )
    unpack_new = (
        '        if decoded_e:\n'
        '            cats["ep_part"] = decoded_e\n'
        '        decoded_t = _decode_loss_cat_batch(batch.get("loss_cat_task"))\n'
        "        if decoded_t:\n"
        '            cats["task"] = decoded_t\n'
    )
    n = src.count(unpack_old)
    if n != 1:
        raise SystemExit(f"!! task loss unpack 锚点不唯一（{n}）")
    return src.replace(unpack_old, unpack_new, 1)


def _apply_task_label(src: str) -> str:
    """Keep the episode task sentence past repack and tokenization."""
    for old, new in (
        (
            '("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation")',
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part", "annotation")',
        ),
        (
            '("prompt", "subtask", "episode_index", "frame_index", "ep_part")',
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part")',
        ),
    ):
        if old in src:
            src = src.replace(old, new)
    task_ret_old = (
        "        if (prompt := self.tasks.get(task_index)) is None:\n"
        '            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")\n'
        "\n"
        '        return {**data, "prompt": prompt}\n'
    )
    task_ret_new = (
        "        if (prompt := self.tasks.get(task_index)) is None:\n"
        '            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")\n'
        "\n"
        '        return {**data, "prompt": prompt, "task": prompt}\n'
    )
    if task_ret_old in src:
        src = src.replace(task_ret_old, task_ret_new, 1)
    tok_old = (
        "        if not isinstance(prompt, str):\n"
        "            prompt = prompt.item()\n"
        "\n"
        "        tokens, token_masks = self.tokenizer.tokenize(prompt, state)\n"
    )
    tok_new = (
        "        if not isinstance(prompt, str):\n"
        "            prompt = prompt.item()\n"
        '        if not str(data.get("task") or "").strip():\n'
        '            data["task"] = str(prompt)\n'
        "\n"
        "        tokens, token_masks = self.tokenizer.tokenize(prompt, state)\n"
    )
    if tok_old in src:
        src = src.replace(tok_old, tok_new, 1)
    return src


def _apply_annotation_keep(src: str) -> str:
    """Let annotation fields survive repack when the raw sample already has them."""
    pairs = (
        (
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part", "annotation")',
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part", "annotation", "annotation_steps")',
        ),
        (
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part")',
            '("prompt", "subtask", "task", "episode_index", "frame_index", "ep_part", "annotation", "annotation_steps")',
        ),
        (
            '("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation")',
            '("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation", "annotation_steps")',
        ),
    )
    for old, new in pairs:
        if old in src and "annotation_steps" not in src:
            src = src.replace(old, new)
    return src


def patched_transforms_source(src: str) -> str:
    keep_ep = '("prompt", "subtask", "episode_index", "frame_index", "ep_part")'
    keep_ann = '("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation")'
    if keep_ep in src and keep_ann not in src:
        src = src.replace(keep_ep, keep_ann)
    if "frame_index\", \"ep_part\"" not in src and '"frame_index", "ep_part"' not in src:
        if src.count(REPACK_KEEP_OLD) == 1:
            src = src.replace(REPACK_KEEP_OLD, REPACK_KEEP_NEW, 1)
        elif src.count(REPACK_BARE_OLD) == 1:
            src = src.replace(REPACK_BARE_OLD, REPACK_BARE_NEW, 1)
    if NORM_SKIP_MARK not in src:
        if src.count(NORM_Q_OLD) == 1:
            src = src.replace(NORM_Q_OLD, NORM_Q_NEW, 1)
        if src.count(NORM_Z_OLD) == 1:
            src = src.replace(NORM_Z_OLD, NORM_Z_NEW, 1)
    return _apply_annotation_keep(_apply_task_label(src))


OLD_GROUP_TAIL = '''        out[repo] = float(per.mean())
        names = None
        if isinstance(debug_cats, dict):
            names = debug_cats.get("subtask") or debug_cats.get("prompt")
        if not names:
            return out
        buckets = {}
        for i, name in enumerate(list(names)[: len(per)]):
            tag = _sanitize_loss_cat(name)
            if not tag:
                continue
            buckets.setdefault("subtask/" + tag, []).append(float(per[i]))
        for k, vs in buckets.items():
            out[k] = sum(vs) / len(vs)
'''

NEW_GROUP_TAIL = '''        out[repo] = float(per.mean())
        buckets = {}
        if isinstance(debug_cats, dict):
            names = debug_cats.get("subtask")
            if names:
                for i, name in enumerate(list(names)[: len(per)]):
                    tag = _sanitize_loss_cat(name)
                    if tag:
                        buckets.setdefault("subtask/" + tag, []).append(float(per[i]))
            steps = debug_cats.get("annotation_steps")
            if steps and isinstance(losses, torch.Tensor) and losses.ndim == 3:
                per_h = losses.detach().float().mean(dim=-1).cpu().numpy()
                for i, blob in enumerate(list(steps)[: len(per_h)]):
                    records = str(blob or "").split(chr(31))
                    width = int(per_h.shape[1])
                    for h, rec in enumerate(records[:width]):
                        for tag in _annotation_tags(rec):
                            buckets.setdefault("annotation/" + tag, []).append(float(per_h[i, h]))
            parts = debug_cats.get("ep_part")
            if parts:
                for i, part in enumerate(list(parts)[: len(per)]):
                    tag = str(part).strip()
                    if tag in ("1", "2", "3", "4", "5"):
                        buckets.setdefault("ep_part/" + tag, []).append(float(per[i]))
        for k, vs in buckets.items():
            out[k] = sum(vs) / len(vs)
'''


def _apply_ep_part_group(src: str) -> str:
    """detailed_loss/ep_part/1..5. Already present → no-op."""
    if 'buckets.setdefault("ep_part/"' in src or "buckets.setdefault('ep_part/'" in src:
        return src
    if "def _group_detailed_loss(" not in src:
        raise SystemExit("!! ep_part group 依赖 detailed_loss")
    _require_anchor(src, OLD_GROUP_TAIL, "_group_detailed_loss 旧分组")
    return src.replace(OLD_GROUP_TAIL, NEW_GROUP_TAIL, 1)


OLD_CAT_CALL = (
    "            cat_losses = _group_detailed_loss(\n"
    "                losses if isinstance(losses, torch.Tensor) else None,\n"
    '                getattr(loader, "_debug_loss_cats", None),\n'
    "                data_config,\n"
    "            )\n"
)
NEW_CAT_CALL = (
    "            cat_hists = {}\n"
    "            cat_losses = _group_detailed_loss(\n"
    "                losses if isinstance(losses, torch.Tensor) else None,\n"
    '                getattr(loader, "_debug_loss_cats", None),\n'
    "                data_config,\n"
    "                hists_out=cat_hists,\n"
    "            )\n"
)
OLD_INFO_CAT = (
    "                if cat_losses:\n"
    '                    info["cat_losses"] = cat_losses\n'
    "                infos.append(info)\n"
)
NEW_INFO_CAT = (
    "                if cat_losses:\n"
    '                    info["cat_losses"] = cat_losses\n'
    "                if cat_hists:\n"
    '                    info["cat_hists"] = cat_hists\n'
    "                infos.append(info)\n"
)
OLD_SCALARS_TAIL = (
    "    if cat_acc:\n"
    '        out["cat_losses"] = {k: round(sum(vs) / len(vs), 5) for k, vs in cat_acc.items()}\n'
    "    return out\n"
)
NEW_SCALARS_TAIL = (
    "    if cat_acc:\n"
    '        out["cat_losses"] = {k: round(sum(vs) / len(vs), 5) for k, vs in cat_acc.items()}\n'
    "    hist_acc = {}\n"
    "    for i in infos:\n"
    '        for k, h in (i.get("cat_hists") or {}).items():\n'
    "            if isinstance(h, dict):\n"
    "                hist_acc.setdefault(k, []).append(h)\n"
    "    if hist_acc:\n"
    "        try:\n"
    '            out["cat_hists"] = {k: _merge_hists(hs) for k, hs in hist_acc.items()}\n'
    "        except NameError:\n"
    "            pass\n"
    "    return out\n"
)


def _apply_cat_hists(src: str) -> str:
    """jsonl cat_hists: per-bucket FM histogram. Already complete → no-op."""
    if "hists_out=cat_hists" in src and 'out["cat_hists"]' in src and "def _hist_from_vals(" in src:
        return src
    if "def _group_detailed_loss(" not in src:
        raise SystemExit("!! cat_hists 依赖 detailed_loss")
    if "def _hist_from_vals(" not in src:
        hist_helpers = CAT_BLOCK[CAT_BLOCK.find("_LOSS_HIST_EDGES") : CAT_BLOCK.find("def _group_detailed_loss(")]
        _require_anchor(src, "def _group_detailed_loss(", "_group_detailed_loss 定义")
        src = src.replace("def _group_detailed_loss(", hist_helpers + "def _group_detailed_loss(", 1)
    old_fn = (
        "def _group_detailed_loss(losses, debug_cats, data_config) -> dict:\n"
    )
    new_fn_head = (
        "def _group_detailed_loss(losses, debug_cats, data_config, hists_out=None) -> dict:\n"
    )
    if old_fn in src and "hists_out=None" not in src.split("def _group_detailed_loss(")[1][:80]:
        src = src.replace(old_fn, new_fn_head, 1)
    # Fill hists from the same buckets. Replace the mean-only tail that has no hists_out write.
    old_tail = (
        "        for k, vs in buckets.items():\n"
        "            out[k] = sum(vs) / len(vs)\n"
        "    except Exception:\n"
        "        return {}\n"
        "    return out\n"
    )
    new_tail = (
        "        for k, vs in buckets.items():\n"
        "            if vs:\n"
        "                out[k] = sum(vs) / len(vs)\n"
        "        if hists_out is not None:\n"
        "            for k, vs in buckets.items():\n"
        "                if vs:\n"
        "                    hists_out[k] = _hist_from_vals(vs)\n"
        "    except Exception:\n"
        "        return {}\n"
        "    return out\n"
    )
    if "hists_out[k] = _hist_from_vals" not in src:
        if src.count(old_tail) == 1:
            src = src.replace(old_tail, new_tail, 1)
        else:
            old_tail2 = (
                "        for k, vs in buckets.items():\n"
                "            out[k] = sum(vs) / len(vs)\n"
            )
            new_tail2 = (
                "        for k, vs in buckets.items():\n"
                "            if vs:\n"
                "                out[k] = sum(vs) / len(vs)\n"
                "        if hists_out is not None:\n"
                "            for k, vs in buckets.items():\n"
                "                if vs:\n"
                "                    hists_out[k] = _hist_from_vals(vs)\n"
            )
            _require_anchor(src, old_tail2, "_group_detailed_loss 均值尾")
            src = src.replace(old_tail2, new_tail2, 1)
        # also put dataset samples into buckets if still using out[repo]=mean
        old_repo = (
            "        out[repo] = float(per.mean())\n"
            "        buckets = {}\n"
        )
        new_repo = (
            "        buckets = {repo: [float(x) for x in per]}\n"
        )
        if src.count(old_repo) == 1:
            src = src.replace(old_repo, new_repo, 1)
    if "hists_out=cat_hists" not in src:
        _require_anchor(src, OLD_CAT_CALL, "cat_losses = _group_detailed_loss")
        src = src.replace(OLD_CAT_CALL, NEW_CAT_CALL, 1)
    if 'info["cat_hists"]' not in src:
        _require_anchor(src, OLD_INFO_CAT, "info cat_losses")
        src = src.replace(OLD_INFO_CAT, NEW_INFO_CAT, 1)
    if 'out["cat_hists"]' not in src:
        _require_anchor(src, OLD_SCALARS_TAIL, "_debug_info_scalars cat_losses 尾")
        src = src.replace(OLD_SCALARS_TAIL, NEW_SCALARS_TAIL, 1)
    return src


OLD_PROBE_STATS = '''def _loss_probe_stats(mat) -> dict:
    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。"""
    real = mat[:, :_PROBE_REAL_DIM]
    pad = mat[:, _PROBE_REAL_DIM:]
    dim = real.mean(axis=0)
    return {
        "dim_real": [round(float(v), 5) for v in dim],
        "per_step": [round(float(v), 5) for v in mat.mean(axis=1)],
        "matrix": [[round(float(v), 5) for v in row] for row in mat],
        "real_mean": round(float(real.mean()), 5),
        "pad_mean": round(float(pad.mean()), 5),
        "worst_dim": int(dim.argmax()),
        "best_dim": int(dim.argmin()),
        "verdict": "cold-expert" if float(pad.mean()) > _PROBE_PAD_MEAN_COLD else "warm",
    }
'''

OLD_PROBE_WRITE = r'''def _write_loss_probe(checkpoint_dir: str, step, mat) -> None:
    """把 [H, D] 均值矩阵追加成一行 JSON。任何异常都只 warning —— 探针不许弄死训练。"""
    try:
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, "loss_probe.jsonl")
        rec = {"step": int(step)}
        rec.update(_loss_probe_stats(mat))
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        logging.info(
            "PROBE step=%s real=%.4f pad=%.4f worst=d%d(%.3f) best=d%d(%.3f) verdict=%s",
            step,
            rec["real_mean"],
            rec["pad_mean"],
            rec["worst_dim"],
            rec["dim_real"][rec["worst_dim"]],
            rec["best_dim"],
            rec["dim_real"][rec["best_dim"]],
            rec["verdict"],
        )
    except Exception as e:  # noqa: BLE001 - 探针失败不能影响训练
        logging.warning("loss probe 写入失败（忽略）：%s", e)
'''

OLD_PROBE_CALL = (
    "                    _write_loss_probe(config.checkpoint_dir, global_step, sum(probe_mats) / len(probe_mats))\n"
)
NEW_PROBE_CALL = (
    "                    _write_loss_probe(\n"
    "                        config.checkpoint_dir,\n"
    "                        global_step,\n"
    "                        sum(probe_mats) / len(probe_mats),\n"
    "                        extras=_debug_info_scalars(infos, elapsed, config.log_interval),\n"
    "                    )\n"
)


def _apply_jsonl_sync(src: str) -> str:
    """jsonl 写入与 TB 同源的标量。已有 extras 调用则原样返回。"""
    if "extras=_debug_info_scalars(" in src:
        return src
    if "_write_loss_probe" not in src:
        raise SystemExit("!! jsonl_sync 依赖 loss 探针，请先装探针")
    if "def _debug_info_scalars(" not in src:
        _require_anchor(src, OLD_PROBE_STATS, "_loss_probe_stats 旧实现")
        _require_anchor(src, OLD_PROBE_WRITE, "_write_loss_probe 旧实现")
        src = src.replace(OLD_PROBE_STATS, NEW_PROBE_STATS, 1)
        src = src.replace(OLD_PROBE_WRITE, NEW_PROBE_WRITE, 1)
    _require_anchor(src, OLD_PROBE_CALL, "jsonl 3 参数写入")
    return src.replace(OLD_PROBE_CALL, NEW_PROBE_CALL, 1)


def _apply_subtask_sidecar_only(src: str) -> str:
    """subtask/* 只在 sidecar 给出短句时记；不要把全局 task prompt 当成 class。"""
    old = 'names = debug_cats.get("subtask") or debug_cats.get("prompt")'
    new = 'names = debug_cats.get("subtask")'
    if old not in src:
        return src
    return src.replace(old, new)


def _apply_unpad(src: str) -> str:
    """前 16 维均值记成 unpad_loss，并画进 train_loss.png。已有则跳过。"""
    if "training/unpad_loss" in src and "unpad_losses=unpad_values" in src:
        return src
    reps = (
        (
            '        "real_mean": round(float(real.mean()), 5),\n        "pad_mean": round(float(pad.mean()), 5),\n        "group_joints":',
            '        "real_mean": round(float(real.mean()), 5),\n        "unpad_loss": round(float(real.mean()), 5),\n        "unpad_dims": int(real.shape[1]),\n        "pad_mean": round(float(pad.mean()), 5),\n        "group_joints":',
        ),
        (
            '"PROBE step=%s real=%.4f pad=%.4f worst=d%d(%.3f) best=d%d(%.3f) verdict=%s%s",\n            step,\n            rec["real_mean"],\n            rec["pad_mean"],',
            '"PROBE step=%s real=%.4f pad=%.4f unpad=%.4f dims=%d worst=d%d(%.3f) best=d%d(%.3f) verdict=%s%s",\n            step,\n            rec["real_mean"],\n            rec["pad_mean"],\n            rec["unpad_loss"],\n            rec["unpad_dims"],',
        ),
        (
            '        writer.add_scalar("training/real_mean", float(real.mean()), step)\n        if mat.shape[1] > 16:',
            '        writer.add_scalar("training/real_mean", float(real.mean()), step)\n        writer.add_scalar("training/unpad_loss", float(real.mean()), step)\n        writer.add_scalar("training/unpad_dims", float(real.shape[1]), step)\n        if mat.shape[1] > 16:',
        ),
    )
    for old, new in reps:
        n = src.count(old)
        if n == 1:
            src = src.replace(old, new, 1)
        elif n > 1:
            raise SystemExit(f"!! unpad 锚点不唯一（{n}）")
    loop_reps = (
        (
            "    loss_steps: list[int] = []\n    loss_values: list[float] = []\n",
            "    loss_steps: list[int] = []\n    loss_values: list[float] = []\n    unpad_values: list[float | None] = []\n",
        ),
        (
            "            loss_steps, loss_values = _train_log.load_train_loss_history(config.checkpoint_dir)\n",
            "            loss_steps, loss_values = _train_log.load_train_loss_history(config.checkpoint_dir)\n"
            "            unpad_values = _train_log.load_train_unpad_history(config.checkpoint_dir, len(loss_steps))\n",
        ),
        (
            "                probe_mats = [i[\"fm_probe\"] for i in infos if \"fm_probe\" in i]\n"
            "                if probe_mats:\n"
            "                    _write_loss_probe(\n"
            "                        config.checkpoint_dir,\n"
            "                        global_step,\n"
            "                        sum(probe_mats) / len(probe_mats),\n"
            "                        extras=_debug_info_scalars(infos, elapsed, config.log_interval),\n"
            "                    )\n"
            "                _write_tb_debug(\n"
            "                    checkpoint_dir=config.checkpoint_dir,\n"
            "                    step=global_step,\n"
            "                    infos=infos,\n"
            "                    elapsed=elapsed,\n"
            "                    log_interval=config.log_interval,\n"
            "                )\n"
            "                while loss_steps and loss_steps[-1] >= int(global_step):\n"
            "                    loss_steps.pop()\n"
            "                    loss_values.pop()\n"
            "                loss_steps.append(int(global_step))\n"
            "                loss_values.append(float(avg_loss))\n"
            "                _train_log.save_train_loss_plot(config.checkpoint_dir, loss_steps, loss_values)\n",
            "                unpad_now = None\n"
            "                probe_mats = [i[\"fm_probe\"] for i in infos if \"fm_probe\" in i]\n"
            "                probe_mat = None\n"
            "                if probe_mats:\n"
            "                    probe_mat = sum(probe_mats) / len(probe_mats)\n"
            "                    real_n = min(16, int(probe_mat.shape[1]))\n"
            "                    unpad_now = float(probe_mat[:, :real_n].mean())\n"
            "                    _write_loss_probe(\n"
            "                        config.checkpoint_dir,\n"
            "                        global_step,\n"
            "                        probe_mat,\n"
            "                        extras=_debug_info_scalars(infos, elapsed, config.log_interval),\n"
            "                    )\n"
            "                _write_tb_debug(\n"
            "                    checkpoint_dir=config.checkpoint_dir,\n"
            "                    step=global_step,\n"
            "                    infos=infos,\n"
            "                    elapsed=elapsed,\n"
            "                    log_interval=config.log_interval,\n"
            "                )\n"
            "                while len(unpad_values) < len(loss_steps):\n"
            "                    unpad_values.append(None)\n"
            "                while len(unpad_values) > len(loss_steps):\n"
            "                    unpad_values.pop()\n"
            "                while loss_steps and loss_steps[-1] >= int(global_step):\n"
            "                    loss_steps.pop()\n"
            "                    loss_values.pop()\n"
            "                    unpad_values.pop()\n"
            "                loss_steps.append(int(global_step))\n"
            "                loss_values.append(float(avg_loss))\n"
            "                unpad_values.append(None if unpad_now is None else float(unpad_now))\n"
            "                _train_log.save_train_loss_plot(\n"
            "                    config.checkpoint_dir, loss_steps, loss_values, unpad_losses=unpad_values\n"
            "                )\n",
        ),
        (
            "            _train_log.save_train_loss_plot(config.checkpoint_dir, loss_steps, loss_values)\n",
            "            _train_log.save_train_loss_plot(\n"
            "                config.checkpoint_dir, loss_steps, loss_values, unpad_losses=unpad_values\n"
            "            )\n",
        ),
    )
    for old, new in loop_reps:
        n = src.count(old)
        if n == 1:
            src = src.replace(old, new, 1)
        elif n > 1:
            raise SystemExit(f"!! unpad 训练循环锚点不唯一（{n}）")
    return src


ANN_TFS_OLD = (
    "    tfs = [*data_config.repack_transforms.inputs]\n"
    "    lengths = _load_episode_lengths(data_config.repo_id)\n"
    "    if lengths:\n"
    "        tfs.append(AttachEpisodePart(lengths))\n"
)
ANN_TFS_NEW = (
    "    tfs = [*data_config.repack_transforms.inputs]\n"
    "    ann = _load_annotation_segments(getattr(data_config, \"repo_id\", None))\n"
    "    if ann:\n"
    "        logging.info(\n"
    "            \"annotation loss groups: %s episodes from meta/subtask_segments.jsonl\",\n"
    "            len(ann),\n"
    "        )\n"
    "        tfs.append(AttachAnnotationSegments(ann, action_horizon))\n"
    "    lengths = _load_episode_lengths(data_config.repo_id)\n"
    "    if lengths:\n"
    "        tfs.append(AttachEpisodePart(lengths))\n"
)
ANN_PACK_OLD = (
    "    parts = [_item_cat_str(it, \"ep_part\") for it in items]\n"
    "    if any(parts):\n"
    "        packed[\"loss_cat_ep_part\"] = _encode_loss_cat_batch(parts)\n"
    "    return packed\n"
)
ANN_PACK_NEW = (
    "    parts = [_item_cat_str(it, \"ep_part\") for it in items]\n"
    "    if any(parts):\n"
    "        packed[\"loss_cat_ep_part\"] = _encode_loss_cat_batch(parts)\n"
    "    anns = [_item_cat_str(it, \"annotation\") for it in items]\n"
    "    if any(anns):\n"
    "        packed[\"loss_cat_annotation\"] = _encode_loss_cat_batch(anns)\n"
    "    return packed\n"
)
ANN_UNPACK_OLD = (
    "        decoded_e = _decode_loss_cat_batch(batch.get(\"loss_cat_ep_part\"))\n"
    "        if decoded_e:\n"
    "            cats[\"ep_part\"] = decoded_e\n"
    "    return cats\n"
)
ANN_UNPACK_NEW = (
    "        decoded_e = _decode_loss_cat_batch(batch.get(\"loss_cat_ep_part\"))\n"
    "        if decoded_e:\n"
    "            cats[\"ep_part\"] = decoded_e\n"
    "        decoded_a = _decode_loss_cat_batch(batch.get(\"loss_cat_annotation\"))\n"
    "        if decoded_a:\n"
    "            cats[\"annotation\"] = decoded_a\n"
    "    return cats\n"
)
ANN_GROUP_OLD = (
    '                        buckets.setdefault("subtask/" + tag, []).append(float(per[i]))\n'
    '            parts = debug_cats.get("ep_part")\n'
)
ANN_GROUP_NEW = (
    '                        buckets.setdefault("subtask/" + tag, []).append(float(per[i]))\n'
    '            steps = debug_cats.get("annotation_steps")\n'
    "            if steps and isinstance(losses, torch.Tensor) and losses.ndim == 3:\n"
    "                per_h = losses.detach().float().mean(dim=-1).cpu().numpy()\n"
    "                for i, blob in enumerate(list(steps)[: len(per_h)]):\n"
    '                    records = str(blob or "").split(chr(31))\n'
    "                    width = int(per_h.shape[1])\n"
    "                    for h, rec in enumerate(records[:width]):\n"
    "                        for tag in _annotation_tags(rec):\n"
    '                            buckets.setdefault("annotation/" + tag, []).append(float(per_h[i, h]))\n'
    '            parts = debug_cats.get("ep_part")\n'
)


def _annotation_helper_source() -> str:
    start = EP_PART_HELPERS.find("# BEGIN_ANNOTATION_LOSS\n")
    end = EP_PART_HELPERS.find("# END_ANNOTATION_LOSS\n")
    if start < 0 or end < 0 or end <= start:
        raise SystemExit("!! EP_PART_HELPERS 里没有 annotation 片段")
    return EP_PART_HELPERS[start:end]


def _splice_function(src: str, name: str, old: str, new: str, label: str) -> str:
    start = src.find(f"def {name}")
    if start < 0:
        raise SystemExit(f"!! 没有 {name}")
    end = src.find("\ndef ", start + 1)
    if end < 0:
        end = len(src)
    body = src[start:end]
    n = body.count(old)
    if n != 1:
        raise SystemExit(f"!! {label} 锚点不唯一（{n}）")
    return src[:start] + body.replace(old, new, 1) + src[end:]


def _apply_annotation_loader(src: str) -> str:
    """Carry every action-step annotation through collate. Already wired → no-op."""
    if "class AttachAnnotationSegments:" not in src:
        if "class AttachEpisodePart:" not in src:
            raise SystemExit("!! annotation 依赖 AttachEpisodePart")
        src = src.replace("class AttachEpisodePart:\n", _annotation_helper_source() + "class AttachEpisodePart:\n", 1)
    if "loss_cat_annotation_steps" not in src and "def _pack_loss_cats(" in src:
        src = _splice_function(
            src,
            "_pack_loss_cats(",
            "    return packed\n",
            "    steps = [_item_cat_str(it, \"annotation_steps\") for it in items]\n"
            "    if any(steps):\n"
            "        packed[\"loss_cat_annotation_steps\"] = _encode_loss_cat_batch(steps, max_len=16384)\n"
            "    return packed\n",
            "annotation pack",
        )
        src = _splice_function(
            src,
            "_unpack_loss_cats(",
            "    return cats\n",
            "        decoded_s = _decode_loss_cat_batch(batch.get(\"loss_cat_annotation_steps\"))\n"
            "        if decoded_s:\n"
            "            cats[\"annotation_steps\"] = decoded_s\n"
            "    return cats\n",
            "annotation unpack",
        )
    if "AttachAnnotationSegments(" not in src:
        n = src.count(ANN_TFS_OLD)
        if n not in (1, 2):
            raise SystemExit(f"!! annotation 采样插入点数量异常（{n}）")
        src = src.replace(ANN_TFS_OLD, ANN_TFS_NEW)
    elif "AttachAnnotationSegments(ann, action_horizon)" not in src:
        src = src.replace("AttachAnnotationSegments(ann)", "AttachAnnotationSegments(ann, action_horizon)")
    sig_old = (
        "def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, "
        "*, skip_norm_stats: bool = False) -> Dataset:"
    )
    sig_new = (
        "def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, "
        "*, skip_norm_stats: bool = False, action_horizon: int = 0) -> Dataset:"
    )
    if sig_old in src:
        src = src.replace(sig_old, sig_new, 1)
    iter_old = "    is_batched: bool = False,\n) -> IterableDataset:"
    iter_new = "    is_batched: bool = False,\n    action_horizon: int = 0,\n) -> IterableDataset:"
    if iter_old in src and "action_horizon: int = 0,\n) -> IterableDataset:" not in src:
        src = src.replace(iter_old, iter_new, 1)
    call_old = "dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)\n"
    call_new = (
        "dataset = transform_dataset(\n"
        "        dataset, data_config, skip_norm_stats=skip_norm_stats, action_horizon=action_horizon\n"
        "    )\n"
    )
    if call_old in src:
        src = src.replace(call_old, call_new, 1)
    return src


_ANN_HELPER = '''def _annotation_tags(raw) -> list:
    """Several labels can sit on one frame. Keep each; do not drop long text."""
    out = []
    for piece in str(raw or "").split("|"):
        tag = " ".join(piece.split()).lower()[:120]
        if tag and tag not in out:
            out.append(tag)
    return out


def _mean_annotation_losses(infos) -> dict:
    """Mean of per-batch annotation losses over the log interval."""
    acc = {}
    for info in infos or []:
        for key, value in (info.get("cat_losses") or {}).items():
            if isinstance(key, str) and key.startswith("annotation/"):
                acc.setdefault(key[len("annotation/") :], []).append(float(value))
    return {key: sum(vals) / len(vals) for key, vals in acc.items() if vals}


'''


def _ensure_ann_helpers(src: str) -> str:
    if "def _annotation_tags(" in src:
        return src
    anchor = "def _mean_task_losses(" if "def _mean_task_losses(" in src else "def _group_detailed_loss("
    if anchor not in src:
        raise SystemExit("!! annotation loss 需要 detailed_loss")
    return src.replace(anchor, _ANN_HELPER + anchor, 1)


def _apply_annotation_group(src: str) -> str:
    """Per-step detailed_loss/annotation/{tag}. Already present → no-op."""
    if "def _group_detailed_loss(" not in src:
        raise SystemExit("!! annotation group 依赖 detailed_loss")
    src = _ensure_ann_helpers(src)
    if 'debug_cats.get("annotation_steps")' in src:
        return src
    n = src.count(ANN_GROUP_OLD)
    if n != 1:
        raise SystemExit(f"!! annotation group 锚点不唯一（{n}）")
    return src.replace(ANN_GROUP_OLD, ANN_GROUP_NEW, 1)


_TASK_GROUP_OLD = (
    '                    if tag in ("1", "2", "3", "4", "5"):\n'
    '                        buckets.setdefault("ep_part/" + tag, []).append(float(per[i]))\n'
    "        for k, vs in buckets.items():\n"
    "            if vs:\n"
    "                out[k] = sum(vs) / len(vs)\n"
)
_TASK_GROUP_NEW = (
    '                    if tag in ("1", "2", "3", "4", "5"):\n'
    '                        buckets.setdefault("ep_part/" + tag, []).append(float(per[i]))\n'
    '            tasks = debug_cats.get("task")\n'
    "            if tasks:\n"
    "                per_task = losses.detach().float().mean(dim=tuple(range(1, losses.ndim))).cpu().numpy()\n"
    "                for i, name in enumerate(list(tasks)[: len(per_task)]):\n"
    '                    tag = " ".join(str(name or "").split())[:240]\n'
    "                    if tag:\n"
    '                        buckets.setdefault("task/" + tag, []).append(float(per_task[i]))\n'
    "        for k, vs in buckets.items():\n"
    "            if vs:\n"
    "                out[k] = sum(vs) / len(vs)\n"
)
_TASK_HELPER = '''
def _mean_task_losses(infos) -> dict:
    """Mean of per-batch task losses over the log interval. Key is the task sentence."""
    acc = {}
    for info in infos or []:
        for key, value in (info.get("cat_losses") or {}).items():
            if isinstance(key, str) and key.startswith("task/"):
                acc.setdefault(key[5:], []).append(float(value))
    return {key: sum(vals) / len(vals) for key, vals in acc.items() if vals}


'''
_VALID_FN_NEW = '''def _run_valid_loss(model, val_loader, device, use_ddp, is_main, step, steps_per_epoch, checkpoint_dir) -> float | None:
    """One finite pass over the held-out loader. Every rank must enter together."""
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    task_sum = {}
    task_n = {}
    ann_sum = {}
    ann_n = {}
    grip_sum = {}
    grip_n = {}
    try:
        with torch.no_grad():
            for observation, actions in val_loader:
                observation = jax.tree.map(lambda x: x.to(device), observation)
                actions = actions.to(device=device, dtype=torch.float32)
                losses = model(observation, actions)
                if isinstance(losses, list | tuple):
                    losses = torch.stack(losses)
                elif not isinstance(losses, torch.Tensor):
                    losses = torch.tensor(losses, device=device, dtype=torch.float32)
                loss = losses.mean()
                bs = int(actions.shape[0])
                total += float(loss.detach()) * bs
                count += bs
                names = []
                cats = getattr(val_loader, "_debug_loss_cats", None)
                if isinstance(cats, dict):
                    names = list(cats.get("task") or [])
                if isinstance(losses, torch.Tensor) and losses.ndim >= 2 and names:
                    per = losses.detach().float().mean(dim=tuple(range(1, losses.ndim)))
                    n_named = min(int(per.shape[0]), len(names))
                    for i in range(n_named):
                        tag = " ".join(str(names[i] or "").split())[:240]
                        if not tag:
                            continue
                        task_sum[tag] = task_sum.get(tag, 0.0) + float(per[i])
                        task_n[tag] = task_n.get(tag, 0) + 1
                blobs = []
                if isinstance(cats, dict):
                    blobs = list(cats.get("annotation_steps") or [])
                if isinstance(losses, torch.Tensor) and losses.ndim == 3 and blobs:
                    per_h = losses.detach().float().mean(dim=-1)
                    n_ann = min(int(per_h.shape[0]), len(blobs))
                    width = int(per_h.shape[1])
                    for i in range(n_ann):
                        records = str(blobs[i] or "").split(chr(31))
                        for h, rec in enumerate(records[:width]):
                            for tag in _annotation_tags(rec):
                                ann_sum[tag] = ann_sum.get(tag, 0.0) + float(per_h[i, h])
                                ann_n[tag] = ann_n.get(tag, 0) + 1
                if isinstance(losses, torch.Tensor) and losses.ndim >= 2 and int(losses.shape[-1]) > 0:
                    n_real = _probe_n_real(int(losses.shape[-1]))
                    gnames = _probe_names(n_real)
                    reduced = losses.detach().float()
                    if reduced.ndim > 2:
                        reduced = reduced.mean(dim=tuple(range(1, reduced.ndim - 1)))
                    if reduced.ndim == 1:
                        reduced = reduced.unsqueeze(0)
                    n_named = min(int(reduced.shape[-1]), len(gnames), n_real)
                    for i, gname in enumerate(gnames[:n_named]):
                        if "grip" not in gname.lower():
                            continue
                        grip_sum[gname] = grip_sum.get(gname, 0.0) + float(reduced[:, i].sum())
                        grip_n[gname] = grip_n.get(gname, 0) + int(reduced.shape[0])
    finally:
        if was_training:
            model.train()
    payload = {
        "total": total,
        "count": count,
        "task_sum": task_sum,
        "task_n": task_n,
        "ann_sum": ann_sum,
        "ann_n": ann_n,
        "grip_sum": grip_sum,
        "grip_n": grip_n,
    }
    if use_ddp and dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    total = 0.0
    count = 0
    sums = {}
    ns = {}
    ann_sums = {}
    ann_ns = {}
    grip_sums = {}
    grip_ns = {}
    for item in gathered:
        total += float(item["total"])
        count += int(item["count"])
        for key, value in (item.get("task_sum") or {}).items():
            sums[key] = sums.get(key, 0.0) + float(value)
        for key, value in (item.get("task_n") or {}).items():
            ns[key] = ns.get(key, 0) + int(value)
        for key, value in (item.get("ann_sum") or {}).items():
            ann_sums[key] = ann_sums.get(key, 0.0) + float(value)
        for key, value in (item.get("ann_n") or {}).items():
            ann_ns[key] = ann_ns.get(key, 0) + int(value)
        for key, value in (item.get("grip_sum") or {}).items():
            grip_sums[key] = grip_sums.get(key, 0.0) + float(value)
        for key, value in (item.get("grip_n") or {}).items():
            grip_ns[key] = grip_ns.get(key, 0) + int(value)
    if count <= 0:
        if is_main:
            logging.warning("step=%s valid_loss skipped: empty val loader", step)
        return None
    vloss = total / count
    if not is_main:
        return vloss
    task_loss = {key: sums[key] / ns[key] for key in ns if ns[key] > 0}
    annotation_loss = {key: ann_sums[key] / ann_ns[key] for key in ann_ns if ann_ns[key] > 0}
    gripper_loss = {key: grip_sums[key] / grip_ns[key] for key in grip_ns if grip_ns[key] > 0}
    epoch = (step / steps_per_epoch) if steps_per_epoch else None
    logging.info(
        "step=%s valid_loss=%.4f epoch=%s task_loss=%s annotation_loss=%s gripper_loss=%s",
        step,
        vloss,
        f"{epoch:.0f}" if epoch is not None else "?",
        json.dumps({k: round(v, 4) for k, v in sorted(task_loss.items())}, ensure_ascii=False),
        json.dumps({k: round(v, 4) for k, v in sorted(annotation_loss.items())}, ensure_ascii=False),
        json.dumps({k: round(v, 4) for k, v in sorted(gripper_loss.items())}, ensure_ascii=False),
    )
    path = os.path.join(str(checkpoint_dir), "valid_loss.jsonl")
    record = {
        "step": int(step),
        "epoch": epoch,
        "valid_loss": vloss,
        "task_loss": {k: round(v, 6) for k, v in sorted(task_loss.items())},
        "annotation_loss": {k: round(v, 6) for k, v in sorted(annotation_loss.items())},
        "gripper_loss": {k: round(v, 6) for k, v in sorted(gripper_loss.items())},
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
    writer = _get_tb_writer(checkpoint_dir)
    if writer is not None:
        writer.add_scalar("validation/action_loss", vloss, int(step))
        for key, value in task_loss.items():
            writer.add_scalar("validation/task_loss/" + key, value, int(step))
        for key, value in annotation_loss.items():
            writer.add_scalar("validation/annotation_loss/" + key, value, int(step))
        for key, value in gripper_loss.items():
            writer.add_scalar("validation/gripper_loss/" + key, value, int(step))
    return vloss


'''
_TRAIN_LOG_OLD = (
    "                logging.info(\n"
    '                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"\n'
    "                    if avg_grad_norm is not None\n"
    '                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"\n'
    "                )\n"
)
_TRAIN_LOG_NEW = (
    "                _task_bits = _mean_task_losses(infos)\n"
    "                _task_suffix = (\n"
    '                    " task_loss="\n'
    "                    + json.dumps(\n"
    "                        {k: round(v, 4) for k, v in sorted(_task_bits.items())},\n"
    "                        ensure_ascii=False,\n"
    "                    )\n"
    "                    if _task_bits\n"
    '                    else ""\n'
    "                )\n"
    "                logging.info(\n"
    "                    (\n"
    '                        f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"\n'
    "                        if avg_grad_norm is not None\n"
    '                        else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"\n'
    "                    )\n"
    "                    + _task_suffix\n"
    "                )\n"
)


def _apply_task_loss_train(src: str) -> str:
    """Record per-task FM loss next to train loss and, when present, valid loss."""
    if "def _group_detailed_loss(" in src and 'buckets.setdefault("task/"' not in src:
        n = src.count(_TASK_GROUP_OLD)
        if n != 1:
            raise SystemExit(f"!! task loss 分组锚点不唯一（{n}）")
        src = src.replace(_TASK_GROUP_OLD, _TASK_GROUP_NEW, 1)
    if "def _mean_task_losses(" not in src and "def _group_detailed_loss(" in src:
        src = src.replace("def _group_detailed_loss(", _TASK_HELPER + "def _group_detailed_loss(", 1)
    if "def _run_valid_loss(" in src:
        start = src.find("def _run_valid_loss(")
        end = src.find("\ndef train_loop(", start)
        if end < 0:
            raise SystemExit("!! valid loss 后面没有 train_loop")
        body = src[start:end]
        if "gripper_loss" not in body:
            src = src[:start] + _VALID_FN_NEW + src[end:]
    if src.count(_TRAIN_LOG_OLD) == 1:
        src = src.replace(_TRAIN_LOG_OLD, _TRAIN_LOG_NEW, 1)
    return src


_ANN_LOG_OLD = (
    "                logging.info(\n"
    "                    (\n"
    '                        f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"\n'
    "                        if avg_grad_norm is not None\n"
    '                        else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"\n'
    "                    )\n"
    "                    + _task_suffix\n"
    "                )\n"
)
_ANN_LOG_NEW = (
    "                _ann_bits = _mean_annotation_losses(infos)\n"
    "                _ann_suffix = (\n"
    '                    " annotation_loss="\n'
    "                    + json.dumps(\n"
    "                        {k: round(v, 4) for k, v in sorted(_ann_bits.items())},\n"
    "                        ensure_ascii=False,\n"
    "                    )\n"
    "                    if _ann_bits\n"
    '                    else ""\n'
    "                )\n"
    "                logging.info(\n"
    "                    (\n"
    '                        f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"\n'
    "                        if avg_grad_norm is not None\n"
    '                        else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"\n'
    "                    )\n"
    "                    + _task_suffix\n"
    "                    + _ann_suffix\n"
    "                )\n"
)


def _apply_annotation_loss_record(src: str) -> str:
    """Train log, valid jsonl, and per-step buckets all keep every annotation."""
    if "def _group_detailed_loss(" not in src:
        return src
    src = _ensure_ann_helpers(src)
    if "def _run_valid_loss(" in src:
        start = src.find("def _run_valid_loss(")
        end = src.find("\ndef train_loop(", start)
        if end < 0:
            raise SystemExit("!! valid loss 后面没有 train_loop")
        if "annotation_loss" not in src[start:end]:
            src = src[:start] + _VALID_FN_NEW + src[end:]
    if "_ann_suffix" not in src and src.count(_ANN_LOG_OLD) == 1:
        src = src.replace(_ANN_LOG_OLD, _ANN_LOG_NEW, 1)
    return src



_CKPT_SAVE_TOTAL_LIMIT = 5
_VALID_EARLY_STOP_PATIENCE = 5

_VALID_TAIL_OLD = '    if not is_main:\n        return\n    total = 0.0\n    count = 0\n    sums = {}\n    ns = {}\n    ann_sums = {}\n    ann_ns = {}\n    for item in gathered:\n        total += float(item["total"])\n        count += int(item["count"])\n        for key, value in (item.get("task_sum") or {}).items():\n            sums[key] = sums.get(key, 0.0) + float(value)\n        for key, value in (item.get("task_n") or {}).items():\n            ns[key] = ns.get(key, 0) + int(value)\n        for key, value in (item.get("ann_sum") or {}).items():\n            ann_sums[key] = ann_sums.get(key, 0.0) + float(value)\n        for key, value in (item.get("ann_n") or {}).items():\n            ann_ns[key] = ann_ns.get(key, 0) + int(value)\n    if count <= 0:\n        logging.warning("step=%s valid_loss skipped: empty val loader", step)\n        return\n    vloss = total / count\n    task_loss = {key: sums[key] / ns[key] for key in ns if ns[key] > 0}\n    annotation_loss = {key: ann_sums[key] / ann_ns[key] for key in ann_ns if ann_ns[key] > 0}\n    epoch = (step / steps_per_epoch) if steps_per_epoch else None\n    logging.info(\n        "step=%s valid_loss=%.4f epoch=%s task_loss=%s annotation_loss=%s",\n        step,\n        vloss,\n        f"{epoch:.0f}" if epoch is not None else "?",\n        json.dumps({k: round(v, 4) for k, v in sorted(task_loss.items())}, ensure_ascii=False),\n        json.dumps({k: round(v, 4) for k, v in sorted(annotation_loss.items())}, ensure_ascii=False),\n    )\n    path = os.path.join(str(checkpoint_dir), "valid_loss.jsonl")\n    record = {\n        "step": int(step),\n        "epoch": epoch,\n        "valid_loss": vloss,\n        "task_loss": {k: round(v, 6) for k, v in sorted(task_loss.items())},\n        "annotation_loss": {k: round(v, 6) for k, v in sorted(annotation_loss.items())},\n    }\n    with open(path, "a", encoding="utf-8") as handle:\n        handle.write(json.dumps(record, ensure_ascii=False) + "\\n")\n    writer = _get_tb_writer(checkpoint_dir)\n    if writer is not None:\n        writer.add_scalar("validation/action_loss", vloss, int(step))\n        for key, value in task_loss.items():\n            writer.add_scalar("validation/task_loss/" + key, value, int(step))\n        for key, value in annotation_loss.items():\n            writer.add_scalar("validation/annotation_loss/" + key, value, int(step))\n'
_VALID_TAIL_NEW = '    total = 0.0\n    count = 0\n    sums = {}\n    ns = {}\n    ann_sums = {}\n    ann_ns = {}\n    grip_sums = {}\n    grip_ns = {}\n    for item in gathered:\n        total += float(item["total"])\n        count += int(item["count"])\n        for key, value in (item.get("task_sum") or {}).items():\n            sums[key] = sums.get(key, 0.0) + float(value)\n        for key, value in (item.get("task_n") or {}).items():\n            ns[key] = ns.get(key, 0) + int(value)\n        for key, value in (item.get("ann_sum") or {}).items():\n            ann_sums[key] = ann_sums.get(key, 0.0) + float(value)\n        for key, value in (item.get("ann_n") or {}).items():\n            ann_ns[key] = ann_ns.get(key, 0) + int(value)\n        for key, value in (item.get("grip_sum") or {}).items():\n            grip_sums[key] = grip_sums.get(key, 0.0) + float(value)\n        for key, value in (item.get("grip_n") or {}).items():\n            grip_ns[key] = grip_ns.get(key, 0) + int(value)\n    if count <= 0:\n        if is_main:\n            logging.warning("step=%s valid_loss skipped: empty val loader", step)\n        return None\n    vloss = total / count\n    if not is_main:\n        return vloss\n    task_loss = {key: sums[key] / ns[key] for key in ns if ns[key] > 0}\n    annotation_loss = {key: ann_sums[key] / ann_ns[key] for key in ann_ns if ann_ns[key] > 0}\n    gripper_loss = {key: grip_sums[key] / grip_ns[key] for key in grip_ns if grip_ns[key] > 0}\n    epoch = (step / steps_per_epoch) if steps_per_epoch else None\n    logging.info(\n        "step=%s valid_loss=%.4f epoch=%s task_loss=%s annotation_loss=%s gripper_loss=%s",\n        step,\n        vloss,\n        f"{epoch:.0f}" if epoch is not None else "?",\n        json.dumps({k: round(v, 4) for k, v in sorted(task_loss.items())}, ensure_ascii=False),\n        json.dumps({k: round(v, 4) for k, v in sorted(annotation_loss.items())}, ensure_ascii=False),\n        json.dumps({k: round(v, 4) for k, v in sorted(gripper_loss.items())}, ensure_ascii=False),\n    )\n    path = os.path.join(str(checkpoint_dir), "valid_loss.jsonl")\n    record = {\n        "step": int(step),\n        "epoch": epoch,\n        "valid_loss": vloss,\n        "task_loss": {k: round(v, 6) for k, v in sorted(task_loss.items())},\n        "annotation_loss": {k: round(v, 6) for k, v in sorted(annotation_loss.items())},\n        "gripper_loss": {k: round(v, 6) for k, v in sorted(gripper_loss.items())},\n    }\n    with open(path, "a", encoding="utf-8") as handle:\n        handle.write(json.dumps(record, ensure_ascii=False) + "\\n")\n    writer = _get_tb_writer(checkpoint_dir)\n    if writer is not None:\n        writer.add_scalar("validation/action_loss", vloss, int(step))\n        for key, value in task_loss.items():\n            writer.add_scalar("validation/task_loss/" + key, value, int(step))\n        for key, value in annotation_loss.items():\n            writer.add_scalar("validation/annotation_loss/" + key, value, int(step))\n        for key, value in gripper_loss.items():\n            writer.add_scalar("validation/gripper_loss/" + key, value, int(step))\n    return vloss'
_VALID_CALL_OLD = '            global_step += 1\n            if (\n                val_loader is not None\n                and steps_per_epoch\n                and global_step % int(steps_per_epoch) == 0\n            ):\n                _run_valid_loss(\n                    model,\n                    val_loader,\n                    device,\n                    use_ddp,\n                    is_main,\n                    global_step,\n                    steps_per_epoch,\n                    config.checkpoint_dir,\n                )\n            # Save checkpoint using the new mechanism\n            save_checkpoint(model, optim, global_step, config, is_main, data_config)\n\n'
_PLAIN_STEP_OLD = '            global_step += 1\n            # Save checkpoint using the new mechanism\n            save_checkpoint(model, optim, global_step, config, is_main, data_config)\n\n'
_VALID_STEP_NEW = '            global_step += 1\n            _stop_now = False\n            if (\n                val_loader is not None\n                and steps_per_epoch\n                and global_step % int(steps_per_epoch) == 0\n            ):\n                _vloss = _run_valid_loss(\n                    model,\n                    val_loader,\n                    device,\n                    use_ddp,\n                    is_main,\n                    global_step,\n                    steps_per_epoch,\n                    config.checkpoint_dir,\n                )\n                _train_ready_now = _train_ready(_valid_stop, global_step, steps_per_epoch)\n                if _vloss is not None and _observe_valid_loss(\n                    _valid_stop, global_step, _vloss, train_ready=_train_ready_now\n                ):\n                    if is_main:\n                        logging.info(\n                            "EARLY_STOP step=%s hold_valid=%.6f hold_step=%s rises=%s",\n                            global_step,\n                            _valid_stop["best"],\n                            _valid_stop["best_step"],\n                            [round(v, 6) for v in _valid_stop["later"]],\n                        )\n                    _stop_now = True\n                if use_ddp and dist.is_initialized():\n                    _backend = dist.get_backend()\n                    _flag_device = torch.device("cpu") if _backend == "gloo" else device\n                    _flag = torch.zeros(1, dtype=torch.int32, device=_flag_device)\n                    if _stop_now:\n                        _flag.fill_(1)\n                    dist.broadcast(_flag, src=0)\n                    _stop_now = bool(int(_flag.item()))\n            # Save checkpoint using the new mechanism\n            if _stop_now and is_main:\n                _archive_best_checkpoint(\n                    config.checkpoint_dir, _valid_stop.get("best_step"), config.num_train_steps\n                )\n            save_checkpoint(model, optim, global_step, config, is_main, data_config)\n            if _stop_now and is_main:\n                _archive_best_checkpoint(\n                    config.checkpoint_dir, _valid_stop.get("best_step"), config.num_train_steps\n                )\n            if _stop_now:\n                if use_ddp and dist.is_initialized():\n                    dist.barrier()\n                stop_training = True\n                break\n\n'
_VAL_LOADER_BLOCK = '    val_loader = None\n    val_ratio = float(getattr(data_config, "val_ratio", 0.0) or 0.0)\n    if val_ratio > 0:\n        val_seed = int(getattr(data_config, "val_seed", 42))\n        train_ids, val_ids = _data.load_episode_split(data_config.repo_id, val_ratio, val_seed)\n        n_val_batches = _data.epoch_batches_for_split(config, "val", world_size)\n        if is_main:\n            logging.info(\n                "VALID split val_ratio=%s seed=%s train_episodes=%s val_episodes=%s (%.2f:1) "\n                "eval_every_epoch batches/rank=%s",\n                val_ratio,\n                val_seed,\n                len(train_ids),\n                len(val_ids),\n                len(train_ids) / len(val_ids),\n                n_val_batches,\n            )\n        val_loader = _data.create_data_loader(\n            config,\n            framework="pytorch",\n            shuffle=False,\n            num_batches=n_val_batches,\n            split="val",\n            num_workers=2,\n        )\n'
_EARLY_STOP_HELPERS = '_CKPT_SAVE_TOTAL_LIMIT = 5\n_VALID_EARLY_STOP_PATIENCE = 5\n\n\ndef _prune_checkpoints(checkpoint_dir, total_steps, keep: int = _CKPT_SAVE_TOTAL_LIMIT) -> None:\n    """Delete numeric step dirs older than the newest ``keep``.\n\n    Same rule as HuggingFace Trainer ``save_total_limit`` when\n    ``metric_for_best_model`` is unset: the newest ``keep`` stay, and the\n    best step is not pinned outside that window. The ``last`` resume symlink\n    is not a numeric directory, so it is left in place.\n    """\n    steps = _train_log.list_checkpoint_steps(checkpoint_dir)\n    if len(steps) <= keep:\n        return\n    for step in steps[: len(steps) - keep]:\n        step_dir = _train_log.resolve_step_dir(checkpoint_dir, step, total_steps)\n        logging.info(\n            "Deleting older checkpoint [%s] due to save_total_limit=%s",\n            step_dir,\n            keep,\n        )\n        shutil.rmtree(step_dir)\n\n\n_TRAIN_FLAT_DROP = 0.10\n_TRAIN_SNAP_TOL = 150\n\n\ndef _remember_train_point(state, step, loss, task_losses=None) -> None:\n    """One log-interval train point. task_losses is the window mean per task sentence."""\n    tasks = {}\n    for key, value in (task_losses or {}).items():\n        tasks[str(key)] = float(value)\n    state.setdefault("train", []).append((int(step), float(loss), tasks))\n\n\ndef _snap_train_point(points, step, tol=_TRAIN_SNAP_TOL):\n    if not points:\n        return None\n    found = min(points, key=lambda item: abs(int(item[0]) - int(step)))\n    if abs(int(found[0]) - int(step)) > int(tol):\n        return None\n    return found\n\n\ndef _epoch_pair_flat(points, step, epoch_steps, flat_drop=_TRAIN_FLAT_DROP) -> bool:\n    """Latest epoch dropped by at most flat_drop, on the total and on every task.\n\n    Compared points are the log nearest to this epoch end and the previous one.\n    A task missing on either side keeps the run in the steep region. No task\n    keys at all falls back to the total.\n    """\n    if not points or not epoch_steps or int(epoch_steps) <= 0:\n        return False\n    cur = _snap_train_point(points, int(step))\n    prev = _snap_train_point(points, int(step) - int(epoch_steps))\n    if cur is None or prev is None or int(cur[0]) == int(prev[0]) or float(prev[1]) <= 0:\n        return False\n    if (float(prev[1]) - float(cur[1])) / float(prev[1]) > float(flat_drop):\n        return False\n    keys = set(prev[2]) | set(cur[2])\n    for key in keys:\n        if key not in prev[2] or key not in cur[2] or float(prev[2][key]) <= 0:\n            return False\n        drop = (float(prev[2][key]) - float(cur[2][key])) / float(prev[2][key])\n        if drop > float(flat_drop):\n            return False\n    return True\n\n\ndef _train_ready(state, step, epoch_steps, flat_drop=_TRAIN_FLAT_DROP) -> bool:\n    """True once some epoch has left the steep drop. Stays true after that."""\n    if state.get("train_ready"):\n        return True\n    if _epoch_pair_flat(state.get("train") or [], int(step), int(epoch_steps), flat_drop):\n        state["train_ready"] = True\n    return bool(state.get("train_ready"))\n\n\ndef _observe_valid_loss(state, step, value, patience=_VALID_EARLY_STOP_PATIENCE, train_ready=False) -> bool:\n    """Stop after train has converged and ``patience`` saved valids each rose.\n\n    The caller still records every valid. Points before ``train_ready`` do not\n    count. The first ready point is the baseline. Each later point strictly\n    above the previous one counts. An equal or lower point clears the streak\n    and becomes the checkpoint to keep.\n    """\n    if not train_ready:\n        return False\n    value = float(value)\n    prev = state.get("prev_valid")\n    if prev is None:\n        state["prev_valid"] = value\n        state["best"] = value\n        state["best_step"] = int(step)\n        state["later"] = []\n        return False\n    if value > float(prev):\n        later = state.setdefault("later", [])\n        later.append(value)\n        state["prev_valid"] = value\n        return len(later) >= int(patience)\n    state["prev_valid"] = value\n    state["best"] = value\n    state["best_step"] = int(step)\n    state["later"] = []\n    return False\n\n\n'


def observe_valid_loss(state, step, value, patience=_VALID_EARLY_STOP_PATIENCE, train_ready=False) -> bool:
    """Same rule the train loop injects. Exposed so the unit test does not exec the train file."""
    ns = {}
    exec(_EARLY_STOP_HELPERS, ns)
    return ns["_observe_valid_loss"](
        state, int(step), float(value), patience=int(patience), train_ready=bool(train_ready)
    )


def remember_train_point(state, step, loss, task_losses=None) -> None:
    ns = {}
    exec(_EARLY_STOP_HELPERS, ns)
    ns["_remember_train_point"](state, int(step), float(loss), task_losses)


def train_ready_at(state, step, epoch_steps) -> bool:
    ns = {}
    exec(_EARLY_STOP_HELPERS, ns)
    return bool(ns["_train_ready"](state, int(step), int(epoch_steps)))


_OLD_OBSERVE = '''def _observe_valid_loss(state, step, value, patience=_VALID_EARLY_STOP_PATIENCE) -> bool:
    """True after ``patience`` validations in a row fail to set a new minimum.

    Strictly lower resets the count. An equal value does not. The first
    recorded point only stores the best.
    """
    best = state.get("best")
    if best is None or value < best:
        state["best"] = float(value)
        state["best_step"] = int(step)
        state["later"] = []
        return False
    later = state.setdefault("later", [])
    later.append(float(value))
    return len(later) >= int(patience)
'''

_OLD_VALID_CALL = "if _vloss is not None and _observe_valid_loss(_valid_stop, global_step, _vloss):"
_NEW_VALID_CALL = """_train_ready_now = _train_ready(_valid_stop, global_step, steps_per_epoch)
                if _vloss is not None and _observe_valid_loss(
                    _valid_stop, global_step, _vloss, train_ready=_train_ready_now
                ):"""

_OLD_EARLY_LOG = '''"EARLY_STOP step=%s best_valid=%.6f best_step=%s later=%s",
                            global_step,
                            _valid_stop["best"],
                            _valid_stop["best_step"],
                            [round(v, 6) for v in _valid_stop["later"]],'''
_NEW_EARLY_LOG = '''"EARLY_STOP step=%s hold_valid=%.6f hold_step=%s rises=%s",
                            global_step,
                            _valid_stop["best"],
                            _valid_stop["best_step"],
                            [round(v, 6) for v in _valid_stop["later"]],'''

_REMEMBER_OLD = "                loss_values.append(float(avg_loss))\n"
_REMEMBER_NEW = (
    "                loss_values.append(float(avg_loss))\n"
    "                _remember_train_point(\n"
    "                    _valid_stop,\n"
    "                    int(global_step),\n"
    "                    float(avg_loss),\n"
    '                    _mean_task_losses(infos) if "_mean_task_losses" in globals() else {},\n'
    "                )\n"
)


def _upgrade_train_gate(src: str) -> str:
    """Move an already-patched loop off min-valid stop onto the train-then-valid gate."""
    gate = _EARLY_STOP_HELPERS[_EARLY_STOP_HELPERS.find("_TRAIN_FLAT_DROP") :]
    if "def _train_ready(" not in src and _OLD_OBSERVE in src:
        src = src.replace(_OLD_OBSERVE, gate, 1)
    if "train_ready=_train_ready_now" not in src and _OLD_VALID_CALL in src:
        src = src.replace(_OLD_VALID_CALL, _NEW_VALID_CALL, 1)
    if _OLD_EARLY_LOG in src:
        src = src.replace(_OLD_EARLY_LOG, _NEW_EARLY_LOG, 1)
    remember_call = "_remember_train_point(\n                    _valid_stop,"
    if remember_call not in src and src.count(_REMEMBER_OLD) == 1:
        src = src.replace(_REMEMBER_OLD, _REMEMBER_NEW, 1)
    return src


_ARCHIVE_FN = '''def _archive_best_checkpoint(checkpoint_dir, best_step, total_steps) -> None:
    """Hardlink the best step dir to checkpoints/best before numeric pruning deletes it."""
    if best_step is None:
        return
    try:
        src = _train_log.resolve_step_dir(checkpoint_dir, int(best_step), int(total_steps))
    except FileNotFoundError:
        return
    if not src.is_dir():
        return
    root = _train_log.get_checkpoints_dir(checkpoint_dir)
    dst = root / "best"
    if dst.exists():
        return
    try:
        shutil.copytree(src, dst, copy_function=os.link)
    except OSError:
        logging.exception("hardlink best checkpoint failed, copying files")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    (root / "best_step.txt").write_text(str(int(best_step)) + "\\n", encoding="utf-8")
    logging.info("Archived best checkpoint step %s -> %s", int(best_step), dst)


'''

_ARCHIVE_CALL_OLD = (
    "            # Save checkpoint using the new mechanism\n"
    "            save_checkpoint(model, optim, global_step, config, is_main, data_config)\n"
    "            if _stop_now:\n"
)
_ARCHIVE_CALL_NEW = (
    "            # Save checkpoint using the new mechanism\n"
    "            if _stop_now and is_main:\n"
    "                _archive_best_checkpoint(\n"
    "                    config.checkpoint_dir, _valid_stop.get(\"best_step\"), config.num_train_steps\n"
    "                )\n"
    "            save_checkpoint(model, optim, global_step, config, is_main, data_config)\n"
    "            if _stop_now and is_main:\n"
    "                _archive_best_checkpoint(\n"
    "                    config.checkpoint_dir, _valid_stop.get(\"best_step\"), config.num_train_steps\n"
    "                )\n"
    "            if _stop_now:\n"
)


def _apply_valid_early_stop(src: str) -> str:
    """Record every valid. Stop only after train has left the steep drop and 5 saved valids each rose.

    Also keep at most 5 step checkpoints. No-op when the file has no train loop.
    A second call on an already patched file returns the same text.
    """
    if "def train_loop(" not in src or "def save_checkpoint(" not in src:
        return src
    if "def _prune_checkpoints(" not in src:
        if src.count("def save_checkpoint(") != 1:
            raise SystemExit("!! save_checkpoint 不唯一")
        src = src.replace("def save_checkpoint(", _EARLY_STOP_HELPERS + "def save_checkpoint(", 1)
    prune_anchor = (
        '            wandb.log({"checkpoint_step": global_step}, step=global_step)\n'
        "\n\n"
        "def load_checkpoint("
    )
    prune_new = (
        '            wandb.log({"checkpoint_step": global_step}, step=global_step)\n'
        "        _prune_checkpoints(config.checkpoint_dir, config.num_train_steps)\n"
        "\n\n"
        "def load_checkpoint("
    )
    if "_prune_checkpoints(config.checkpoint_dir" not in src:
        n = src.count(prune_anchor)
        if n != 1:
            raise SystemExit(f"!! checkpoint prune 锚点不唯一（{n}）")
        src = src.replace(prune_anchor, prune_new, 1)

    sig_old = (
        "def _run_valid_loss(model, val_loader, device, use_ddp, is_main, step, "
        "steps_per_epoch, checkpoint_dir) -> None:"
    )
    sig_new = (
        "def _run_valid_loss(model, val_loader, device, use_ddp, is_main, step, "
        "steps_per_epoch, checkpoint_dir) -> float | None:"
    )
    if "def _run_valid_loss(" not in src:
        if "def _annotation_tags(" not in src or "def _get_tb_writer(" not in src:
            raise SystemExit("!! 插入 valid loss 需要 _annotation_tags 和 _get_tb_writer")
        if src.count("def train_loop(") != 1:
            raise SystemExit("!! train_loop 不唯一")
        src = src.replace("def train_loop(", _VALID_FN_NEW + "def train_loop(", 1)
    if sig_old in src:
        src = src.replace(sig_old, sig_new, 1)
    if _VALID_TAIL_OLD in src:
        n = src.count(_VALID_TAIL_OLD)
        if n != 1:
            raise SystemExit(f"!! valid tail 不唯一（{n}）")
        src = src.replace(_VALID_TAIL_OLD, _VALID_TAIL_NEW, 1)
    start = src.find("def _run_valid_loss(")
    end = src.find("\ndef train_loop(", start)
    if start < 0 or end < 0:
        raise SystemExit("!! valid loss 后面没有 train_loop")
    if "return vloss" not in src[start:end]:
        raise SystemExit("!! valid loss 没有返回标量，无法早停")

    if "val_loader = None" not in src:
        anchor = (
            "    loader, data_config = build_datasets(config)\n"
            "\n"
            "    # Log sample images to wandb on first batch\n"
        )
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"!! val loader 锚点不唯一（{n}）")
        src = src.replace(
            anchor,
            "    loader, data_config = build_datasets(config)\n\n" + _VAL_LOADER_BLOCK + "\n"
            "    # Log sample images to wandb on first batch\n",
            1,
        )

    while_old = "    while global_step < config.num_train_steps:\n"
    while_new = (
        '    _valid_stop = {"best": None, "best_step": None, "later": []}\n'
        "    stop_training = False\n"
        "    while global_step < config.num_train_steps and not stop_training:\n"
    )
    if "_valid_stop = " not in src:
        n = src.count(while_old)
        if n != 1:
            raise SystemExit(f"!! train while 锚点不唯一（{n}）")
        src = src.replace(while_old, while_new, 1)

    # EARLY_STOP disabled on cty-18/cty-19. Do not install a loss or validation stop.

    if "def _archive_best_checkpoint(" not in src and "def save_checkpoint(" in src:
        n = src.count("def save_checkpoint(")
        if n != 1:
            raise SystemExit(f"!! save_checkpoint 不唯一，无法插入 best 归档（{n}）")
        src = src.replace("def save_checkpoint(", _ARCHIVE_FN + "def save_checkpoint(", 1)
    if "def _archive_best_checkpoint(" in src and _ARCHIVE_CALL_OLD in src:
        n = src.count(_ARCHIVE_CALL_OLD)
        if n != 1:
            raise SystemExit(f"!! best 归档插入点不唯一（{n}）")
        src = src.replace(_ARCHIVE_CALL_OLD, _ARCHIVE_CALL_NEW, 1)
    old_flag = '_flag_device = device if _backend == "nccl" else torch.device("cpu")'
    new_flag = '_flag_device = torch.device("cpu") if _backend == "gloo" else device'
    if old_flag in src:
        src = src.replace(old_flag, new_flag)
    return _upgrade_train_gate(src)


def _connect_region() -> str:
    path = pathlib.Path(__file__).with_name("pi05_action_dim_guard.py")
    text = path.read_text(encoding="utf-8")
    start = text.find("# BEGIN_CONNECT\n")
    end = text.find("# END_CONNECT\n")
    if start < 0 or end < 0 or end <= start:
        raise SystemExit(f"!! {path} 缺少 BEGIN_CONNECT/END_CONNECT")
    return text[start : end + len("# END_CONNECT\n")] + "\n"


def _apply_probe_connect(src: str) -> str:
    """已有门禁的训练脚本改为先连数据集再监控。已连接过的原样返回。"""
    if "def _probe_connect(" in src:
        return src
    if "def _evaluate_action_dims(" not in src or "def _loss_probe_stats(" not in src:
        return src
    if "\nRATIO_FLOOR =" not in src:
        _require_anchor(src, "RATIO_ABORT = 8.0\n", "RATIO_ABORT 常量")
        src = src.replace("RATIO_ABORT = 8.0\n", "RATIO_ABORT = 8.0\nRATIO_FLOOR = 1.4\n", 1)
    found = list(re.finditer(r"SCALAR_ABORT = 1\.0\n+def _evaluate_action_dims\(", src))
    if len(found) != 1:
        raise SystemExit(f"!! 门禁函数前插入数据集连接：找到 {len(found)} 处")
    src = src[: found[0].start()] + "SCALAR_ABORT = 1.0\n\n\n" + _connect_region() + "def _evaluate_action_dims(" + src[found[0].end() :]

    n_real_olds = (
        '    n_real = min(int(os.environ.get("PI05_ACTION_REAL_DIM", str(REAL_DIM))), arr.shape[1])\n',
        "    n_real = min(REAL_DIM, arr.shape[1])\n",
    )
    n_real_new = "    n_real = _probe_n_real(arr.shape[1])\n"
    if n_real_new not in src:
        hit = next((old for old in n_real_olds if old in src), None)
        if hit is None or src.count(hit) != 1:
            raise SystemExit("!! 找不到唯一的 n_real 赋值，拒绝改探针连接")
        src = src.replace(hit, n_real_new, 1)

    name_old = '    name = DIM_NAMES[worst] if worst < len(DIM_NAMES) else f"d{worst}"\n'
    name_new = (
        "    names = _probe_names(n_real)\n"
        '    name = names[worst] if worst < len(names) else f"d{worst}"\n'
    )
    if name_old in src:
        _require_anchor(src, name_old, "门禁维名")
        src = src.replace(name_old, name_new, 1)

    dim_names_old = '        "dim_names": DIM_NAMES[:n_real],\n'
    dim_names_new = (
        '        "dim_names": names,\n'
        '        "probe_connected": bool(_PROBE_LAYOUT.get("connected")),\n'
        '        "probe_source": _PROBE_LAYOUT.get("source"),\n'
    )
    if dim_names_old in src:
        _require_anchor(src, dim_names_old, "门禁 dim_names")
        src = src.replace(dim_names_old, dim_names_new, 1)

    ratio_old_server = (
        "    in_window = step <= GUARD_UNTIL_STEP\n"
        '    ratio_floor = float(os.environ.get("PI05_ACTION_RATIO_FLOOR", "0") or 0)\n'
    )
    ratio_old_plain = (
        "    in_window = step <= GUARD_UNTIL_STEP\n"
        "    if in_window and ratio is not None and ratio >= RATIO_ABORT:\n"
        '        codes.append("dim_ratio")\n'
    )
    ratio_new_head = (
        "    in_window = step <= GUARD_UNTIL_STEP\n"
        '    ratio_floor = float(os.environ.get("PI05_ACTION_RATIO_FLOOR", str(RATIO_FLOOR)) or RATIO_FLOOR)\n'
    )
    ratio_new_plain = (
        ratio_new_head
        + "    if (\n"
        + "        in_window\n"
        + "        and ratio is not None\n"
        + "        and ratio >= RATIO_ABORT\n"
        + "        and worst_val is not None\n"
        + "        and worst_val >= ratio_floor\n"
        + "    ):\n"
        + '        codes.append("dim_ratio")\n'
    )
    if ratio_old_server in src:
        _require_anchor(src, ratio_old_server, "比值门禁下限")
        src = src.replace(ratio_old_server, ratio_new_head, 1)
    elif ratio_old_plain in src:
        _require_anchor(src, ratio_old_plain, "旧比值门禁")
        src = src.replace(ratio_old_plain, ratio_new_plain, 1)

    header_old = '"## 前 16 维 FM-MSE（batch×chunk 均值）"'
    header_new = 'f"## 真实动作 {len(dims)} 维 FM-MSE（batch×chunk 均值）"'
    if header_old in src:
        _require_anchor(src, header_old, "门禁报告标题")
        src = src.replace(header_old, header_new, 1)

    stats_old = (
        '    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。"""\n'
        "    real = mat[:, :_PROBE_REAL_DIM]\n"
        "    pad = mat[:, _PROBE_REAL_DIM:]\n"
        "    dim = real.mean(axis=0)\n"
        "    per_step = mat.mean(axis=1)\n"
        "    first = float(per_step[0]) if per_step.size else 0.0\n"
        "    last = float(per_step[-1]) if per_step.size else 0.0\n"
        "    return {\n"
        '        "dim_real": [round(float(v), 5) for v in dim],\n'
    )
    stats_new = (
        '    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。宽度来自已连接的数据集。"""\n'
        "    n_real = _probe_n_real(int(mat.shape[1]))\n"
        "    real = mat[:, :n_real]\n"
        "    pad = mat[:, n_real:]\n"
        "    dim = real.mean(axis=0)\n"
        "    per_step = mat.mean(axis=1)\n"
        "    first = float(per_step[0]) if per_step.size else 0.0\n"
        "    last = float(per_step[-1]) if per_step.size else 0.0\n"
        "    pad_dim = pad.mean(axis=0) if pad.size else np.asarray([])\n"
        "    return {\n"
        '        "dim_real": [round(float(v), 5) for v in dim],\n'
        '        "dim_names": _probe_names(int(real.shape[1])),\n'
        '        "dim_pad": [round(float(v), 5) for v in pad_dim],\n'
        '        "probe_connected": bool(_PROBE_LAYOUT.get("connected")),\n'
        '        "probe_source": _PROBE_LAYOUT.get("source"),\n'
    )
    stats_old_short = (
        '    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。"""\n'
        "    real = mat[:, :_PROBE_REAL_DIM]\n"
        "    pad = mat[:, _PROBE_REAL_DIM:]\n"
        "    dim = real.mean(axis=0)\n"
        "    return {\n"
        '        "dim_real": [round(float(v), 5) for v in dim],\n'
    )
    stats_new_short = (
        '    """[H, D] numpy 矩阵 → 可直接喂 LLM 的摘要 dict。宽度来自已连接的数据集。"""\n'
        "    n_real = _probe_n_real(int(mat.shape[1]))\n"
        "    real = mat[:, :n_real]\n"
        "    pad = mat[:, n_real:]\n"
        "    dim = real.mean(axis=0)\n"
        "    pad_dim = pad.mean(axis=0) if pad.size else np.asarray([])\n"
        "    return {\n"
        '        "dim_real": [round(float(v), 5) for v in dim],\n'
        '        "dim_names": _probe_names(int(real.shape[1])),\n'
        '        "dim_pad": [round(float(v), 5) for v in pad_dim],\n'
        '        "probe_connected": bool(_PROBE_LAYOUT.get("connected")),\n'
        '        "probe_source": _PROBE_LAYOUT.get("source"),\n'
    )
    if "n_real = _probe_n_real(int(mat.shape[1]))" not in src:
        if stats_old in src:
            _require_anchor(src, stats_old, "_loss_probe_stats 数据集宽度")
            src = src.replace(stats_old, stats_new, 1)
        elif stats_old_short in src:
            _require_anchor(src, stats_old_short, "_loss_probe_stats 短版数据集宽度")
            src = src.replace(stats_old_short, stats_new_short, 1)
        else:
            raise SystemExit("!! 找不到 _loss_probe_stats 的数据集宽度锚点，拒绝修改")

    tb_old = (
        "        real = mat[:, :16]\n"
        "        dim = real.mean(axis=0)\n"
        "        for name, v in zip(_TB_DIM_NAMES, dim.tolist()):\n"
        '            writer.add_scalar("Action loss dim/%s" % name, float(v), step)\n'
        '        writer.add_scalar("training/real_mean", float(real.mean()), step)\n'
        '        writer.add_scalar("training/unpad_loss", float(real.mean()), step)\n'
        '        writer.add_scalar("training/unpad_dims", float(real.shape[1]), step)\n'
        "        if mat.shape[1] > 16:\n"
        '            writer.add_scalar("training/pad_mean", float(mat[:, 16:].mean()), step)\n'
        '        writer.add_scalar("Action loss group/joints", float(dim[:14].mean()), step)\n'
        '        writer.add_scalar("Action loss group/gripper", float(dim[14:16].mean()), step)\n'
    )
    tb_new = (
        "        n_real = _probe_n_real(int(mat.shape[1]))\n"
        "        names = _probe_names(n_real)\n"
        "        real = mat[:, :n_real]\n"
        "        dim = real.mean(axis=0)\n"
        "        for name, v in zip(names, dim.tolist()):\n"
        '            writer.add_scalar("Action loss dim/%s" % name, float(v), step)\n'
        '        writer.add_scalar("training/real_mean", float(real.mean()), step)\n'
        '        writer.add_scalar("training/unpad_loss", float(real.mean()), step)\n'
        '        writer.add_scalar("training/unpad_dims", float(real.shape[1]), step)\n'
        "        if mat.shape[1] > n_real:\n"
        '            writer.add_scalar("training/pad_mean", float(mat[:, n_real:].mean()), step)\n'
        "        if n_real >= 16:\n"
        '            writer.add_scalar("Action loss group/joints", float(dim[:14].mean()), step)\n'
        '            writer.add_scalar("Action loss group/gripper", float(dim[14:16].mean()), step)\n'
    )
    if tb_old in src:
        _require_anchor(src, tb_old, "TB 逐维")
        src = src.replace(tb_old, tb_new, 1)

    loop_old = "    # Initialize local train.log / hardware artifacts (main process only)\n    resource_monitor = None\n"
    loop_new = (
        "    _probe_connect_dataset(config, write=is_main)\n\n"
        "    # Initialize local train.log / hardware artifacts (main process only)\n"
        "    resource_monitor = None\n"
    )
    if "_probe_connect_dataset(config, write=is_main)" not in src and loop_old in src:
        _require_anchor(src, loop_old, "训练循环里的数据集连接")
        src = src.replace(loop_old, loop_new, 1)
    return src


def patched_source(src: str) -> str:
    """返回打过探针 + 门禁 + TB + detailed_loss + jsonl 同源标量 + ep_part + cat_hists + annotation + task loss + valid 早停 + 最多 5 个检查点的源码。"""
    src = _apply_probe(src)
    src = _apply_guard(src)
    src = _apply_tb(src)
    src = _apply_cat(src)
    src = _apply_jsonl_sync(src)
    src = _apply_ep_part_group(src)
    src = _apply_cat_hists(src)
    src = _apply_annotation_group(src)
    src = _apply_subtask_sidecar_only(src)
    src = _apply_npu_transfer(src)
    src = _apply_unpad(src)
    src = _apply_task_loss_train(src)
    src = _apply_annotation_loss_record(src)
    src = _apply_valid_early_stop(src)
    return _apply_probe_connect(src)


def _write_if_changed(path: str, src: str, new: str, *, check: bool) -> int:
    """0=ok/unchanged, 3=needs patch (check), 1=compile fail, 2=patched."""
    if new == src:
        return 0
    if check:
        return 3
    backup = path + ".pre-lossprobe.bak"
    with open(backup, "w", encoding="utf-8") as f:
        f.write(src)
    tmp = path + ".new"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(new)
    try:
        py_compile.compile(tmp, doraise=True)
    except py_compile.PyCompileError as e:
        print(f"!! 补丁后语法校验失败，原文件未动：{e}")
        os.remove(tmp)
        return 1
    shutil.move(tmp, path)
    print(f"PATCHED {path}  (备份 {backup})")
    return 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="scripts/train_pytorch.py 的路径")
    ap.add_argument("--check", action="store_true", help="只报告是否需要/可应用补丁，不写文件")
    args = ap.parse_args()

    with open(args.target, encoding="utf-8") as f:
        src = f.read()
    new = patched_source(src)
    missing = []
    if "_write_loss_probe" not in src:
        missing.append("probe")
    if "def _guard_action_dims(" not in src:
        missing.append("guard")
    if "def _write_tb_debug(" not in src:
        missing.append("tb")
    elif "class _Pi05FallbackTBWriter" not in src:
        missing.append("tb_fallback")
    if "def _group_detailed_loss(" not in src:
        missing.append("detailed_loss")
    if "extras=_debug_info_scalars(" not in src:
        missing.append("jsonl_sync")
    if 'buckets.setdefault("ep_part/"' not in src:
        missing.append("ep_part")
    if "hists_out=cat_hists" not in src:
        missing.append("cat_hists")
    if 'debug_cats.get("subtask") or debug_cats.get("prompt")' in src:
        missing.append("subtask_sidecar_only")
    if 'buckets.setdefault("annotation/"' not in src:
        missing.append("annotation_group")
    if 'buckets.setdefault("task/"' not in src:
        missing.append("task_loss")
    if NPU_TRANSFER_MARK not in src:
        missing.append("npu_transfer")

    loader_path = _find_data_loader(args.target)
    loader_src = loader_new = None
    if loader_path is not None:
        loader_src = loader_path.read_text(encoding="utf-8")
        loader_new = patched_loader_source(loader_src)
        if "def _pack_loss_cats(" not in loader_src:
            missing.append("data_loader_cats")
        if "class AttachEpisodePart:" not in loader_src or "loss_cat_ep_part" not in loader_src:
            missing.append("data_loader_ep_part")
        elif "tfs = [*data_config.repack_transforms.inputs]" not in loader_src:
            missing.append("data_loader_ep_part_before_norm")
        if "def _pack_loss_cats(" in loader_src and (
            "def _drop_non_numeric(" not in loader_src or COLLATE_BARE_NO_DROP in loader_src
        ):
            missing.append("drop_non_numeric")
        if "class AttachEpisodePart:" in loader_src and 'data.pop("frame_index"' not in loader_src:
            missing.append("ep_part_drop_indices")
        if "def transform_iterable_dataset(" in loader_src and TRANSFORM_ITERABLE_OLD in loader_src:
            missing.append("iterable_ep_part")
        if (
            "class AttachAnnotationSegments:" not in loader_src
            or "loss_cat_annotation_steps" not in loader_src
            or "AttachAnnotationSegments(" not in loader_src
        ):
            missing.append("annotation_segments")
        if "loss_cat_task" not in loader_src:
            missing.append("task_loss_pack")

    xf_path = _find_transforms(args.target)
    xf_src = xf_new = None
    if xf_path is not None:
        xf_src = xf_path.read_text(encoding="utf-8")
        xf_new = patched_transforms_source(xf_src)
        if '"frame_index", "ep_part"' not in xf_src and "frame_index\", \"ep_part\"" not in xf_src:
            if REPACK_KEEP_OLD in xf_src or REPACK_BARE_OLD in xf_src:
                missing.append("repack_ep_part")
        if NORM_SKIP_MARK not in xf_src:
            missing.append("normalize_skip_0d")
        keep_ann = '("prompt", "subtask", "episode_index", "frame_index", "ep_part", "annotation")'
        keep_ep = '("prompt", "subtask", "episode_index", "frame_index", "ep_part")'
        if keep_ann not in xf_src and (keep_ep in xf_src or REPACK_KEEP_OLD in xf_src or REPACK_BARE_OLD in xf_src):
            missing.append("annotation_repack")

    aloha_path = _find_aloha_policy(args.target)
    aloha_src = aloha_new = None
    if aloha_path is not None:
        aloha_src = aloha_path.read_text(encoding="utf-8")
        aloha_new = patched_aloha_source(aloha_src)
        if 'if "ep_part" in data:' not in aloha_src or 'inputs["ep_part"]' not in aloha_src:
            if ALOHA_KEEP_OLD in aloha_src or ALOHA_KEEP_PROMPT_ONLY in aloha_src or 'inputs["subtask"]' in aloha_src:
                missing.append("aloha_keep_ep_part")
        elif 'inputs["annotation"]' not in aloha_src:
            missing.append("annotation_forward")

    if args.check:
        if missing:
            print(f"NEEDS-PATCH {args.target}  ({', '.join(missing)})")
            return 3
        print(f"OK 已含 loss 探针 + 门禁 + TB + detailed_loss + jsonl_sync + ep_part + cat_hists + subtask_sidecar_only + annotation_segments + npu_transfer：{args.target}")
        if loader_path is not None:
            print(f"OK data_loader category pack + ep_part：{loader_path}")
        return 0

    rc_train = _write_if_changed(args.target, src, new, check=False)
    if rc_train == 1:
        return 1
    if rc_train == 0:
        print(f"OK 已含 loss 探针 + action-dim 门禁 + TB + detailed_loss + jsonl_sync + ep_part + cat_hists + subtask_sidecar_only + annotation_segments + npu_transfer，无需改动：{args.target}")

    if loader_path is not None and loader_src is not None and loader_new is not None:
        rc_loader = _write_if_changed(str(loader_path), loader_src, loader_new, check=False)
        if rc_loader == 1:
            return 1
        if rc_loader == 0:
            print(f"OK data_loader category pack + ep_part，无需改动：{loader_path}")

    if xf_path is not None and xf_src is not None and xf_new is not None:
        rc_xf = _write_if_changed(str(xf_path), xf_src, xf_new, check=False)
        if rc_xf == 1:
            return 1
        if rc_xf == 0:
            print(f"OK transforms repack 保留 ep_part，无需改动：{xf_path}")

    if aloha_path is not None and aloha_src is not None and aloha_new is not None:
        rc_aloha = _write_if_changed(str(aloha_path), aloha_src, aloha_new, check=False)
        if rc_aloha == 1:
            return 1
        if rc_aloha == 0:
            print(f"OK AlohaInputs 只转发 ep_part 字符串，无需改动：{aloha_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
