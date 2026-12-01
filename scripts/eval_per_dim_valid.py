#!/usr/bin/env python3
"""Replay the held-out split with a per-action-dim reduction.

train 侧 per-dim 数据来自 patch_pi05_loss_probe.py 注入的 [H, D] 探针；
valid 侧 _run_valid_loss 在 batch 内就 mean 成标量，所以历史 run 没有逐维 valid。
本脚本用同一套 val loader / 权重把验证集重算一次，每个 checkpoint 写一行 JSON，
字段与 loss_probe.jsonl 完全对齐（直接复用 train_pytorch._loss_probe_stats），
另加标量 loss 与 valid_loss.jsonl 对拍。

用法（容器内 8 卡）:
  bash scripts/train_pi05_ppu_yaml.sh 不适用于本脚本，直接：
  source scripts/env_ppu.sh
  python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    scripts/eval_per_dim_valid.py --config configs/train_pi05_mix_cam6_l.yaml \
    --out /workspace/outputs/<exp>/valid_perdim.jsonl \
    --ckpt 1121:/workspace/outputs/<exp>/checkpoints/best \
    --ckpt 6726:/workspace/outputs/<exp>/checkpoints/006726
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import jax
import torch
import torch.distributed as dist

import openpi.models_pytorch.pi0_pytorch
import openpi.training.data_loader as _data

import train_pytorch as T
from train_from_yaml import load_train_config


def _reduce(values: list[torch.Tensor], world: int) -> None:
    if world <= 1:
        return
    for value in values:
        dist.all_reduce(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", action="append", required=True, help="step:checkpoint_dir")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=0, help=">0 时只跑前 N 个 batch（冒烟用）")
    args = parser.parse_args()

    T.init_logging()
    config, _framework = load_train_config(Path(args.config))
    T._set_action_dim_layout(config)
    T._probe_connect_dataset(config, write=False)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")

    model_cfg = config.model
    object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)
    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    model.eval()

    n_batches = _data.epoch_batches_for_split(config, "val", world)
    val_loader = _data.create_data_loader(
        config,
        framework="pytorch",
        shuffle=False,
        num_batches=n_batches,
        split="val",
        num_workers=args.num_workers,
    )
    if rank == 0:
        logging.info("val replay world=%s batches/rank=%s batch/rank=%s", world, n_batches, config.batch_size // world)

    for spec in args.ckpt:
        step_s, ckpt = spec.split(":", 1)
        step = int(step_s)
        T.load_pytorch_weight_path(model, os.path.join(ckpt, "pretrained_model"), device=str(device))
        model.eval()

        mat_sum = None
        total = 0.0
        count = 0
        t0 = time.time()
        with torch.no_grad():
            for i, (observation, actions) in enumerate(val_loader):
                if args.max_batches and i >= args.max_batches:
                    break
                observation = jax.tree.map(lambda x: x.to(device), observation)
                actions = actions.to(device=device, dtype=torch.float32)
                losses = model(observation, actions)
                if isinstance(losses, list | tuple):
                    losses = torch.stack(losses)
                elif not isinstance(losses, torch.Tensor):
                    losses = torch.tensor(losses, device=device, dtype=torch.float32)
                if losses.dim() != 3:
                    raise SystemExit(f"step={step} losses.dim={losses.dim()}，不是 [B, H, D]")
                bs = int(actions.shape[0])
                if mat_sum is None:
                    mat_sum = torch.zeros(losses.shape[1:], dtype=torch.float64, device=device)
                mat_sum += losses.detach().float().mean(dim=0).double() * bs
                total += float(losses.mean().detach()) * bs
                count += bs
                if rank == 0 and (i + 1) % 30 == 0:
                    logging.info("step=%s batch=%s/%s %.1fs", step, i + 1, n_batches, time.time() - t0)

        stats = torch.tensor([total, float(count)], dtype=torch.float64, device=device)
        _reduce([mat_sum, stats], world)

        if rank == 0:
            n = float(stats[1])
            mat = (mat_sum / n).cpu().numpy()
            record = {"step": step, "ckpt": ckpt, "n_samples": int(n), "n_batches_per_rank": n_batches}
            record.update(T._loss_probe_stats(mat))
            record["loss"] = round(float(stats[0] / n), 6)
            record["source"] = "valid"
            record["seconds"] = round(time.time() - t0, 1)
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            logging.info(
                "VALID-PERDIM step=%s loss=%.5f real=%.5f pad=%.5f worst=d%d(%.4f) best=d%d(%.4f) %.1fs",
                step,
                record["loss"],
                record["real_mean"],
                record["pad_mean"],
                record["worst_dim"],
                record["dim_real"][record["worst_dim"]],
                record["best_dim"],
                record["dim_real"][record["best_dim"]],
                record["seconds"],
            )

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
