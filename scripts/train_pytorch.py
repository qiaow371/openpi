"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import gc
import logging
import os
import platform
import json
import struct
import shutil
import time

import jax
import numpy as np
import safetensors.torch
import torch
try:
    import torch_npu.contrib.transfer_to_npu  # noqa: F401
except Exception:
    pass
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data
import openpi.training.schedule as _schedule
import openpi.training.train_log as _train_log


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


_CKPT_SAVE_TOTAL_LIMIT = 5
_VALID_EARLY_STOP_PATIENCE = 5


def _prune_checkpoints(checkpoint_dir, total_steps, keep: int = _CKPT_SAVE_TOTAL_LIMIT) -> None:
    """Delete numeric step dirs older than the newest ``keep``.

    Same rule as HuggingFace Trainer ``save_total_limit`` when
    ``metric_for_best_model`` is unset: the newest ``keep`` stay, and the
    best step is not pinned outside that window. The ``last`` resume symlink
    is not a numeric directory, so it is left in place.
    """
    steps = _train_log.list_checkpoint_steps(checkpoint_dir)
    if len(steps) <= keep:
        return
    for step in steps[: len(steps) - keep]:
        if globals().get('_robot_monitor') is not None and step == _robot_monitor.decisions.state.get('best_step'):
            continue
        step_dir = _train_log.resolve_step_dir(checkpoint_dir, step, total_steps)
        logging.info(
            "Deleting older checkpoint [%s] due to save_total_limit=%s",
            step_dir,
            keep,
        )
        shutil.rmtree(step_dir)


_TRAIN_FLAT_DROP = 0.10
_TRAIN_FLAT_STREAK = 2
_TRAIN_EPOCH_MIN_LOGS = 2
_TRAIN_SNAP_TOL = 150


def _remember_train_point(state, step, loss, task_losses=None) -> None:
    """One log-interval train point. task_losses is the window mean per task sentence."""
    tasks = {}
    for key, value in (task_losses or {}).items():
        tasks[str(key)] = float(value)
    state.setdefault("train", []).append((int(step), float(loss), tasks))


def _snap_train_point(points, step, tol=_TRAIN_SNAP_TOL):
    if not points:
        return None
    found = min(points, key=lambda item: abs(int(item[0]) - int(step)))
    if abs(int(found[0]) - int(step)) > int(tol):
        return None
    return found


def _epoch_window_mean(points, epoch_end, epoch_steps, min_logs=_TRAIN_EPOCH_MIN_LOGS):
    """Mean of logs strictly inside (epoch_end - epoch_steps, epoch_end]."""
    lo = int(epoch_end) - int(epoch_steps)
    hi = int(epoch_end)
    chosen = [item for item in points if lo < int(item[0]) <= hi]
    if len(chosen) < int(min_logs):
        return None
    total = sum(float(item[1]) for item in chosen) / len(chosen)
    keys = set(chosen[0][2])
    for item in chosen[1:]:
        keys &= set(item[2])
    tasks = {}
    for key in keys:
        values = [float(item[2][key]) for item in chosen]
        tasks[key] = sum(values) / len(values)
    return total, tasks


def _epoch_pair_flat(points, step, epoch_steps, flat_drop=_TRAIN_FLAT_DROP) -> bool:
    """Latest epoch-mean dropped by at most flat_drop, on the total and on every task.

    Each side is the mean of every log inside that epoch. One nearest log is not used.
    A task missing on either side keeps the run in the steep region. No task keys at
    all falls back to the total.
    """
    if not points or not epoch_steps or int(epoch_steps) <= 0:
        return False
    cur = _epoch_window_mean(points, int(step), int(epoch_steps))
    prev = _epoch_window_mean(points, int(step) - int(epoch_steps), int(epoch_steps))
    if cur is None or prev is None or float(prev[0]) <= 0:
        return False
    if (float(prev[0]) - float(cur[0])) / float(prev[0]) > float(flat_drop):
        return False
    keys = set(prev[1]) | set(cur[1])
    for key in keys:
        if key not in prev[1] or key not in cur[1] or float(prev[1][key]) <= 0:
            return False
        drop = (float(prev[1][key]) - float(cur[1][key])) / float(prev[1][key])
        if drop > float(flat_drop):
            return False
    return True


def _train_ready(state, step, epoch_steps, flat_drop=_TRAIN_FLAT_DROP) -> bool:
    """True after two consecutive flat epoch-mean pairs. Stays true after that."""
    if state.get("train_ready"):
        return True
    points = state.get("train") or []
    epoch_steps = int(epoch_steps)
    prev = _epoch_window_mean(points, int(step) - epoch_steps, epoch_steps)
    cur = _epoch_window_mean(points, int(step), epoch_steps)
    if prev is not None and cur is not None and float(prev[0]) > 0:
        state["last_pair"] = {
            "prev": float(prev[0]),
            "cur": float(cur[0]),
            "drop": (float(prev[0]) - float(cur[0])) / float(prev[0]),
        }
    streak = int(state.get("flat_streak") or 0)
    streak = streak + 1 if _epoch_pair_flat(points, int(step), epoch_steps, flat_drop) else 0
    state["flat_streak"] = streak
    if streak >= _TRAIN_FLAT_STREAK:
        state["train_ready"] = True
    return bool(state.get("train_ready"))


def _observe_valid_loss(state, step, value, patience=_VALID_EARLY_STOP_PATIENCE, train_ready=False) -> bool:
    """Stop after the train platform gate and ``patience`` saved valids each rose.

    The caller still records every valid. Points before ``train_ready`` do not
    count — steep train drop is gated by epoch flatness, not an absolute loss
    floor (an absolute floor makes validation early-stop meaningless until
    train is already near done). The first ready point is the baseline. Each
    later point strictly above the previous one counts. An equal or lower
    point clears the streak and becomes the checkpoint to keep.
    """
    if not train_ready:
        return False
    value = float(value)
    prev = state.get("prev_valid")
    if prev is None:
        state["prev_valid"] = value
        state["best"] = value
        state["best_step"] = int(step)
        state["later"] = []
        return False
    if value > float(prev):
        later = state.setdefault("later", [])
        later.append(value)
        state["prev_valid"] = value
        return len(later) >= int(patience)
    state["prev_valid"] = value
    state["best"] = value
    state["best_step"] = int(step)
    state["later"] = []
    return False

def _archive_best_checkpoint(checkpoint_dir, best_step, total_steps, steps_per_epoch=None) -> None:
    """Hardlink the best checkpoint dir to checkpoints/best before numeric pruning deletes it."""
    if best_step is None:
        return
    src = None
    if steps_per_epoch and int(best_step) % int(steps_per_epoch) == 0:
        epoch_dir = _train_log.get_epoch_checkpoint_dir(checkpoint_dir, int(best_step) // int(steps_per_epoch))
        if epoch_dir.is_dir():
            src = epoch_dir
    if src is None:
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
    (root / "best_step.txt").write_text(str(int(best_step)) + "\n", encoding="utf-8")
    logging.info("Archived best checkpoint step %s -> %s", int(best_step), dst)


def _epoch_steps_from_config(config, checkpoint_dir=None) -> int | None:
    """Steps per epoch for epoch-named checkpoint dirs.

    None when the epoch schedule is unavailable, or when the run dir already holds
    legacy step-named checkpoints (numeric dir > num_epochs) — those runs keep step naming.
    """
    num_epochs = getattr(config, "num_epochs", None)
    if not num_epochs or not config.num_train_steps:
        return None
    spe = int(config.num_train_steps) // int(num_epochs)
    if spe <= 0:
        return None
    if checkpoint_dir is not None:
        existing = _train_log.list_checkpoint_steps(checkpoint_dir)
        if existing and max(existing) > int(num_epochs):
            return None
    return spe


def _read_latest_global_step(checkpoint_dir):
    """True global_step from the newest checkpoint's metadata (dir name may be an epoch)."""
    for step in reversed(_train_log.list_checkpoint_steps(checkpoint_dir)):
        try:
            step_dir = _train_log.resolve_step_dir(checkpoint_dir, step)
        except FileNotFoundError:
            continue
        meta_path = step_dir / _train_log.TRAINING_STATE_DIR / "metadata.pt"
        if not meta_path.is_file():
            meta_path = step_dir / "metadata.pt"
        if not meta_path.is_file():
            continue
        try:
            metadata = torch.load(meta_path, map_location="cpu", weights_only=False)
            value = metadata.get("global_step")
            if value is not None:
                return int(value)
        except Exception:
            logging.exception("Failed to read checkpoint metadata %s", meta_path)
    return None


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    # Only save if it's time to save or if it's the final step
    if (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps - 1:
        steps_per_epoch = _epoch_steps_from_config(config, config.checkpoint_dir)
        if steps_per_epoch and int(global_step) % int(steps_per_epoch) == 0:
            epoch = int(global_step) // int(steps_per_epoch)
            step_dir = _train_log.get_epoch_checkpoint_dir(config.checkpoint_dir, epoch)
        else:
            epoch = None
            step_dir = _train_log.get_step_checkpoint_dir(config.checkpoint_dir, config.num_train_steps, global_step)
        pretrained_dir = _train_log.get_pretrained_model_dir(step_dir)
        checkpoints_root = _train_log.get_checkpoints_dir(config.checkpoint_dir)
        checkpoints_root.mkdir(parents=True, exist_ok=True)
        tmp_ckpt_dir = checkpoints_root / f"tmp_{global_step}"

        # Remove any existing temp directory and create new one
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_pretrained = tmp_ckpt_dir / _train_log.PRETRAINED_MODEL_DIR
        tmp_training_state = tmp_ckpt_dir / _train_log.TRAINING_STATE_DIR
        tmp_pretrained.mkdir(parents=True, exist_ok=True)
        tmp_training_state.mkdir(parents=True, exist_ok=True)

        # Save model state using safetensors (handle shared tensors)
        model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.save_model(model_to_save, tmp_pretrained / "model.safetensors")

        # Save optimizer state using PyTorch format
        torch.save(optimizer.state_dict(), tmp_training_state / "optimizer.pt")

        # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "timestamp": time.time(),
        }
        torch.save(metadata, tmp_training_state / "metadata.pt")

        norm_stats = data_config.norm_stats
        if norm_stats is not None:
            _normalize.save(tmp_ckpt_dir / "assets", norm_stats)

        try:
            _train_log.save_policy_config(tmp_pretrained, config)
            _train_log.save_train_config(tmp_pretrained, config)
        except Exception:
            logging.exception("Failed to write config files into checkpoint bundle")

        # Atomically move temp directory to final location
        if step_dir.exists():
            shutil.rmtree(step_dir)
        tmp_ckpt_dir.rename(step_dir)
        _train_log.update_checkpoint_link(step_dir, _train_log.LAST_CHECKPOINT_LINK)

        if epoch is not None:
            logging.info(f"Saved checkpoint at step {global_step} (epoch {epoch}) -> {pretrained_dir}")
        else:
            logging.info(f"Saved checkpoint at step {global_step} -> {pretrained_dir}")
        logging.info(f"Checkpoint policy after step {global_step}")

        # Log checkpoint to wandb
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)
        _prune_checkpoints(config.checkpoint_dir, config.num_train_steps)


def load_checkpoint(model, optimizer, checkpoint_dir, device, *, total_steps: int | None = None):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = _train_log.list_checkpoint_steps(checkpoint_dir)
    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    step_dir = _train_log.resolve_step_dir(checkpoint_dir, latest_step, total_steps)
    pretrained_dir = _train_log.get_pretrained_model_dir(step_dir)
    training_state_dir = _train_log.get_training_state_dir(step_dir)
    # Fall back to flat step dir (legacy OpenPI layout).
    if not (pretrained_dir / "model.safetensors").exists() and (step_dir / "model.safetensors").exists():
        pretrained_dir = step_dir
        training_state_dir = step_dir
    ckpt_dir = step_dir

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")
        safetensors_path = pretrained_dir / "model.safetensors"

        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = training_state_dir / "optimizer.pt"
        if not optimizer_path.exists():
            optimizer_path = pretrained_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata_path = training_state_dir / "metadata.pt"
        if not metadata_path.exists():
            metadata_path = pretrained_dir / "metadata.pt"
        metadata = torch.load(metadata_path, map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    steps = _train_log.list_checkpoint_steps(checkpoint_dir)
    return max(steps) if steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


# ---------------------------------------------------------------------------
# 基座权重完整性硬校验（2026-09-14 华为 16 NPU π0.5 事故复盘）
# ---------------------------------------------------------------------------
# warm start 用 strict=False 是必要的：本地 vendor 的 PaliGemma 把 tied 权重挂在
# ``paligemma.model.language_model.embed_tokens.weight``，HF 的 PaliGemma 不注册该 key。
# 但 strict=False 也会把「传错 / 只传了一半」的基座静默吞掉：只含 PaliGemma 的
# ``pi05_fixed_paligemma/model.safetensors``（604 张量）相对完整 π0.5（813 张量）缺 209 个
# gemma_expert / action_in_proj / action_out_proj / time_mlp_* 张量 —— 动作专家随机初始化，
# 训练照样跑、train loss 照样降到 1e-3，只有真机评估才发现（华为效果差的根因）。
# 因此把容错收紧：缺失 key 只允许白名单，且基座必须真的含动作专家。

_BASE_MISSING_ALLOWLIST = ("language_model.embed_tokens.weight", "proprio_history_proj.")
_BASE_REQUIRED_PREFIXES = (
    "paligemma_with_expert.gemma_expert.",  # 动作专家主干
    "action_in_proj.",  # 动作/状态输入投影
    "action_out_proj.",  # 动作输出头
)


def _safetensors_keys(path: str) -> list[str]:
    """只读 safetensors 头部取 key 列表，不加载张量数据（头部一般几十 KB）。"""
    with open(path, "rb") as f:
        (head_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(head_len))
    return [k for k in header if k != "__metadata__"]


def _assert_base_complete(model_path: str, missing: list[str] | None = None) -> None:
    """校验基座确实含动作专家与动作投影，且 missing 只在白名单内，否则抛错中止训练。"""
    keys = _safetensors_keys(model_path)
    absent = [prefix for prefix in _BASE_REQUIRED_PREFIXES if not any(k.startswith(prefix) for k in keys)]
    if absent:
        raise RuntimeError(
            f"基座权重不完整：{model_path} 只有 {len(keys)} 个张量，完全不含 {absent}。"
            " 多半是误用了只含 PaliGemma 的半成品（如 pi05_fixed_paligemma），"
            " 继续训练会让动作专家随机初始化。请改用完整基座 pi05_fixed/。"
        )
    unknown = [k for k in (missing or []) if not any(allowed in k for allowed in _BASE_MISSING_ALLOWLIST)]
    if unknown:
        raise RuntimeError(
            f"基座权重缺少 {len(unknown)} 个非白名单张量（示例：{unknown[:5]}），"
            " 中止训练以免半随机初始化。"
        )
    logging.info("Base weight check OK: %s tensors, missing=%s (allowlist only)", len(keys), len(missing or []))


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
        "group_joints": round(float(dim[np.asarray(_JOINT_IDX)].mean()), 5) if dim.size >= 16 else None,
        "group_gripper": round(float(dim[np.asarray(_GRIP_IDX)].mean()), 5) if dim.size >= 16 else None,
        "dim_names": list(DIM_NAMES[: int(dim.size)]),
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
            f.write(json.dumps(rec) + "\n")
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


class ActionDimAbort(RuntimeError):
    """逐维 loss 门禁触发。训练循环应让它冒泡退出，不要吞掉。"""


DIM_NAMES = [f"L{j}" for j in range(1, 8)] + [f"R{j}" for j in range(1, 8)] + ["Lgrip", "Rgrip"]
REAL_DIM = 16

_JOINT_IDX = list(range(14))
_GRIP_IDX = [14, 15]


def _set_action_dim_layout(config) -> None:
    """interleave_grippers 时维名是 [左7|左爪|右7|右爪]，关节/夹爪分组跟着变。"""
    global DIM_NAMES, _TB_DIM_NAMES, _JOINT_IDX, _GRIP_IDX
    data = getattr(config, "data", None)
    if not bool(getattr(data, "interleave_grippers", False)):
        return
    names = [f"L{j}" for j in range(1, 8)] + ["Lgrip"] + [f"R{j}" for j in range(1, 8)] + ["Rgrip"]
    DIM_NAMES = names
    _TB_DIM_NAMES = names
    _JOINT_IDX = list(range(0, 7)) + list(range(8, 15))
    _GRIP_IDX = [7, 15]
    logging.info("action dim layout interleave names=%s", " ".join(names))


GUARD_UNTIL_STEP = 100
# 健康 run 起训单维 <1.4、max/median ≤3.1；有毒 00036 起训单维 12~15、比值 35~40。
ABS_ABORT = 5.0
RATIO_ABORT = 8.0
RATIO_FLOOR = 1.4
RATIO_MIN_MEDIAN = 0.05
PAD_ABORT = 0.1
SCALAR_ABORT = 1.0


# BEGIN_CONNECT
# 开训先读数据集 meta/info.json 的 action shape / names，再按这个宽度监控。
# 未连接时退回 16 维关节名，避免没读到数据就把监控停掉。
_PROBE_LAYOUT = {
    "connected": False,
    "n_real": REAL_DIM,
    "names": list(DIM_NAMES),
    "source": "unconnected",
    "dataset": None,
}


def _probe_reset() -> None:
    _PROBE_LAYOUT.clear()
    _PROBE_LAYOUT.update(
        {
            "connected": False,
            "n_real": REAL_DIM,
            "names": list(DIM_NAMES),
            "source": "unconnected",
            "dataset": None,
        }
    )


def _probe_n_real(model_dim: int) -> int:
    """已连接用数据集动作维；否则才看 PI05_ACTION_REAL_DIM，最后退回 16。"""
    if _PROBE_LAYOUT.get("connected"):
        n = int(_PROBE_LAYOUT["n_real"])
    else:
        env = os.environ.get("PI05_ACTION_REAL_DIM", "").strip()
        n = int(env) if env else int(REAL_DIM)
    width = int(model_dim) if model_dim else n
    if width > 0:
        n = min(n, width)
    return max(1, n)


def _probe_names(n: int) -> list:
    names = [str(x) for x in (_PROBE_LAYOUT.get("names") or [])]
    if len(names) < n:
        names = names + [f"d{i}" for i in range(len(names), n)]
    return names[:n]


def _probe_write_connect(checkpoint_dir: str, rec: dict) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, "probe_connect.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _action_feature_from_info(info: dict) -> tuple:
    feat = (info.get("features") or {}).get("action") or {}
    shape = feat.get("shape")
    if isinstance(shape, int):
        n = int(shape)
    elif isinstance(shape, (list, tuple)) and shape:
        n = int(shape[-1])
    else:
        raise ValueError("meta/info.json 没有 features.action.shape")
    if n <= 0:
        raise ValueError(f"action shape 非法：{shape}")
    raw_names = feat.get("names")
    names = None
    if isinstance(raw_names, list) and len(raw_names) == n and all(isinstance(x, str) and x for x in raw_names):
        names = [str(x) for x in raw_names]
    return n, names


def _probe_connect(dataset_dir, checkpoint_dir=None) -> dict:
    """读数据集动作维和名字，写入布局。之后的监控用这一份，不再假设 16 维关节。"""
    root = os.path.abspath(str(dataset_dir))
    info_path = os.path.join(root, "meta", "info.json")
    if not os.path.isfile(info_path):
        raise FileNotFoundError(info_path)
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    n, names = _action_feature_from_info(info)
    if names is None:
        if n == REAL_DIM:
            names = list(DIM_NAMES)
            name_source = "tongbot-16-fallback"
        else:
            names = [f"a{i}" for i in range(n)]
            name_source = "index"
    else:
        name_source = "meta/info.json"
    stats_note = None
    for rel in ("norm_stats.json", os.path.join("meta", "norm_stats.json")):
        stats_path = os.path.join(root, rel)
        if not os.path.isfile(stats_path):
            continue
        try:
            with open(stats_path, encoding="utf-8") as f:
                raw = json.load(f)
            block = raw.get("norm_stats", raw)
            actions = block.get("actions") or block.get("action") or {}
            vec = actions.get("mean") or actions.get("q01") or []
            if vec and len(vec) != n:
                stats_note = f"norm_stats 动作长度 {len(vec)} 和 info.json {n} 不一致"
        except Exception as exc:  # noqa: BLE001
            stats_note = f"norm_stats 读不了：{exc}"
        break
    rec = {
        "connected": True,
        "n_real": int(n),
        "names": names,
        "source": name_source,
        "dataset": root,
        "robot_type": info.get("robot_type"),
        "stats_note": stats_note,
    }
    _PROBE_LAYOUT.clear()
    _PROBE_LAYOUT.update(rec)
    if checkpoint_dir:
        _probe_write_connect(str(checkpoint_dir), rec)
    logging.info(
        "PROBE connect dataset=%s n_real=%s source=%s names=%s",
        root,
        n,
        name_source,
        ",".join(names),
    )
    if stats_note:
        logging.warning("PROBE connect %s", stats_note)
    return rec


def _probe_connect_dataset(config, write: bool = True) -> dict:
    """训练循环在第一步监控之前调用。各 rank 都连，只有主进程落 probe_connect.json。"""
    data = getattr(config, "data", None)
    repo = getattr(data, "repo_id", None) if data is not None else None
    assets_dir = None
    if data is not None:
        assets = getattr(data, "assets", None)
        if assets is not None:
            assets_dir = getattr(assets, "assets_dir", None)
    dataset = None
    for cand in (repo, assets_dir):
        if cand and os.path.isfile(os.path.join(str(cand), "meta", "info.json")):
            dataset = str(cand)
            break
    ckpt = getattr(config, "checkpoint_dir", None)
    ckpt_s = str(ckpt) if ckpt else None
    if dataset is None:
        err = f"repo_id={repo!r} assets_dir={assets_dir!r} 下面没有 meta/info.json"
        logging.warning("PROBE connect 失败：%s；监控退回 %s 维", err, REAL_DIM)
        rec = {
            "connected": False,
            "n_real": REAL_DIM,
            "names": list(DIM_NAMES),
            "source": "unconnected",
            "dataset": None,
            "error": err,
        }
        _probe_reset()
        if write and ckpt_s:
            _probe_write_connect(ckpt_s, rec)
        return rec
    try:
        return _probe_connect(dataset, checkpoint_dir=ckpt_s if write else None)
    except Exception as exc:  # noqa: BLE001
        logging.warning("PROBE connect 失败：%s；监控退回 %s 维", exc, REAL_DIM)
        rec = {
            "connected": False,
            "n_real": REAL_DIM,
            "names": list(DIM_NAMES),
            "source": "unconnected",
            "dataset": dataset,
            "error": str(exc),
        }
        _probe_reset()
        if write and ckpt_s:
            _probe_write_connect(ckpt_s, rec)
        return rec


# END_CONNECT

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

    n_real = _probe_n_real(arr.shape[1])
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
    names = _probe_names(n_real)
    name = names[worst] if worst < len(names) else f"d{worst}"
    scalar = None if scalar_loss is None else float(scalar_loss)

    if worst_val is not None and worst_val >= ABS_ABORT:
        codes.append("dim_abs")
        reasons.append(
            f"{name}(d{worst})={worst_val:.3f} ≥ {ABS_ABORT}，单维爆炸"
            "（stats/掩码拆开的典型形状，标量会被 pad 摊掉）"
        )

    in_window = step <= GUARD_UNTIL_STEP
    ratio_floor = float(os.environ.get("PI05_ACTION_RATIO_FLOOR", str(RATIO_FLOOR)) or RATIO_FLOOR)
    if (
        in_window
        and ratio is not None
        and ratio >= RATIO_ABORT
        and worst_val is not None
        and worst_val >= ratio_floor
    ):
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
        "dim_names": names,
        "probe_connected": bool(_PROBE_LAYOUT.get("connected")),
        "probe_source": _PROBE_LAYOUT.get("source"),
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
    lines += ["", f"## 真实动作 {len(dims)} 维 FM-MSE（batch×chunk 均值）", "", "| dim | name | loss |", "|---:|---|---:|"]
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


# ---------------------------------------------------------------------------
# TensorBoard debug log（LingBot AsyncTBWriter 同款：rank0 异步标量）
# jsonl 仍留给门禁回放；TB 给人看曲线。PI05_TB=0 可关。写失败只 warning。
# 训练 venv 经常没有 `tensorboard` 包：SummaryWriter 失败则写同格式 tfevents 回退。
# ---------------------------------------------------------------------------
_TB_WRITER = None
_TB_DIM_NAMES = [f"L{j}" for j in range(1, 8)] + [f"R{j}" for j in range(1, 8)] + ["Lgrip", "Rgrip"]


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
    if "_TB_WRITER" not in globals():
        _TB_WRITER = None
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
    if "_TB_WRITER" not in globals():
        _TB_WRITER = None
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
        real = mat[:, :16]
        dim = real.mean(axis=0)
        for name, v in zip(_TB_DIM_NAMES, dim.tolist()):
            writer.add_scalar("Action loss dim/%s" % name, float(v), step)
        writer.add_scalar("training/real_mean", float(real.mean()), step)
        writer.add_scalar("training/unpad_loss", float(real.mean()), step)
        writer.add_scalar("training/unpad_dims", float(real.shape[1]), step)
        if mat.shape[1] > 16:
            writer.add_scalar("training/pad_mean", float(mat[:, 16:].mean()), step)
        writer.add_scalar("Action loss group/joints", float(dim[np.asarray(_JOINT_IDX)].mean()), step)
        writer.add_scalar("Action loss group/gripper", float(dim[np.asarray(_GRIP_IDX)].mean()), step)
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



def _annotation_tags(raw) -> list:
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


def _mean_task_losses(infos) -> dict:
    """Mean of per-batch task losses over the log interval. Key is the task sentence."""
    acc = {}
    for info in infos or []:
        for key, value in (info.get("cat_losses") or {}).items():
            if isinstance(key, str) and key.startswith("task/"):
                acc.setdefault(key[5:], []).append(float(value))
    return {key: sum(vals) / len(vals) for key, vals in acc.items() if vals}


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
            tasks = debug_cats.get("task")
            if tasks:
                per_task = losses.detach().float().mean(dim=tuple(range(1, losses.ndim))).cpu().numpy()
                for i, name in enumerate(list(tasks)[: len(per_task)]):
                    tag = " ".join(str(name or "").split())[:240]
                    if tag:
                        buckets.setdefault("task/" + tag, []).append(float(per_task[i]))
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


def load_pytorch_weight_path(model, weight_path: str, device: str | None = None) -> None:
    """Load ``model.safetensors`` from a π0.5 weight dir.

    ``pi05_fixed`` has a tied embed_tokens key under ``paligemma.model.language_model``
    that current HF PaliGemma does not register; match eval and load non-strict.
    """
    raw = _unwrap_model(model)
    model_path = os.path.join(weight_path, "model.safetensors")
    _assert_base_complete(model_path)
    try:
        if device is not None:
            missing, unexpected = safetensors.torch.load_model(raw, model_path, strict=False, device=device)
        else:
            missing, unexpected = safetensors.torch.load_model(raw, model_path, strict=False)
        logging.info(
            "Weight load (strict=False): missing=%s unexpected=%s",
            len(missing or []),
            len(unexpected or []),
        )
        if missing:
            logging.warning("Missing weight keys (first 12): %s", list(missing)[:12])
        _assert_base_complete(model_path, missing)
        if unexpected:
            logging.info("Unexpected weight keys (first 8): %s", list(unexpected)[:8])
        return
    except TypeError:
        safetensors.torch.load_model(raw, model_path, strict=False)
        return
    except Exception:
        logging.warning("safetensors.load_model failed; remapping keys from %s", model_path, exc_info=True)

    state = safetensors.torch.load_file(model_path)
    model_state = raw.state_dict()
    remapped = {}
    skipped = 0
    for key, tensor in state.items():
        target = key
        if target not in model_state:
            alt = target.replace(".model.language_model.", ".language_model.")
            if alt in model_state:
                target = alt
        if target in model_state and tuple(model_state[target].shape) == tuple(tensor.shape):
            remapped[target] = tensor
        else:
            skipped += 1
    missing, unexpected = raw.load_state_dict(remapped, strict=False)
    logging.info(
        "Remapped weight load: used=%s skipped=%s missing=%s unexpected=%s",
        len(remapped),
        skipped,
        len(missing),
        len(unexpected),
    )


def _unwrap_model(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def _is_projector_param(n: str) -> bool:
    return (
        "action_in_proj" in n
        or "action_out_proj" in n
        or n.startswith("time_mlp")
        or ".time_mlp" in n
        or n.startswith("state_proj")
        or ".state_proj" in n
        or "action_time_mlp" in n
    )


def param_is_trainable(name: str, mode: str) -> bool:
    mode = (mode or "all").lower()
    if mode == "all":
        return True
    n = name.replace("module.", "")
    is_paligemma = "paligemma_with_expert.paligemma" in n
    is_projector = _is_projector_param(n)
    is_action = ("gemma_expert" in n) or is_projector
    if mode == "paligemma":
        return is_paligemma
    if mode == "action":
        return is_action
    if mode == "projector":
        return is_projector
    raise ValueError(
        f"unknown trainable_modules={mode!r}; expected all|paligemma|action|projector"
    )


def apply_trainable_modules(model, mode: str) -> tuple[int, int]:
    raw = _unwrap_model(model)
    n_on = n_off = 0
    on_names = []
    for name, param in raw.named_parameters():
        train = param_is_trainable(name, mode)
        param.requires_grad = train
        if train:
            n_on += param.numel()
            on_names.append(name)
        else:
            n_off += param.numel()
    if (mode or "").lower() == "projector":
        logging.info("projector trainable params: %s", on_names)
    return n_on, n_off


def build_optimizer(model, config: _config.TrainConfig):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(f"no trainable parameters for trainable_modules={config.trainable_modules}")
    return torch.optim.AdamW(
        params,
        lr=config.lr_schedule.peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )


def resolve_trainable_mode(config: _config.TrainConfig, global_step: int, steps_per_epoch: int | None) -> tuple[str, int | None]:
    stage2_step = None
    if config.stage2_trainable_modules is not None:
        if config.stage2_start_step is not None:
            stage2_step = int(config.stage2_start_step)
        elif config.stage2_start_epoch is not None:
            spe = int(steps_per_epoch or 0)
            if spe < 1:
                raise ValueError("stage2_start_epoch needs a resolved epoch schedule (num_epochs + dataset length)")
            stage2_step = int(config.stage2_start_epoch) * spe
        else:
            raise ValueError("stage2_trainable_modules requires stage2_start_step or stage2_start_epoch")
    if stage2_step is not None and global_step >= stage2_step:
        return str(config.stage2_trainable_modules), stage2_step
    return str(config.trainable_modules), stage2_step




def _finish_flow_loss(losses, real_dims):
    """Per-step FLORA reward when the batch has one; otherwise the existing mean."""
    from openpi.training.flora_weights import current_reward, weighted_flow_loss

    reward = current_reward()
    if reward is None or not hasattr(losses, "ndim") or losses.ndim != 3:
        if real_dims is None:
            return losses.mean()
        return losses[..., :real_dims].mean()
    return weighted_flow_loss(losses, reward, real_dims=real_dims)


def reduce_flow_loss(losses, mode: str):
    """Reduce elementwise flow-matching MSE.

    pi05: mean over [B, H, D], pad included.
    groot: mean over the real action dims only. Train and valid share this
    denominator. Pad gets no gradient.
    The network still predicts pi0.5 velocity u_t = noise - actions.
    """
    name = str(mode or "pi05").strip().lower().replace("-", "").replace("_", "").replace(".", "")
    if name in {"pi05", "pi0", "mean"}:
        return _finish_flow_loss(losses, None)
    if name not in {"groot", "gr00t"}:
        raise ValueError(f"flow_loss must be pi05 or groot, got {mode}")
    if not isinstance(losses, torch.Tensor) or losses.ndim != 3:
        return losses.mean()
    n_real = _probe_n_real(int(losses.shape[-1]))
    return _finish_flow_loss(losses, n_real)



def _batch_task_names(loader, n: int) -> list[str]:
    """One task sentence per scored frame. Frames with no label stay in '(unlabeled)'."""
    cats = getattr(loader, "_debug_loss_cats", None)
    raw = []
    if isinstance(cats, dict):
        got = cats.get("task")
        if isinstance(got, (list, tuple)):
            raw = list(got)
    names = []
    for i in range(int(n)):
        text = str(raw[i]).strip() if i < len(raw) else ""
        names.append(text or "(unlabeled)")
    return names


def _accumulate_task_mae(acc: dict, names: list[str], frame_abs, frame_dim, per_frame_count: int) -> None:
    """Add one batch. frame_abs is [N], frame_dim is [N, J] summed over the horizon."""
    n = int(frame_abs.shape[0])
    j = int(frame_dim.shape[-1]) if frame_dim.ndim == 2 else 0
    horizon = int(per_frame_count // j) if j else 0
    for i in range(n):
        name = names[i] if i < len(names) and str(names[i]).strip() else "(unlabeled)"
        slot = acc.setdefault(
            name, {"abs_sum": 0.0, "count": 0, "frames": 0, "dim_count": 0, "dim_abs": None}
        )
        slot["abs_sum"] += float(frame_abs[i])
        slot["count"] += int(per_frame_count)
        slot["frames"] += 1
        slot["dim_count"] += horizon
        vec = frame_dim[i].detach().float().cpu()
        if slot["dim_abs"] is None:
            slot["dim_abs"] = vec.clone()
        else:
            slot["dim_abs"] = slot["dim_abs"] + vec


def _serialize_task_mae(acc: dict) -> dict:
    out = {}
    for name, slot in acc.items():
        dim = slot["dim_abs"]
        out[str(name)] = {
            "abs_sum": float(slot["abs_sum"]),
            "count": int(slot["count"]),
            "frames": int(slot["frames"]),
            "dim_count": int(slot["dim_count"]),
            "dim_abs": None if dim is None else [float(v) for v in dim.tolist()],
        }
    return out


def _merge_task_mae(payloads) -> dict:
    """Sum per-task parts across ranks. Do not average ranks that saw different frame counts."""
    acc = {}
    for item in payloads:
        for name, rec in (item.get("tasks") or {}).items():
            slot = acc.setdefault(
                str(name), {"abs_sum": 0.0, "count": 0, "frames": 0, "dim_count": 0, "dim_abs": None}
            )
            slot["abs_sum"] += float(rec.get("abs_sum") or 0.0)
            slot["count"] += int(rec.get("count") or 0)
            slot["frames"] += int(rec.get("frames") or 0)
            slot["dim_count"] += int(rec.get("dim_count") or 0)
            vec = rec.get("dim_abs")
            if vec:
                if slot["dim_abs"] is None:
                    slot["dim_abs"] = [float(v) for v in vec]
                else:
                    slot["dim_abs"] = [a + b for a, b in zip(slot["dim_abs"], vec, strict=False)]
    return acc


def _task_mae_records(merged: dict, horizon, n_real, dim_names: list[str]) -> dict:
    records = {}
    for name, slot in sorted(merged.items()):
        count = int(slot["count"])
        if count <= 0:
            continue
        dim_count = int(slot["dim_count"])
        dim_mae = []
        if slot.get("dim_abs") and dim_count > 0:
            dim_mae = [v / dim_count for v in slot["dim_abs"][: len(dim_names)]]
        records[name] = {
            "action_mae": float(slot["abs_sum"]) / count,
            "N": int(slot["frames"]),
            "H": horizon,
            "J": n_real,
            "count": count,
            "dim_count": dim_count,
            "normalized": True,
            "units": "model_action_normalized",
            "dim_names": list(dim_names),
            "dim_mae": [round(float(v), 6) for v in dim_mae],
        }
    return records


def _action_mae_parts(pred: torch.Tensor, target: torch.Tensor, n_real: int):
    """Cowling MAE parts over real action dims.

    MAE = 1/(N·H·J) Σ |â − a|. pred/target are [N, H, D]. J is n_real.
    Padding channels past J are not scored. Returns abs_sum, count,
    per-dim abs sums [J], the per-dim count N·H, horizon, J, per-frame
    abs sums [N], and per-frame per-dim sums [N, J]. None if any scored
    element is non-finite.
    """
    j = max(1, min(int(n_real), int(pred.shape[-1]), int(target.shape[-1])))
    h = min(int(pred.shape[-2]), int(target.shape[-2]))
    err = (pred[..., :h, :j] - target[..., :h, :j]).abs()
    if not torch.isfinite(err).all():
        return None
    frame_abs = err.sum(dim=(1, 2)).detach().float().cpu()
    frame_dim = err.sum(dim=1).detach().float().cpu()
    return (
        float(err.sum()),
        int(err.numel()),
        err.sum(dim=(0, 1)),
        int(err.shape[0] * err.shape[1]),
        h,
        j,
        frame_abs,
        frame_dim,
    )


def _run_valid_action_mae(model, val_loader, device, use_ddp, is_main, step, steps_per_epoch, checkpoint_dir) -> float | None:
    """Held-out action MAE after sample_actions. Every rank enters together.

    This is not the flow-matching velocity MSE. The scored tensor stays in the
    normalized training-action space. The pooled MAE is unchanged. A second
    record splits the same absolute error by the task sentence on each frame.
    """
    was_training = model.training
    model.eval()
    raw = model.module if hasattr(model, "module") else model
    sampler = getattr(raw, "sample_actions", None)
    sampler = getattr(sampler, "_torchdynamo_orig_callable", sampler)
    num_steps = int(os.environ.get("PI05_ACTION_MAE_STEPS", "10"))
    abs_sum = 0.0
    count = 0
    frames = 0
    dim_abs = None
    dim_count = 0
    horizon = None
    n_real = None
    nonfinite = 0
    task_acc = {}
    try:
        with torch.no_grad():
            max_batches = int(os.environ.get("PI05_ACTION_MAE_MAX_BATCHES", "0") or "0")
            for batch_i, (observation, actions) in enumerate(val_loader):
                if max_batches and batch_i >= max_batches:
                    break
                observation = jax.tree.map(lambda x: x.to(device), observation)
                actions = actions.to(device=device, dtype=torch.float32)
                if sampler is None:
                    nonfinite += 1
                    continue
                cfg = getattr(raw, "config", None)
                width = int(getattr(cfg, "action_dim", actions.shape[-1]))
                h = int(getattr(cfg, "action_horizon", actions.shape[1]))
                j = _probe_n_real(min(width, int(actions.shape[-1])))
                generator = torch.Generator()
                generator.manual_seed(1_000_003 * int(step) + int(batch_i))
                noise = torch.randn((int(actions.shape[0]), h, width), generator=generator, dtype=torch.float32).to(device)
                pred = sampler(device, observation, noise=noise, num_steps=num_steps)
                pred = pred.to(dtype=torch.float32)
                exec_h = os.environ.get("PI05_ACTION_MAE_HORIZON", "").strip()
                if exec_h:
                    pred = pred[..., : int(exec_h), :]
                    actions = actions[..., : int(exec_h), :]
                parts = _action_mae_parts(pred, actions, j)
                if parts is None:
                    nonfinite += 1
                    continue
                part_sum, part_count, part_dim, part_dim_count, part_h, part_j, frame_abs, frame_dim = parts
                abs_sum += part_sum
                count += part_count
                frames += int(actions.shape[0])
                horizon = part_h if horizon is None else min(horizon, part_h)
                n_real = part_j if n_real is None else min(n_real, part_j)
                if dim_abs is None:
                    dim_abs = part_dim.detach().float().cpu()
                else:
                    dim_abs = dim_abs + part_dim.detach().float().cpu()
                dim_count += part_dim_count
                per_frame_count = int(part_count // max(int(frame_abs.shape[0]), 1))
                _accumulate_task_mae(
                    task_acc,
                    _batch_task_names(val_loader, int(frame_abs.shape[0])),
                    frame_abs,
                    frame_dim,
                    per_frame_count,
                )
    finally:
        if was_training:
            model.train()
    payload = {
        "abs_sum": abs_sum,
        "count": count,
        "frames": frames,
        "dim_abs": None if dim_abs is None else [float(v) for v in dim_abs.tolist()],
        "dim_count": dim_count,
        "horizon": horizon,
        "n_real": n_real,
        "nonfinite": nonfinite,
        "num_steps": num_steps,
        "tasks": _serialize_task_mae(task_acc),
    }
    if use_ddp and dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    abs_sum = 0.0
    count = 0
    frames = 0
    dim_abs_all = None
    dim_count = 0
    horizon = None
    n_real = None
    nonfinite = 0
    num_steps = None
    for item in gathered:
        abs_sum += float(item["abs_sum"])
        count += int(item["count"])
        frames += int(item["frames"])
        nonfinite += int(item["nonfinite"])
        if item.get("horizon") is not None:
            horizon = item["horizon"] if horizon is None else min(horizon, int(item["horizon"]))
        if item.get("n_real") is not None:
            n_real = item["n_real"] if n_real is None else min(n_real, int(item["n_real"]))
        if item.get("dim_abs"):
            vec = item["dim_abs"]
            dim_abs_all = vec if dim_abs_all is None else [a + b for a, b in zip(dim_abs_all, vec)]
        dim_count += int(item["dim_count"])
        num_steps = item.get("num_steps")
    task_merged = _merge_task_mae(gathered)
    if is_main and nonfinite:
        logging.warning("step=%s action_mae nonfinite_or_unsampled_batches=%s", step, nonfinite)
    if count <= 0:
        if is_main:
            logging.warning("step=%s action_mae skipped: empty or non-finite val sample", step)
        return None
    mae = abs_sum / count
    if not is_main:
        return mae
    dim_names = _probe_names(int(n_real or 0))
    scored_names = list(DIM_NAMES[: int(n_real or 0)])
    dim_mae = []
    if dim_abs_all and dim_count > 0:
        dim_mae = [v / dim_count for v in dim_abs_all[: len(dim_names)]]
    epoch = (step / steps_per_epoch) if steps_per_epoch else None
    task_records = _task_mae_records(task_merged, horizon, n_real, scored_names)
    task_count = sum(int(rec["count"]) for rec in task_records.values())
    task_abs = sum(float(rec["action_mae"]) * int(rec["count"]) for rec in task_records.values())
    task_split_ok = task_count == int(count) and abs(task_abs - abs_sum) <= 1e-3 * max(1.0, abs(abs_sum))
    if not task_split_ok:
        logging.warning(
            "step=%s action_mae_task split mismatch total_count=%s task_count=%s total_abs=%s task_abs=%s",
            step,
            count,
            task_count,
            abs_sum,
            task_abs,
        )
    logging.info(
        "step=%s action_mae=%.6f formula=1/(N*H*J)*sum(|a_hat-a|) N=%s H=%s J=%s num_steps=%s normalized=true epoch=%s dim=%s",
        step,
        mae,
        frames,
        horizon,
        n_real,
        num_steps,
        f"{epoch:.0f}" if epoch is not None else "?",
        json.dumps([round(v, 6) for v in dim_mae], ensure_ascii=False),
    )
    for task_name, rec in task_records.items():
        logging.info(
            "step=%s action_mae_task=%s mae=%.6f formula=1/(N*H*J)*sum(|a_hat-a|) N=%s H=%s J=%s num_steps=%s normalized=true epoch=%s",
            step,
            task_name,
            rec["action_mae"],
            rec["N"],
            rec["H"],
            rec["J"],
            num_steps,
            f"{epoch:.0f}" if epoch is not None else "?",
        )
    path = os.path.join(str(checkpoint_dir), "action_mae.jsonl")
    record = {
        "step": int(step),
        "epoch": epoch,
        "formula": "1/(N*H*J)*sum(abs(a_hat-a))",
        "action_mae": mae,
        "N": frames,
        "H": horizon,
        "J": n_real,
        "count": count,
        "num_steps": num_steps,
        "normalized": True,
        "units": "model_action_normalized",
        "sampler": "sample_actions",
        "dim_names": dim_names,
        "scored_dim_names": scored_names,
        "dim_mae": [round(v, 6) for v in dim_mae],
        "nonfinite_batches": nonfinite,
        "task_split_ok": task_split_ok,
        "tasks": {
            name: {"action_mae": round(float(rec["action_mae"]), 6), "N": int(rec["N"]), "count": int(rec["count"])}
            for name, rec in task_records.items()
        },
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    task_path = os.path.join(str(checkpoint_dir), "action_mae_by_task.jsonl")
    with open(task_path, "a", encoding="utf-8") as handle:
        for task_name, rec in task_records.items():
            row = {
                "step": int(step),
                "epoch": epoch,
                "task": task_name,
                "formula": "1/(N*H*J)*sum(abs(a_hat-a))",
                "sampler": "sample_actions",
                "num_steps": num_steps,
                "nonfinite_batches": nonfinite,
                "task_split_ok": task_split_ok,
            }
            row.update(rec)
            row["action_mae"] = round(float(rec["action_mae"]), 6)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    writer = _get_tb_writer(checkpoint_dir)
    if writer is not None:
        writer.add_scalar("validation/action_mae", mae, int(step))
        for name, value in zip(dim_names, dim_mae):
            writer.add_scalar("validation/action_mae_dim/" + name, value, int(step))
        for task_name, rec in task_records.items():
            writer.add_scalar("validation/action_mae_task/" + task_name[:120], float(rec["action_mae"]), int(step))
    return mae


def _run_valid_loss(model, val_loader, device, use_ddp, is_main, step, steps_per_epoch, checkpoint_dir, flow_loss: str = "pi05") -> float | None:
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
    dim_sum = {}
    dim_n = {}
    dim_order = []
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
                loss = reduce_flow_loss(losses, flow_loss)
                _robot_monitor.objective(losses, 'valid', step)
                _robot_monitor.sample_validation(model, observation, actions)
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
                    if not dim_order:
                        dim_order = list(gnames[:n_named])
                    for i, gname in enumerate(gnames[:n_named]):
                        dim_sum[gname] = dim_sum.get(gname, 0.0) + float(reduced[:, i].sum())
                        dim_n[gname] = dim_n.get(gname, 0) + int(reduced.shape[0])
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
        "dim_sum": dim_sum,
        "dim_n": dim_n,
        "dim_order": dim_order,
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
    dim_sums = {}
    dim_ns = {}
    dim_order_all = []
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
        for key, value in (item.get("dim_sum") or {}).items():
            dim_sums[key] = dim_sums.get(key, 0.0) + float(value)
        for key, value in (item.get("dim_n") or {}).items():
            dim_ns[key] = dim_ns.get(key, 0) + int(value)
        if not dim_order_all and item.get("dim_order"):
            dim_order_all = list(item.get("dim_order") or [])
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
    dim_loss = {key: dim_sums[key] / dim_ns[key] for key in dim_ns if dim_ns[key] > 0}
    dim_names = [name for name in dim_order_all if name in dim_loss]
    for name in dim_loss:
        if name not in dim_names:
            dim_names.append(name)
    epoch = (step / steps_per_epoch) if steps_per_epoch else None
    logging.info(
        "step=%s valid_loss=%.4f epoch=%s task_loss=%s annotation_loss=%s gripper_loss=%s dim=%s",
        step,
        vloss,
        f"{epoch:.0f}" if epoch is not None else "?",
        json.dumps({k: round(v, 4) for k, v in sorted(task_loss.items())}, ensure_ascii=False),
        json.dumps({k: round(v, 4) for k, v in sorted(annotation_loss.items())}, ensure_ascii=False),
        json.dumps({k: round(v, 4) for k, v in sorted(gripper_loss.items())}, ensure_ascii=False),
        json.dumps([round(dim_loss[name], 5) for name in dim_names], ensure_ascii=False),
    )
    path = os.path.join(str(checkpoint_dir), "valid_loss.jsonl")
    record = {
        "step": int(step),
        "epoch": epoch,
        "valid_loss": vloss,
        "task_loss": {k: round(v, 6) for k, v in sorted(task_loss.items())},
        "annotation_loss": {k: round(v, 6) for k, v in sorted(annotation_loss.items())},
        "gripper_loss": {k: round(v, 6) for k, v in sorted(gripper_loss.items())},
        "dim_names": dim_names,
        "dim_real": [round(dim_loss[name], 5) for name in dim_names],
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    writer = _get_tb_writer(checkpoint_dir)
    if writer is not None:
        writer.add_scalar("validation/action_loss", vloss, int(step))
        for key, value in task_loss.items():
            writer.add_scalar("validation/task_loss/" + key, value, int(step))
        for key, value in annotation_loss.items():
            writer.add_scalar("validation/annotation_loss/" + key, value, int(step))
        for key, value in gripper_loss.items():
            writer.add_scalar("validation/gripper_loss/" + key, value, int(step))
        for name in dim_names:
            writer.add_scalar("validation/action_dim/" + name, dim_loss[name], int(step))
    return vloss



def train_loop(config: _config.TrainConfig):
    if not globals().get('_robot_monitor_installed', False):
        import sys as _monitor_sys
        from pathlib import Path as _MonitorPath
        from robot_monitor import install as _install_monitor
        _install_monitor(_monitor_sys.modules[__name__], _MonitorPath(__file__).with_name('robot_monitor.json'))
    _set_action_dim_layout(config)
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    config = _schedule.resolve_epoch_schedule(config)
    steps_per_epoch = _schedule.steps_per_epoch_from_config(config)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name
    if not resuming:
        # For new runs, create experiment-specific checkpoint directory
        exp_checkpoint_dir = config.checkpoint_dir
        exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
    else:
        # For resume, checkpoint_dir is already set to the experiment directory
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    _probe_connect_dataset(config, write=is_main)
    _init_robot_monitor(config, device)

    # Initialize local train.log / hardware artifacts (main process only)
    resource_monitor = None
    loss_steps: list[int] = []
    loss_values: list[float] = []
    unpad_values: list[float | None] = []
    if is_main:
        _train_log.init_train_log(
            config.checkpoint_dir,
            config,
            append=resuming,
            hardware_extra={
                "framework": "pytorch",
                "world_size": int(torch.distributed.get_world_size() if use_ddp else 1),
                "local_rank": local_rank,
                "device": str(device),
                "exp_name": config.exp_name,
                "config_name": config.name,
            },
        )
        try:
            resource_monitor = _train_log.start_resource_monitor(config.checkpoint_dir)
        except Exception:
            logging.exception("Failed to start resource monitor")
        if resuming:
            loss_steps, loss_values = _train_log.load_train_loss_history(config.checkpoint_dir)
            unpad_values = _train_log.load_train_unpad_history(config.checkpoint_dir, len(loss_steps))

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    # Pass the original batch size to data loader - it will handle DDP splitting internally
    loader, data_config = build_datasets(config)

    val_loader = None
    val_ratio = float(getattr(data_config, "val_ratio", 0.0) or 0.0)  # yaml data.val_ratio; 0 skips the holdout
    if val_ratio > 0:
        val_seed = int(getattr(data_config, "val_seed", 42))
        train_ids, val_ids = _data.load_episode_split(data_config.repo_id, val_ratio, val_seed)
        if len(train_ids) + len(val_ids) < 300:
            if is_main:
                logging.info("MAE skipped: dataset_episodes=%d < 300", len(train_ids) + len(val_ids))
        else:
            n_val_batches = _data.epoch_batches_for_split(config, "val", world_size)
            if is_main:
                logging.info(
                    "VALID split val_ratio=%s seed=%s train_episodes=%s val_episodes=%s (%.2f:1) "
                    "eval_every_epoch batches/rank=%s",
                    val_ratio,
                    val_seed,
                    len(train_ids),
                    len(val_ids),
                    len(train_ids) / len(val_ids),
                    n_val_batches,
                )
            val_loader = _data.create_data_loader(
                config,
                framework="pytorch",
                shuffle=False,
                num_batches=n_val_batches,
                split="val",
                num_workers=2,
            )

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming:
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch = next(iter(sample_data_loader))
        # Convert observation and actions to torch tensors
        observation, actions = sample_batch
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        # Create sample images for wandb
        images_to_log = []
        # Get batch size from the first image tensor
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            # Concatenate all camera views horizontally for this batch item
            # Convert from NCHW to NHWC format for wandb
            img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in sample_batch["image"].values()], axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        # Clear sample batch from memory aggressively
        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader  # Also delete the sample data loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        # Update dtype to match pytorch_training_precision
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    if bool(getattr(data_config, "use_visual_memory", False)) or bool(
        getattr(data_config, "use_proprioceptive_memory", False)
    ):
        from openpi.models_pytorch.mem_attach import attach_memory

        attach_memory(
            model,
            visual=bool(data_config.use_visual_memory),
            proprio=bool(data_config.use_proprioceptive_memory),
            temporal_attention_every=int(data_config.temporal_attention_every),
            max_state_dim=int(model_cfg.action_dim),
        )
        logging.info(
            "attached memory visual=%s proprio=%s every=%s",
            data_config.use_visual_memory,
            data_config.use_proprioceptive_memory,
            data_config.temporal_attention_every,
        )

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Set memory allocation configuration
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,  # Disable for memory efficiency
            gradient_as_bucket_view=True,  # Enable for memory efficiency
            static_graph=world_size >= 8,  # Enable for 8+ GPUs
        )

    # Load weights from weight_loader if specified (for fine-tuning)
    if config.pytorch_weight_path is not None:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")
        load_pytorch_weight_path(
            model,
            config.pytorch_weight_path,
            device=str(device),
        )
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    global_step = 0
    if resuming:
        latest_step = get_latest_checkpoint_step(config.checkpoint_dir)
        if latest_step is not None:
            global_step = _read_latest_global_step(config.checkpoint_dir) or int(latest_step)

    trainable_mode, stage2_step = resolve_trainable_mode(config, global_step, steps_per_epoch)
    n_on, n_off = apply_trainable_modules(model, trainable_mode)
    logging.info(
        f"trainable_modules={trainable_mode} params_on={n_on} params_off={n_off} "
        f"stage2={config.stage2_trainable_modules} stage2_step={stage2_step}"
    )
    optim = build_optimizer(model, config)
    stage_switched = bool(
        config.stage2_trainable_modules is not None and trainable_mode == str(config.stage2_trainable_modules)
    )

    if resuming:
        global_step = load_checkpoint(
            model, optim, config.checkpoint_dir, device, total_steps=config.num_train_steps
        )
        logging.info(f"Resumed training from step {global_step}")
        trainable_mode, stage2_step = resolve_trainable_mode(config, global_step, steps_per_epoch)
        n_on, n_off = apply_trainable_modules(model, trainable_mode)
        stage_switched = bool(
            config.stage2_trainable_modules is not None and trainable_mode == str(config.stage2_trainable_modules)
        )
        logging.info(f"Post-resume freeze trainable_modules={trainable_mode} on={n_on} off={n_off}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")
        logging.info(
            f"Freeze schedule: trainable={config.trainable_modules} "
            f"stage2={config.stage2_trainable_modules} stage2_step={stage2_step}"
        )
        logging.info("Flow loss: %s", getattr(config, "flow_loss", "pi05"))

    # Training loop - iterate until we reach num_train_steps
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )

    _valid_stop = {"best": None, "best_step": None, "later": []}
    stop_training = False
    while global_step < config.num_train_steps and not stop_training:
        # Set epoch for distributed training
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        for observation, actions in loader:
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            # The unified data loader returns (observation, actions) tuple
            observation = jax.tree.map(lambda x: x.to(device), observation)  # noqa: PLW2901
            actions = actions.to(torch.float32)  # noqa: PLW2901
            actions = actions.to(device)  # noqa: PLW2901

            if (
                stage2_step is not None
                and not stage_switched
                and global_step >= stage2_step
                and config.stage2_trainable_modules is not None
            ):
                if use_ddp and dist.is_initialized():
                    dist.barrier()
                n_on, n_off = apply_trainable_modules(model, config.stage2_trainable_modules)
                optim = build_optimizer(model, config)
                stage_switched = True
                if is_main:
                    logging.info(
                        f"Stage2 switch at step={global_step}: trainable={config.stage2_trainable_modules} "
                        f"params_on={n_on} params_off={n_off}"
                    )

            # Update LR
            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)

            # Forward pass
            losses = model(observation, actions)
            # Ensure losses is a tensor and handle different return types
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)

            loss = reduce_flow_loss(losses, getattr(config, "flow_loss", "pi05"))
            _robot_monitor.check_finite(loss, global_step, 'loss')
            _robot_monitor.objective(losses, 'train', global_step)

            # per-joint × per-timestep 探针：不进反传，只取 batch 均值
            fm_probe = None
            if isinstance(losses, torch.Tensor) and losses.dim() == 3:
                with torch.no_grad():
                    fm_probe = losses.detach().float().mean(dim=0).cpu().numpy()  # [H, D]
            if fm_probe is not None:
                _guard_action_dims(
                    checkpoint_dir=config.checkpoint_dir,
                    step=global_step,
                    mat=fm_probe,
                    scalar_loss=float(loss.detach()),
                    is_main=is_main,
                    device=device,
                )

            cat_hists = {}
            cat_losses = _group_detailed_loss(
                losses if isinstance(losses, torch.Tensor) else None,
                getattr(loader, "_debug_loss_cats", None),
                data_config,
                hists_out=cat_hists,
            )
            # Backward pass
            loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")
            if global_step == 0 and is_main:
                raw_model = model.module if hasattr(model, "module") else model
                proj = getattr(raw_model, "proprio_history_proj", None)
                if proj is not None and proj.weight.grad is not None:
                    logging.info("SMOKE proprio_grad_norm=%.6f", float(proj.weight.grad.detach().float().norm()))
                elif proj is not None:
                    logging.info("SMOKE proprio_grad_norm=missing")

            # Gradient clipping
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=config.optimizer.clip_gradient_norm)

            _robot_monitor.check_finite(grad_norm, global_step, 'gradient_norm')
            if global_step % config.log_interval == 0:
                _robot_monitor.flush('train', global_step, {
                    'learning_rate': float(optim.param_groups[0]['lr']),
                    'grad_norm_local': float(grad_norm),
                    'grad_norm_scope': 'rank0 after DDP gradient synchronization'})

            # Optimizer step
            optim.step()
            optim.zero_grad(set_to_none=True)

            # Clear gradients more aggressively
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad = None

            # Collect stats
            if is_main:
                info = {
                    "loss": loss.item(),
                    "learning_rate": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                }
                if fm_probe is not None:
                    info["fm_probe"] = fm_probe
                if cat_losses:
                    info["cat_losses"] = cat_losses
                if cat_hists:
                    info["cat_hists"] = cat_hists
                infos.append(info)

            if is_main and (global_step % config.log_interval == 0) and infos:
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                logging.info(
                    _train_log.format_metrics_line(
                        global_step,
                        loss=avg_loss,
                        grad_norm=avg_grad_norm,
                        lr=avg_lr,
                        update_s=elapsed / max(1, config.log_interval),
                        epoch=(global_step / steps_per_epoch) if steps_per_epoch else None,
                    )
                )
                # Keep a human-readable summary as well.
                _task_bits = _mean_task_losses(infos)
                _task_suffix = (
                    " task_loss="
                    + json.dumps(
                        {k: round(v, 4) for k, v in sorted(_task_bits.items())},
                        ensure_ascii=False,
                    )
                    if _task_bits
                    else ""
                )
                _ann_bits = _mean_annotation_losses(infos)
                _ann_suffix = (
                    " annotation_loss="
                    + json.dumps(
                        {k: round(v, 4) for k, v in sorted(_ann_bits.items())},
                        ensure_ascii=False,
                    )
                    if _ann_bits
                    else ""
                )
                logging.info(
                    (
                        f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                        if avg_grad_norm is not None
                        else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                    )
                    + _task_suffix
                    + _ann_suffix
                )

                unpad_now = None
                probe_mats = [i["fm_probe"] for i in infos if "fm_probe" in i]
                probe_mat = None
                if probe_mats:
                    probe_mat = sum(probe_mats) / len(probe_mats)
                    real_n = min(16, int(probe_mat.shape[1]))
                    unpad_now = float(probe_mat[:, :real_n].mean())
                    _write_loss_probe(
                        config.checkpoint_dir,
                        global_step,
                        probe_mat,
                        extras=_debug_info_scalars(infos, elapsed, config.log_interval),
                    )
                _write_tb_debug(
                    checkpoint_dir=config.checkpoint_dir,
                    step=global_step,
                    infos=infos,
                    elapsed=elapsed,
                    log_interval=config.log_interval,
                )
                while len(unpad_values) < len(loss_steps):
                    unpad_values.append(None)
                while len(unpad_values) > len(loss_steps):
                    unpad_values.pop()
                while loss_steps and loss_steps[-1] >= int(global_step):
                    loss_steps.pop()
                    loss_values.pop()
                    unpad_values.pop()
                loss_steps.append(int(global_step))
                loss_values.append(float(avg_loss))
                _remember_train_point(
                    _valid_stop,
                    int(global_step),
                    float(avg_loss),
                    _mean_task_losses(infos) if "_mean_task_losses" in globals() else {},
                )
                unpad_values.append(None if unpad_now is None else float(unpad_now))
                _train_log.save_train_loss_plot(
                    config.checkpoint_dir, loss_steps, loss_values, unpad_losses=unpad_values
                )

                # Log to wandb
                if config.wandb_enabled:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            _stop_now = False
            # EARLY_STOP disabled: train until num_train_steps. Do not stop on loss change.
            smoke_steps = int(os.environ.get("PI05_SMOKE_STEPS", "0") or "0")
            epoch_due = bool(steps_per_epoch) and global_step % int(steps_per_epoch) == 0
            smoke_due = smoke_steps > 0 and global_step == smoke_steps
            if val_loader is not None and (epoch_due or smoke_due):
                _run_valid_action_mae(
                    model,
                    val_loader,
                    device,
                    use_ddp,
                    is_main,
                    global_step,
                    steps_per_epoch,
                    config.checkpoint_dir,
                )
            if smoke_due:
                if is_main:
                    logging.info("SMOKE_DONE step=%s", global_step)
                stop_training = True
                break
            # Save checkpoint using the new mechanism
            if _stop_now and is_main:
                _archive_best_checkpoint(
                    config.checkpoint_dir,
                    _valid_stop.get("best_step"),
                    config.num_train_steps,
                    steps_per_epoch=steps_per_epoch,
                )
            if _stop_now and global_step % config.save_interval != 0:
                import dataclasses as _monitor_dataclasses
                save_checkpoint(model, optim, global_step, _monitor_dataclasses.replace(config, save_interval=1), is_main, data_config)
            else:
                save_checkpoint(model, optim, global_step, config, is_main, data_config)
            if _stop_now and is_main:
                _archive_best_checkpoint(
                    config.checkpoint_dir,
                    _valid_stop.get("best_step"),
                    config.num_train_steps,
                    steps_per_epoch=steps_per_epoch,
                )
            if _stop_now:
                if use_ddp and dist.is_initialized():
                    dist.barrier()
                stop_training = True
                break

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    if 'train' in _robot_monitor.windows:
        _robot_monitor.flush('train', global_step, {'partial_window': True})
    if is_main:
        from robot_monitor import atomic_json
        from pathlib import Path
        atomic_json(Path(config.checkpoint_dir) / 'monitor_completion.json', {
            'step': global_step, 'reason': 'validation_early_stop' if stop_training else 'max_steps',
            'last_decision': _robot_monitor.last_decision})

    # Close progress bar
    if pbar is not None:
        pbar.close()

    if is_main:
        if loss_steps:
            _train_log.save_train_loss_plot(
                config.checkpoint_dir, loss_steps, loss_values, unpad_losses=unpad_values
            )
        if resource_monitor is not None:
            try:
                resource_monitor.stop()
            except Exception:
                logging.exception("Failed to stop resource monitor")
        logging.info("End of training")

    # Finish wandb run
    if is_main:
        _close_tb_writer()
    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
