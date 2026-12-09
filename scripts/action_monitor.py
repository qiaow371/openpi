"""Shared action-monitor policy for original π0.5 training entry points."""
import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GuardSettings:
    needed: bool = True
    scalar_observe_steps: int = 0
    stop_on_scalar: bool = False
    ratio_consecutive_steps: int = 3
    _ratio_step: int = field(default=-1, init=False, repr=False, compare=False)
    _ratio_dim: int = field(default=-1, init=False, repr=False, compare=False)
    _ratio_count: int = field(default=0, init=False, repr=False, compare=False)

    def filter_ratio(self, result, step):
        """One instance per training invocation and rank, shared across optimizer steps."""
        codes = result["codes"]
        if "dim_ratio" not in codes:
            self._ratio_count = 0
            return
        dim = result["worst_dim"]
        if self._ratio_dim != dim or step not in (self._ratio_step, self._ratio_step + 1):
            self._ratio_count = 0
        if self._ratio_count == 0 or step != self._ratio_step:
            self._ratio_count += 1
        self._ratio_step, self._ratio_dim = step, dim
        result["ratio_streak"] = self._ratio_count
        result["ratio_consecutive_steps"] = self.ratio_consecutive_steps
        index = codes.index("dim_ratio")
        if self._ratio_count >= self.ratio_consecutive_steps:
            result["reasons"][index] += f" ({self._ratio_count} consecutive steps)"
            return
        reason = result["reasons"].pop(index)
        codes.pop(index)
        result["abort"] = bool(codes)
        logging.warning("ACTION-DIM OBSERVE rank=%s step=%d dim=%d streak=%d/%d %s",
                        os.getenv("RANK", "0"), step, dim, self._ratio_count, self.ratio_consecutive_steps, reason)


def settings_for(config):
    import yaml

    options = getattr(config, "action_dim_guard", None)
    if not isinstance(options, dict):
        options = vars(options) if options is not None else {}
    path = os.environ.get("OPENPI_TRAIN_YAML")
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        options = {**options, **raw.get("action_dim_guard", {})}
    needed = options.get("needed", True)
    steps = options.get("scalar_observe_steps", GuardSettings.scalar_observe_steps)
    stop_on_scalar = options.get("stop_on_scalar", GuardSettings.stop_on_scalar)
    ratio_steps = options.get("ratio_consecutive_steps", GuardSettings.ratio_consecutive_steps)
    if type(ratio_steps) is not int or ratio_steps < 1:
        raise ValueError(f"ratio_consecutive_steps must be a positive integer, got {ratio_steps!r}")
    if type(stop_on_scalar) is not bool or type(needed) is not bool or type(steps) is not int or steps < 0:
        raise ValueError(f"Invalid action_dim_guard settings: {options}")
    if stop_on_scalar:
        logging.warning("Ignoring legacy stop_on_scalar=true: finite scalar loss is observation-only")
    enabled = os.environ.get("PI05_ACTION_DIM_GUARD", "1").strip().lower() not in ("0", "false", "off", "no")
    memory = any(getattr(config.data, key, False) for key in ("use_visual_memory", "use_proprioceptive_memory"))
    return GuardSettings(needed and enabled and getattr(config.model, "pi05", False) and not memory,
                         steps, False, ratio_steps)


def monitor_units(names, units, explicit):
    """Keep supplied physical units only when the channel mapping is known."""
    if units is None or len(units) == len(names):
        return units
    interleaved = [f"L{i}" for i in range(1, 8)] + ["Lgrip"] + [f"R{i}" for i in range(1, 8)] + ["Rgrip"]
    if list(names) == interleaved + ["left_shoulder", "right_shoulder"] and len(units) == 16:
        return list(units) + ["rad", "rad"]
    if explicit:
        raise ValueError(f"Monitor has {len(units)} physical units for {len(names)} action channels")
    logging.warning("No matching default physical units for %d action channels", len(names))
    return None


def apply_scalar_window(result, step, scalar, settings):
    """Apply the run's stop policy before synchronizing the failing ranks."""
    if scalar is not None and not math.isfinite(float(scalar)):
        if not any(code in result["codes"] for code in ("nan", "nonfinite_scalar")):
            result["codes"].append("nan")
            result["reasons"].append("nonfinite scalar loss")
        result["abort"] = True
        return
    if "scalar_cold" in result["codes"]:
        index = result["codes"].index("scalar_cold")
        result["reasons"].pop(index)
        result["codes"].pop(index)
        result["abort"] = bool(result["codes"])
        result["observed_scalar_loss"] = float(scalar)
        logging.info("ACTION-DIM OBSERVE rank=%s step=%d scalar_loss=%.6g", os.getenv("RANK", "0"), step, scalar)
    settings.filter_ratio(result, step)


def triggering_report(result, mat, device):
    """One collective per healthy step. On abort report the first failing rank and its matrix."""
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        if not result["abort"]:
            return None
        return dict(result, abort_rank=0, abort_ranks=[0]), mat
    rank, world = dist.get_rank(), dist.get_world_size()
    device = "cpu" if dist.get_backend() == "gloo" else device
    flags = torch.zeros(world, device=device, dtype=torch.int32)
    flags[rank] = int(result["abort"])
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    ranks = [i for i, flag in enumerate(flags.cpu().tolist()) if flag]
    if not ranks:
        return None
    src = ranks[0]
    # Explicit device works with Gloo, NCCL and HCCL. Avoid pickle/object collectives.
    payload = json.dumps([result, mat.tolist()]).encode() if rank == src else b""
    length = torch.tensor([len(payload)], dtype=torch.int32, device=device)
    dist.broadcast(length, src)
    buf = (torch.tensor(list(payload), dtype=torch.uint8, device=device) if rank == src
           else torch.empty(int(length.item()), dtype=torch.uint8, device=device))
    dist.broadcast(buf, src)
    report, matrix = json.loads(bytes(buf.cpu().tolist()))
    return dict(report, abort_rank=src, abort_ranks=ranks), matrix
