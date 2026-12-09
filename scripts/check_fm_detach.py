"""One-batch check: flow-matching grads stay in the action expert, FAST CE grads stay in PaliGemma."""
import dataclasses
import sys
from pathlib import Path

import jax
import torch

ROOT = Path("/workspace/openpi/cigai_train/openpi-jiangsuan")
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "packages/openpi-client/src"),
    str(ROOT / "cigia_lerobot/src"),
]

import train_from_yaml  # noqa: E402
import train_pytorch  # noqa: E402
import openpi.models_pytorch.pi0_pytorch as pi0_pytorch  # noqa: E402


def _norm(model, pred) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if param.grad is None or not pred(name):
            continue
        total += float(param.grad.detach().float().pow(2).sum())
    return total ** 0.5


def _is_paligemma(name: str) -> bool:
    return "paligemma_with_expert.paligemma" in name


def _is_expert(name: str) -> bool:
    return any(
        token in name
        for token in (
            "gemma_expert",
            "action_in_proj",
            "action_out_proj",
            "time_mlp",
            "state_proj",
        )
    )


def main() -> None:
    cfg, _framework = train_from_yaml.load_train_config(
        ROOT / "configs/train_pi05_mix112_r3_fm_detach.yaml"
    )
    cfg = dataclasses.replace(cfg, batch_size=2, num_workers=0, wandb_enabled=False)
    if not bool(getattr(cfg.model, "fm_detach_vlm", False)):
        raise SystemExit("FAIL fm_detach_vlm is not set")

    device = torch.device("cuda:0")
    object.__setattr__(cfg.model, "dtype", cfg.pytorch_training_precision)
    loader, _data_config = train_pytorch.build_datasets(cfg)
    model = pi0_pytorch.PI0Pytorch(cfg.model).to(device)
    train_pytorch.load_pytorch_weight_path(model, cfg.pytorch_weight_path, device=str(device))
    model.train()

    observation, actions = next(iter(loader))
    observation = jax.tree.map(lambda x: x.to(device) if torch.is_tensor(x) else x, observation)
    actions = actions.to(device=device, dtype=torch.float32)

    losses = model(observation, actions)
    ce = model._fast_ce_value
    if ce is None:
        raise SystemExit("FAIL missing FAST cross-entropy")

    model.zero_grad(set_to_none=True)
    losses.mean().backward(retain_graph=True)
    fm_pg = _norm(model, _is_paligemma)
    fm_ex = _norm(model, _is_expert)

    model.zero_grad(set_to_none=True)
    ce.backward()
    ce_pg = _norm(model, _is_paligemma)
    ce_ex = _norm(model, _is_expert)

    print(f"fm_paligemma={fm_pg:.3e} fm_expert={fm_ex:.3e} ce_paligemma={ce_pg:.3e} ce_expert={ce_ex:.3e}")
    ok = fm_pg < 1e-8 and fm_ex > 1e-6 and ce_pg > 1e-6 and ce_ex < 1e-8
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
