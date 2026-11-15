"""Auxiliary depth loss for DepthEncoder.

Matches the student objective in Depth Anything V2 (LiheYoung/Depth-Anything-V2),
which follows MiDaS: a scale-and-shift-invariant L1 plus a gradient-matching term.

    L = L_ssi + grad_weight * L_gm

The head only turns token features into a depth map so this loss can reach the
transformer. It is not a pretrained depth model.
"""

from __future__ import annotations

import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.shared import array_typing as at


def scale_shift_gradient_loss(
    pred: at.Float[at.Array, "b h w"],
    target: at.Float[at.Array, "b h w"],
    mask: at.Float[at.Array, "b h w"],
    *,
    grad_weight: float = 0.5,
    eps: float = 1e-6,
) -> at.Float[at.Array, ""]:
    """Per-image scale-shift alignment, then L1 and gradient matching.

    ``mask`` is 1 on valid pixels. An image with no valid pixels contributes 0.
    """
    pred = pred.astype(jnp.float32)
    target = target.astype(jnp.float32)
    mask = mask.astype(jnp.float32)

    def one(pred_i, target_i, mask_i):
        weight = mask_i.reshape(-1)
        x = pred_i.reshape(-1)
        y = target_i.reshape(-1)
        count = jnp.sum(weight)
        safe = count > 0
        xw = x * weight
        a00 = jnp.sum(xw * x)
        a01 = jnp.sum(xw)
        a11 = count
        b0 = jnp.sum(xw * y)
        b1 = jnp.sum(weight * y)
        det = a00 * a11 - a01 * a01
        scale = (a11 * b0 - a01 * b1) / (det + eps)
        shift = (-a01 * b0 + a00 * b1) / (det + eps)
        aligned = scale * pred_i + shift
        ssi = jnp.sum(jnp.abs(aligned - target_i) * mask_i) / jnp.maximum(count, 1.0)

        diff_x = aligned[:, 1:] - aligned[:, :-1]
        tgt_x = target_i[:, 1:] - target_i[:, :-1]
        mask_x = mask_i[:, 1:] * mask_i[:, :-1]
        diff_y = aligned[1:, :] - aligned[:-1, :]
        tgt_y = target_i[1:, :] - target_i[:-1, :]
        mask_y = mask_i[1:, :] * mask_i[:-1, :]
        grad_count = jnp.sum(mask_x) + jnp.sum(mask_y)
        gm = (jnp.sum(jnp.abs(diff_x - tgt_x) * mask_x) + jnp.sum(jnp.abs(diff_y - tgt_y) * mask_y)) / jnp.maximum(
            grad_count, 1.0
        )
        return jnp.where(safe, ssi + grad_weight * gm, 0.0)

    return jnp.mean(jax.vmap(one)(pred, target, mask))


class DepthAuxHead(nnx.Module):
    """Project depth tokens to a dense map so the MiDaS losses have a target grid."""

    def __init__(self, input_dim: int, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(input_dim, 128, rngs=rngs)
        self.fc2 = nnx.Linear(128, 32, rngs=rngs)
        self.fc3 = nnx.Linear(32, 1, rngs=rngs)

    def __call__(self, tokens: at.Float[at.Array, "b n d"], out_h: int, out_w: int) -> at.Float[at.Array, "b h w"]:
        batch, count, _ = tokens.shape
        grid = int(math.isqrt(int(count)))
        if grid * grid != int(count):
            raise ValueError(f"depth aux expects a square token grid, got {count} tokens")
        hidden = jax.nn.gelu(self.fc1(tokens))
        hidden = hidden.reshape(batch, grid, grid, hidden.shape[-1])
        mid = grid * 4
        hidden = jax.image.resize(hidden, (batch, mid, mid, hidden.shape[-1]), method="bilinear")
        hidden = jax.nn.gelu(self.fc2(hidden))
        hidden = jax.image.resize(hidden, (batch, out_h, out_w, hidden.shape[-1]), method="bilinear")
        return self.fc3(hidden)[..., 0]
