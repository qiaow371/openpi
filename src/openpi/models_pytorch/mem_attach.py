"""Attach MEM visual and proprioceptive memory onto a loaded PI0Pytorch.

Weights are loaded first. The proprioceptive projection is a new linear layer
and stays randomly initialized.
"""

from __future__ import annotations

import contextvars
import math

import torch
from torch import nn

_BATCH = contextvars.ContextVar("pi05_mem_batch", default=None)


def set_batch(image_history, state_history, state_mask):
    return _BATCH.set((image_history, state_history, state_mask))


def reset_batch(token) -> None:
    _BATCH.reset(token)


def current_batch():
    return _BATCH.get()


def attach_memory(model, *, visual: bool, proprio: bool, temporal_attention_every: int, max_state_dim: int = 32) -> None:
    if not visual and not proprio:
        return
    if visual:
        from openpi.models_pytorch.memory import encode_video_with_mem

        tower = model.paligemma_with_expert.paligemma.model

        def embed(video):
            mask = getattr(model, "_mem_frame_mask", None)
            if mask is None:
                mask = torch.ones(video.shape[:2], dtype=torch.bool, device=video.device)
            tokens = encode_video_with_mem(
                tower.vision_tower.vision_model,
                video,
                mask,
                temporal_attention_every=int(temporal_attention_every),
            )
            return tower.multi_modal_projector(tokens.to(tower.multi_modal_projector.linear.weight.dtype))

        model.paligemma_with_expert.embed_image = embed
    if proprio:
        embedding = model.paligemma_with_expert.paligemma.get_input_embeddings()
        proj = nn.Linear(int(max_state_dim), embedding.embedding_dim)
        proj.to(device=embedding.weight.device, dtype=embedding.weight.dtype)
        model.add_module("proprio_history_proj", proj)
    original_prefix = model.embed_prefix
    original_forward = model.forward

    def embed_prefix(images, img_masks, lang_tokens, lang_masks):
        if not visual:
            embs, pad_masks, att_masks = original_prefix(images, img_masks, lang_tokens, lang_masks)
        else:
            embs = []
            pad_masks = []
            att_masks = []
            videos = model._mem_videos
            if len(videos) != len(images):
                raise RuntimeError(f"memory videos {len(videos)} != image slots {len(images)}")
            for video, img_mask in zip(videos, img_masks, strict=True):
                def image_embed_func(value):
                    return model.paligemma_with_expert.embed_image(value)

                img_emb = model._apply_checkpoint(image_embed_func, video)
                bsize, num_img_embs = img_emb.shape[:2]
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
                att_masks += [0] * num_img_embs
            if proprio:
                def project(value):
                    return model.proprio_history_proj(value)

                state_emb = model._apply_checkpoint(project, model._proprio_state).to(dtype=embs[0].dtype)
                embs.append(state_emb)
                pad_masks.append(model._proprio_mask)
                att_masks += [0] * state_emb.shape[1]
            def lang_embed_func(tokens):
                lang_emb = model.paligemma_with_expert.embed_language_tokens(tokens)
                return lang_emb * math.sqrt(lang_emb.shape[-1])

            lang_emb = model._apply_checkpoint(lang_embed_func, lang_tokens)
            embs.append(lang_emb)
            pad_masks.append(lang_masks)
            att_masks += [0] * lang_emb.shape[1]
            embs = torch.cat(embs, dim=1)
            pad_masks = torch.cat(pad_masks, dim=1)
            if not getattr(model, "_mem_prefix_logged", False):
                import logging
                logging.info("memory prefix tokens=%s proprio=%s", int(embs.shape[1]), bool(proprio))
                model._mem_prefix_logged = True
            att = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
            att = att[None, :].expand(pad_masks.shape[0], att.shape[0])
            return embs, pad_masks, att
        if proprio and visual:
            return embs, pad_masks, att_masks
        if proprio:
            def project(value):
                return model.proprio_history_proj(value)

            state_emb = model._apply_checkpoint(project, model._proprio_state).to(dtype=embs[0].dtype)
            # Insert the K state tokens immediately before the language block.
            lang_width = lang_masks.shape[1]
            image_width = embs.shape[1] - lang_width
            state_pad = model._proprio_mask
            pieces = [embs[:, :image_width], state_emb, embs[:, image_width:]]
            pads = [pad_masks[:, :image_width], state_pad, pad_masks[:, image_width:]]
            embs = torch.cat(pieces, dim=1)
            pad_masks = torch.cat(pads, dim=1)
            att_masks = torch.zeros(embs.shape[:2], dtype=torch.bool, device=embs.device)
            return embs, pad_masks, att_masks
        return embs, pad_masks, att_masks

    def forward(observation, actions, noise=None, time=None):
        pack = current_batch()
        if pack is None:
            raise RuntimeError("memory forward has no history batch")
        image_history, state_history, state_mask = pack
        device = actions.device
        if visual:
            if not isinstance(image_history, dict):
                raise TypeError("image_history must be a dict of camera videos")
            videos = []
            for key in observation.images:
                video = image_history[key]
                if not isinstance(video, torch.Tensor):
                    video = torch.as_tensor(video)
                video = video.to(device=device, dtype=torch.float32)
                if video.ndim != 5:
                    raise RuntimeError(f"{key} memory video rank {video.ndim}, expected (B,T,C,H,W)")
                videos.append(video)
            model._mem_videos = videos
        if state_mask is not None and not isinstance(state_mask, torch.Tensor):
            state_mask = torch.as_tensor(state_mask)
        if state_history is not None and not isinstance(state_history, torch.Tensor):
            state_history = torch.as_tensor(state_history)
        if state_mask is not None:
            state_mask = state_mask.to(device=device, dtype=torch.bool)
            model._mem_frame_mask = state_mask
        if proprio:
            model._proprio_state = state_history.to(
                device=device, dtype=model.proprio_history_proj.weight.dtype
            )
            model._proprio_mask = state_mask
        return original_forward(observation, actions, noise=noise, time=time)

    model.embed_prefix = embed_prefix
    model.forward = forward
