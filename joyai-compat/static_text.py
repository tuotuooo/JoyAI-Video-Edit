"""Static text-stream KV cache ("JOYOMNI_STATIC_TEXT").

Bold approximate optimisation: the DiT runs a joint img+txt double-stream; the
txt branch costs roughly half of every denoise forward.  Here the txt K/V of
each layer is computed ONCE per (timestep, prompt) from the prompt embeddings
(without letting the txt stream be updated by attention), cached, and every
denoise forward then skips the whole txt stream and simply appends the cached
txt keys/values to the attention keys.  Exact-equivalent when the txt hidden
states were static; in practice it freezes text self-adaptation to the video.

Used by ``xvideo.serving.joyomni_streaming`` and ``graph_runner`` when the env
switch is on.  Falls back cleanly (returns None) if anything is unavailable.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def static_text_enabled() -> bool:
    return os.environ.get("JOYOMNI_STATIC_TEXT", "0").strip().lower() in {"1", "true", "yes", "on"}


@torch.no_grad()
def set_static_text_step(transformer, layer_kv) -> None:
    """Attach (layer_kv) or clear (None) the cached txt K/V on every block."""
    for i, block in enumerate(transformer.double_blocks):
        block._static_txt_kv = None if layer_kv is None else layer_kv[i]


@torch.no_grad()
def build_static_text_kv(transformer, encoder_hidden_states: torch.Tensor, timesteps) -> list:
    """Return list (per timestep) of per-layer (txt_k, txt_v) tensors.

    Mirrors the txt branch of ``MMDoubleStreamBlock.forward`` up to the k/v
    norms; txt hidden states are *not* updated by attention across layers.
    """
    from xvideo.models.dit import dit as dit_mod

    tf = transformer
    sfo = dit_mod._sgl_fused
    device = encoder_hidden_states.device
    blocks = list(tf.double_blocks)

    # Make sure the FP8 twins exist for the txt linears (idempotent; same as
    # the block's lazy install on first forward).
    for b in blocks:
        dit_mod._maybe_install_fp8_stream(b, "txt")
    fp8_txt = [dit_mod._fp8_stream_enabled(b, "txt") for b in blocks]

    steps: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    for t in timesteps:
        ts = t.detach() if isinstance(t, torch.Tensor) else torch.tensor(float(t))
        ts = ts.to(device=device)
        if ts.ndim == 0:
            ts = ts.reshape(1)
        vec, txt = tf.condition_embedder(ts, encoder_hidden_states)
        vec = vec.unflatten(-1, (dit_mod.NUM_MODULATION_CHUNKS, -1))
        layer_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, b in enumerate(blocks):
            (_s1, sc1, _g1, _s2, _sc2, _g2) = b.txt_mod(vec)
            x = sfo.fused_layernorm_modulate(
                txt,
                shift=_s1,
                scale=sc1,
                weight=b.txt_norm1.weight if b.txt_norm1.elementwise_affine else None,
                bias=b.txt_norm1.bias if b.txt_norm1.elementwise_affine else None,
                eps=b.txt_norm1.eps,
            )
            qkv = b._fp8_txt_attn_qkv(x) if fp8_txt[i] else b.txt_attn_qkv(x)
            _, txt_k, txt_v = qkv.view(qkv.shape[0], qkv.shape[1], 3, b.heads_num, -1).unbind(2)
            txt_k = b.txt_attn_k_norm(txt_k).to(txt_v.dtype)
            layer_kv.append((txt_k.contiguous(), txt_v.contiguous()))
        steps.append(layer_kv)
    return steps
