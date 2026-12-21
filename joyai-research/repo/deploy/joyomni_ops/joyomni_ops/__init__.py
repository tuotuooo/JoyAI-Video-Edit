"""Pure-PyTorch compatibility shim for JoyAI's custom CUDA operators.

This module replaces the compiled ``joyomni_ops`` extension so the official
JoyAI-Video-Edit pipeline can run in bf16/SDPA mode without nvcc, CUTLASS or
FP8 kernels. Numerical semantics follow the upstream parity tests.
"""

from typing import Optional

import torch

__all__ = [
    "fused_qk_norm_rope_3d_paired",
    "fused_norm_scale_shift",
    "rmsnorm",
    "sgl_per_token_quant_fp8",
    "fp8_scaled_mm",
    "has_fp8",
]


def rmsnorm(x, weight, eps: float = 1e-6):
    """(x / RMS(x)) * weight, fp32 accumulation, returned in x.dtype."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


def fused_norm_scale_shift(x, gamma, beta, scale, shift, norm_type, eps: float = 1e-5):
    """LayerNorm/RMSNorm followed by adaptive scale and shift.

    ``norm_type`` accepts ``"layer"``/``0`` or ``"rms"``/``1``.
    """
    xf = x.float()
    if norm_type in ("layer", 0):
        mean = xf.mean(-1, keepdim=True)
        var = (xf - mean).pow(2).mean(-1, keepdim=True)
        out = (xf - mean) * torch.rsqrt(var + eps)
    elif norm_type in ("rms", 1):
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    else:
        raise ValueError(f"unsupported norm_type: {norm_type}")

    if gamma is not None:
        out = out * gamma.float()
    if beta is not None:
        out = out + beta.float()
    if scale is not None:
        out = out * (1.0 + scale.float())
    if shift is not None:
        out = out + shift.float()
    return out.to(x.dtype)


def fused_qk_norm_rope_3d_paired(q, k, seq_len, num_heads, eps, q_weight, k_weight, cos, sin):
    """In-place RMSNorm + 3D RoPE for q/k shaped [B, seq_len*num_heads, head_dim]."""
    bsz, merged, head_dim = q.shape
    if k.shape != q.shape:
        raise ValueError(f"q/k shape mismatch: {q.shape} vs {k.shape}")
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")

    c = cos.float().to(q.device)
    s = sin.float().to(q.device)
    while c.dim() > 2:
        if c.shape[0] != 1:
            raise ValueError(f"unexpected cos shape: {tuple(c.shape)}")
        c = c.squeeze(0)
        s = s.squeeze(0)
    if c.shape[-1] == head_dim:
        c = c[..., ::2]
        s = s[..., ::2]
    c = c.view(seq_len, 1, head_dim // 2)
    s = s.view(seq_len, 1, head_dim // 2)

    def apply(x, w):
        xf = x.float().view(bsz, seq_len, num_heads, head_dim)
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        xn = xn * w.float().to(x.device)
        x1, x2 = xn[..., 0::2], xn[..., 1::2]
        out = torch.empty_like(xn)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out.view(bsz, merged, head_dim).to(x.dtype)

    q.copy_(apply(q, q_weight))
    k.copy_(apply(k, k_weight))


def has_fp8() -> bool:
    return False


def sgl_per_token_quant_fp8(input, output_q, output_s):
    raise RuntimeError(
        "FP8 is disabled in the compatibility shim. "
        "Set JOYOMNI_FP8_IMG=0 and JOYOMNI_FP8_TXT=0."
    )


def fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias: Optional[torch.Tensor] = None):
    raise RuntimeError(
        "FP8 GEMM is unavailable in the compatibility shim. "
        "Set JOYOMNI_FP8_IMG=0 and JOYOMNI_FP8_TXT=0 to use bf16 Linears."
    )
