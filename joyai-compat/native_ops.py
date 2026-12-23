"""Native ATen / cuBLASLt implementations replacing JoyAI's compiled ``joyomni_ops``.

Every function here maps onto fused PyTorch CUDA kernels already present in the
Windows-ARM64 runtime (no nvcc, no CUTLASS):

  * ``fused_layernorm_modulate`` -> ``F.layer_norm`` + ``addcmul``
  * ``fused_qk_norm_rope_3d``    -> ``F.rms_norm`` + pairwise rotation kernels
  * ``rmsnorm_qk_bf16``          -> ``F.rms_norm``
  * ``NativeFp8Linear``          -> ``torch._scaled_mm`` (cuBLASLt FP8 GEMM)

Enabled by ``JOYOMNI_NATIVE_OPS=1`` (default). Set to ``0`` to fall back to the
pure-Python shim under ``shim/joyomni_ops``.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import fused_kernels as _fk
except Exception as _fk_exc:  # noqa: BLE001
    _fk = None
    print(f"[compat] fused_kernels unavailable: {_fk_exc!r}", flush=True)

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def native_ops_enabled() -> bool:
    return os.environ.get("JOYOMNI_NATIVE_OPS", "1").strip().lower() in {"1", "true", "yes", "on"}


def native_fp8_enabled() -> bool:
    return os.environ.get("JOYOMNI_NATIVE_FP8", "1").strip().lower() in {"1", "true", "yes", "on"}


def fp8_static_enabled() -> bool:
    """Optional mode: skip per-call dynamic activation quantisation.

    e4m3fn casts saturate to +/-448 on this CUDA build and fp8 relative
    precision is scale-invariant, so a plain ``x.to(float8_e4m3fn)`` cast is
    numerically equivalent for activations well inside the range (measured
    cosine 0.99929 vs bf16, identical to dynamic scaling).  A/B streaming
    benchmark showed no measurable speedup (6.42 vs 6.84 fps, within noise), so
    it stays OFF by default; set JOYOMNI_FP8_STATIC=1 to trade the clipping
    safety margin for one fewer kernel per linear.
    """
    return os.environ.get("JOYOMNI_FP8_STATIC", "0").strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def fused_layernorm_modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """LayerNorm(x) * (1 + scale) + shift using native kernels.

    First tries the hand-written NVRTC single-pass kernel (one read + one
    write, modulation broadcast per batch); falls back to F.layer_norm +
    addcmul when shapes/dtypes are outside the specialised path.
    """
    if _fk is not None:
        out = _fk.fused_ln_mod_bf16(x, shift, scale, weight, bias, eps)
        if out is not None:
            return out
    D = x.shape[-1]
    ln = F.layer_norm(x, (D,), weight, bias, eps)
    if scale is None and shift is None:
        return ln
    if scale is None:
        out = ln
        shift_b = shift
    else:
        if scale.dim() == 2 and ln.dim() == 3:
            scale = scale.unsqueeze(1)
        scale = scale + 1.0
        if shift is None:
            return torch.addcmul(ln, ln, scale)
        if shift.dim() == 2 and ln.dim() == 3:
            shift = shift.unsqueeze(1)
        # shift + ln * (1 + scale): single kernel, broadcast over the token dim
        return torch.addcmul(shift, ln, scale)
    if shift_b is not None:
        if shift_b.dim() == 2 and out.dim() == 3:
            shift_b = shift_b.unsqueeze(1)
        out = out + shift_b
    return out


def apply_rotary_emb(x: torch.Tensor, freqs_cis) -> torch.Tensor:
    """bf16-native replacement for ``xvideo.models.dit.rope.apply_rotary_emb``.

    The upstream version upcasts the whole tensor to fp32 and builds a
    ``rotate_half`` copy; this version keeps bf16 and uses the fused pair
    rotation kernels. Used by the cached-KV read path (every layer, every
    denoise step) and by the CUDA-graph KV commit.
    """
    if _fk is not None:
        out = _fk.fused_rotate_bf16(x, freqs_cis)
        if out is not None:
            return out
    cos, sin = freqs_cis
    L, D = x.shape[1], x.shape[-1]
    cos = _squeeze_table(cos, L, D)
    sin = _squeeze_table(sin, L, D)
    cos = cos.to(device=x.device, dtype=x.dtype)[..., ::2].contiguous().unsqueeze(1)
    sin = sin.to(device=x.device, dtype=x.dtype)[..., ::2].contiguous().unsqueeze(1)
    return _rope_rotate(x, cos, sin)


def _squeeze_table(t: torch.Tensor, L: int, D: int) -> torch.Tensor:
    """Normalise rope tables of shape [1, L, D] / [L, 1, D] / [1, L, 1, D] to [L, D]."""
    while t.dim() > 2:
        if t.shape[0] == 1:
            t = t.squeeze(0)
        elif t.shape[1] == 1:
            t = t.squeeze(1)
        else:
            raise ValueError(f"unexpected rope table shape {tuple(t.shape)}")
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.shape[0] != L:
        raise ValueError(f"rope table length {t.shape[0]} != seq_len {L}")
    return t


def rmsnorm_qk_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dim (bf16), native fused kernel."""
    D = x.shape[-1]
    return F.rms_norm(x, (D,), weight, eps)


def _rmsnorm_module_forward(self, x: torch.Tensor) -> torch.Tensor:
    D = x.shape[-1]
    weight = self.weight if hasattr(self, "weight") else None
    return F.rms_norm(x, (D,), weight, self.eps)


# --------------------------------------------------------------------------- #
# RoPE tables + application
# --------------------------------------------------------------------------- #
def _prep_rope_tables(freqs_cis, device, dtype):
    cos, sin = freqs_cis
    while cos.dim() > 2:
        if cos.shape[0] != 1:
            raise ValueError(f"unexpected cos shape: {tuple(cos.shape)}")
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)
    D = cos.shape[-1]
    cos = cos.to(device=device, dtype=dtype)
    sin = sin.to(device=device, dtype=dtype)
    return cos, sin


def _rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved (real, imag) pairs of ``x`` ([B, L, H, D]) by (cos, sin).

    ``cos``/``sin`` are half-width tables shaped [L, 1, D/2] (broadcast over B, H):
    out[..., 2k]   = x[..., 2k]   * cos[k] - x[..., 2k+1] * sin[k]
    out[..., 2k+1] = x[..., 2k+1] * cos[k] + x[..., 2k]   * sin[k]

    Writes the two halves straight into strided views of one output buffer
    (4 kernels, no stack/copy pass).
    """
    B, L, H, D = x.shape
    xr = x.reshape(B, L, H, D // 2, 2)
    a = xr[..., 0]
    b = xr[..., 1]
    out = torch.empty_like(x)
    orr = out.view(B, L, H, D // 2, 2)
    oe = orr[..., 0]
    oo = orr[..., 1]
    torch.mul(a, cos, out=oe)
    oe.addcmul_(b, sin, value=-1.0)
    torch.mul(b, cos, out=oo)
    oo.addcmul_(a, sin, value=1.0)
    return out


def fused_qk_norm_rope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    freqs_cis,
    *,
    eps: float = 1e-6,
):
    """RMSNorm on head_dim followed by interleaved 3D RoPE for q and k."""
    B, L, H, D = q.shape
    if q.dtype != torch.bfloat16:
        raise RuntimeError(f"fused_qk_norm_rope_3d requires bf16 q/k, got {q.dtype}")

    if _fk is not None and _fk.fused_qk_norm_rope_bf16(
        q, k, q_norm_weight, k_norm_weight, freqs_cis, eps
    ):
        # single warp-per-head kernel, in-place on the strided q/k views
        return q, k

    cos, sin = _prep_rope_tables(freqs_cis, q.device, q.dtype)
    if cos.shape[-1] == D:
        # Full-width table (repeat_interleave): take one entry per pair.
        cos = cos[..., ::2]
        sin = sin[..., ::2]
    if cos.shape[0] != L:
        raise ValueError(f"rope table length {cos.shape[0]} does not match seq_len {L}")
    cos = cos.unsqueeze(1) if cos.dim() == 2 else cos  # [L, 1, D/2] broadcasts over B, H
    sin = sin.unsqueeze(1) if sin.dim() == 2 else sin

    qn = F.rms_norm(q, (D,), q_norm_weight, eps)
    kn = F.rms_norm(k, (D,), k_norm_weight, eps)
    return _rope_rotate(qn, cos, sin), _rope_rotate(kn, cos, sin)


def fused_qk_norm_rope_v_scatter(
    qkv: torch.Tensor,
    q_dst: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    freqs_cis,
    *,
    eps: float = 1e-6,
) -> bool:
    """Bit-exact single-pass QKV split + QK RMSNorm/RoPE into fused KV planes."""
    if _fk is not None and _fk.fused_qk_norm_rope_v_scatter_bf16(
        qkv, q_dst, k_dst, v_dst, q_norm_weight, k_norm_weight, freqs_cis, eps
    ):
        return True
    return False


# --------------------------------------------------------------------------- #
# Native FP8 linear (cuBLASLt via torch._scaled_mm)
# --------------------------------------------------------------------------- #
class NativeFp8Linear(nn.Module):
    """Drop-in replacement for ``xvideo.models.dit.fp8_linear.Fp8Linear``.

    Layout matches the upstream class (weight stored as (K, N) column-major so
    ``torch._scaled_mm`` can consume it directly), but uses per-tensor scales:
    rowwise/per-channel scaling through ``_scaled_mm`` is rejected on sm_121 in
    this ARM64 build ("Rowwise scaling is not currently supported on your device").
    """

    def __init__(self, weight_fp8: torch.Tensor, weight_scale: torch.Tensor,
                 bias: Optional[torch.Tensor], out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.register_buffer("weight_fp8", weight_fp8, persistent=False)
        self.register_buffer("weight_scale", weight_scale.reshape(1).to(torch.float32), persistent=False)
        self.register_buffer("_unit_scale", torch.ones(1, dtype=torch.float32, device=weight_fp8.device), persistent=False)
        self._static = fp8_static_enabled()
        if bias is not None:
            self.register_buffer("bias", bias.contiguous(), persistent=False)
        else:
            self.bias = None
        self.out_dtype = out_dtype
        K, N = weight_fp8.shape
        self.in_features = K
        self.out_features = N

    @classmethod
    def from_linear(cls, lin: nn.Linear, out_dtype: torch.dtype = torch.bfloat16) -> "NativeFp8Linear":
        w = lin.weight.data  # (N, K) bf16
        w_bf = w.to(torch.bfloat16)
        amax = w_bf.abs().amax().float().clamp_min(1e-8)
        scale = (amax / FP8_MAX).reshape(1).to(torch.float32)
        inv = (1.0 / scale).to(torch.float32)
        w_q = ((w_bf.float() * inv).clamp(-FP8_MAX, FP8_MAX)).to(FP8_DTYPE)  # (N, K) contiguous
        b = lin.bias.data.to(dtype=out_dtype) if lin.bias is not None else None
        # (N, K).t() -> (K, N) with stride (1, K): column-major, what _scaled_mm wants.
        return cls(w_q.t(), scale, b, out_dtype=out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        if self._static:
            # one saturating cast kernel; activations are well inside +/-448
            x_q = x_2d.to(FP8_DTYPE)
            y = torch._scaled_mm(
                x_q, self.weight_fp8,
                scale_a=self._unit_scale, scale_b=self.weight_scale,
                bias=self.bias, out_dtype=self.out_dtype,
            )
            return y.reshape(*orig_shape[:-1], self.out_features)
        # max|x| in one reduction kernel (inf-norm avoids materialising |x|)
        amax = torch.linalg.vector_norm(x_2d, ord=float("inf")).float().clamp_min(1e-8)
        a_scale = (amax / FP8_MAX).reshape(1)
        scale_bf = (amax / FP8_MAX).to(x_2d.dtype)
        # fused divide-and-cast straight into the fp8 buffer (one TensorIterator kernel)
        x_q = torch.empty(x_2d.shape, dtype=FP8_DTYPE, device=x_2d.device)
        torch.div(x_2d, scale_bf, out=x_q)
        y = torch._scaled_mm(
            x_q, self.weight_fp8,
            scale_a=a_scale, scale_b=self.weight_scale,
            bias=self.bias, out_dtype=self.out_dtype,
        )
        return y.reshape(*orig_shape[:-1], self.out_features)


def fused_add_gate(
    residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """residual + x * gate, gate broadcast per token; fused single-pass kernel."""
    g = gate
    if g.dim() == 3 and g.shape[1] == 1:
        g = g.squeeze(1)
    if _fk is not None:
        out = _fk.fused_add_gate_bf16(residual, x, g)
        if out is not None:
            return out
    return torch.addcmul(residual, x, gate.unsqueeze(1))


# --------------------------------------------------------------------------- #
# Installation
# --------------------------------------------------------------------------- #
def install() -> None:
    """Patch JoyAI's sgl_fused_ops + fp8_linear to use the native implementations."""
    if not native_ops_enabled():
        print("[compat] native ops disabled -> pure-Python joyomni_ops shim")
        return

    from xvideo.models.dit import sgl_fused_ops as sfo
    from xvideo.models.dit import dit as dit_mod
    from xvideo.models.dit import fp8_linear as fp8_mod
    from xvideo.models.dit import rope as rope_mod
    from xvideo.serving import graph_runner as graph_mod

    sfo.fused_layernorm_modulate = fused_layernorm_modulate
    sfo.fused_qk_norm_rope_3d = fused_qk_norm_rope_3d
    sfo.rmsnorm_qk_bf16 = rmsnorm_qk_bf16
    sfo.fused_add_gate = fused_add_gate
    sfo.fused_qk_norm_rope_v_scatter = fused_qk_norm_rope_v_scatter

    # module-level imports bypass sgl_fused_ops: patch every binding of apply_rotary_emb
    rope_mod.apply_rotary_emb = apply_rotary_emb
    dit_mod.apply_rotary_emb = apply_rotary_emb
    graph_mod.apply_rotary_emb = apply_rotary_emb
    dit_mod.RMSNorm.forward = _rmsnorm_module_forward

    if native_fp8_enabled():
        fp8_mod.Fp8Linear = NativeFp8Linear

    print(
        "[compat] native ops installed (layer_norm/rms_norm/addcmul + "
        f"_scaled_mm fp8={'on' if native_fp8_enabled() else 'off'})",
        flush=True,
    )
