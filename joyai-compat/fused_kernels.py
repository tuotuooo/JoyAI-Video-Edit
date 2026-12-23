"""Hand-written CUDA kernels JIT-compiled at runtime via NVRTC.

These replace chains of small ATen kernels in JoyAI's DiT with single-pass,
fused CUDA C++ kernels (no nvcc / no Triton / no CUTLASS needed on this
Windows-ARM64 box -- NVRTC + the CUDA driver API are shipped in torch/lib).

Kernels:
  * ``ln_mod_4096``      LayerNorm(D=4096) + affine + adaLN scale/shift in ONE
                         pass.  Reads x once, writes y once, keeps the 16
                         bf16 values per thread in registers across both
                         reductions.  Replaces F.layer_norm + addcmul
                         (which read/wrote x three extra times and took the
                         slow broadcast path for the [B, D] modulation).
  * ``qk_norm_rope_128`` per-head RMSNorm + interleaved 3D RoPE (head_dim=128)
                         in ONE warp-per-head kernel (same algorithm as the
                         upstream C++ extension, instrumented for strided
                         q/k views so no .contiguous() copies are needed).
                         Reads the fp32/bf16 cos/sin tables directly (stride
                         aware), so no per-layer table slicing/casting.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from nvrtc_rt import NvrtcModule

CUDA_SRC = r"""
struct alignas(16) Vec8 { unsigned int w[4]; };
struct alignas(8) Vec4 { unsigned int a, b; };

__device__ __forceinline__ float bf2f(unsigned short h) {
    float f;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f2bf(float f) {
    unsigned short o;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(f));
    return o;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float load_cs(const void* p, int is_fp32, int idx) {
    if (is_fp32) return reinterpret_cast<const float*>(p)[idx];
    return bf2f(reinterpret_cast<const unsigned short*>(p)[idx]);
}

// One block (256 threads) per row, D = 4096.  Each thread owns 16 elements
// (two 16-byte vectors), kept in registers between the mean and variance
// passes.  scale/shift are broadcast per batch: [B, D], batch = row / seq.
extern "C" __global__ void ln_mod_4096(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    const unsigned short* __restrict__ gamma,
    const unsigned short* __restrict__ beta,
    const unsigned short* __restrict__ scale,
    const unsigned short* __restrict__ shift,
    int seq, float eps)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const long base_v = (long)row * 512L;
    const Vec8* xv = reinterpret_cast<const Vec8*>(x) + base_v;
    Vec8* yv = reinterpret_cast<Vec8*>(y) + base_v;

    float vals[16];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        Vec8 vv = xv[tid + j * 256];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float e0 = bf2f((unsigned short)(vv.w[k] & 0xffffu));
            float e1 = bf2f((unsigned short)(vv.w[k] >> 16));
            vals[j * 8 + k * 2] = e0;
            vals[j * 8 + k * 2 + 1] = e1;
            s += e0 + e1;
        }
    }

    __shared__ float red[8];
    s = warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float mean = red[0] * (1.0f / 4096.0f);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float d = vals[i] - mean;
        ss += d * d;
    }
    ss = warp_sum(ss);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float rstd = rsqrtf(red[0] * (1.0f / 4096.0f) + eps);

    const int batch = row / seq;
    const long mod_base = (long)batch * 512L;
    const Vec8* gv = gamma ? reinterpret_cast<const Vec8*>(gamma) : nullptr;
    const Vec8* bv = beta ? reinterpret_cast<const Vec8*>(beta) : nullptr;
    const Vec8* scv = scale ? reinterpret_cast<const Vec8*>(scale) + mod_base : nullptr;
    const Vec8* shv = shift ? reinterpret_cast<const Vec8*>(shift) + mod_base : nullptr;

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int vidx = tid + j * 256;
        Vec8 o;
        Vec8 gg, bb, ss8, hh;
        if (gv) gg = gv[vidx];
        if (bv) bb = bv[vidx];
        if (scv) ss8 = scv[vidx];
        if (shv) hh = shv[vidx];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v0 = (vals[j * 8 + k * 2] - mean) * rstd;
            float v1 = (vals[j * 8 + k * 2 + 1] - mean) * rstd;
            if (gv) {
                v0 *= bf2f((unsigned short)(gg.w[k] & 0xffffu));
                v1 *= bf2f((unsigned short)(gg.w[k] >> 16));
            }
            if (bv) {
                v0 += bf2f((unsigned short)(bb.w[k] & 0xffffu));
                v1 += bf2f((unsigned short)(bb.w[k] >> 16));
            }
            if (scv) {
                v0 *= 1.0f + bf2f((unsigned short)(ss8.w[k] & 0xffffu));
                v1 *= 1.0f + bf2f((unsigned short)(ss8.w[k] >> 16));
            }
            if (shv) {
                v0 += bf2f((unsigned short)(hh.w[k] & 0xffffu));
                v1 += bf2f((unsigned short)(hh.w[k] >> 16));
            }
            unsigned short o0 = f2bf(v0);
            unsigned short o1 = f2bf(v1);
            o.w[k] = (unsigned int)o0 | ((unsigned int)o1 << 16);
        }
        yv[vidx] = o;
    }
}

// One warp per (q|k, batch, token, head); head_dim = 128 (4 bf16 / lane).
extern "C" __global__ void qk_norm_rope_128(
    unsigned short* __restrict__ q,
    unsigned short* __restrict__ k,
    int batch, int seq, int heads, float eps,
    const unsigned short* __restrict__ qw,
    const unsigned short* __restrict__ kw,
    const void* __restrict__ cos_ptr,
    const void* __restrict__ sin_ptr,
    int cs_fp32, int cs_row_stride, int cs_pair_stride,
    int q_batch_stride, int q_tok_stride,
    int k_batch_stride, int k_tok_stride)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int gw = blockIdx.x * warps_per_block + warp;
    const int per_tensor = batch * seq * heads;
    if (gw >= 2 * per_tensor) return;

    const int is_k = gw >= per_tensor ? 1 : 0;
    const int local = gw - is_k * per_tensor;
    const int b = local / (seq * heads);
    const int rem = local - b * seq * heads;
    const int tok = rem / heads;
    const int h = rem - tok * heads;

    unsigned short* base = is_k ? k : q;
    const int bstride = is_k ? k_batch_stride : q_batch_stride;
    const int tstride = is_k ? k_tok_stride : q_tok_stride;
    const unsigned short* w = is_k ? kw : qw;

    const long offset = (long)b * bstride + (long)tok * tstride + (long)h * 128 + lane * 4;
    Vec4 vec = *reinterpret_cast<const Vec4*>(base + offset);

    float e[4];
    float ss = 0.0f;
    e[0] = bf2f((unsigned short)(vec.a & 0xffffu));
    e[1] = bf2f((unsigned short)(vec.a >> 16));
    e[2] = bf2f((unsigned short)(vec.b & 0xffffu));
    e[3] = bf2f((unsigned short)(vec.b >> 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += e[i] * e[i];
    ss = warp_sum(ss);
    const float rms_rcp = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const int dim0 = lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        e[i] *= rms_rcp * bf2f(w[dim0 + i]);

    float r[4];
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const int pair = (dim0 + i) >> 1;
        const int cs_idx = tok * cs_row_stride + pair * cs_pair_stride;
        const float c = load_cs(cos_ptr, cs_fp32, cs_idx);
        const float s = load_cs(sin_ptr, cs_fp32, cs_idx);
        r[i] = e[i] * c - e[i + 1] * s;
        r[i + 1] = e[i] * s + e[i + 1] * c;
    }
    Vec4 o;
    o.a = (unsigned int)f2bf(r[0]) | ((unsigned int)f2bf(r[1]) << 16);
    o.b = (unsigned int)f2bf(r[2]) | ((unsigned int)f2bf(r[3]) << 16);
    *reinterpret_cast<Vec4*>(base + offset) = o;
}

// One warp per (q|k|v, batch, token, head): read the fused [B,L,3,H,128] QKV
// GEMM output once and scatter Q/K/V straight into their contiguous planes.
// Q and K keep the identical RMSNorm + interleaved RoPE arithmetic as
// qk_norm_rope_128; V is a plain vectorized copy.  Removes both the in-place
// QK pass and the subsequent K/V copy into the fused attention buffer.
extern "C" __global__ void qk_norm_rope_v_scatter_128(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ q_dst,
    unsigned short* __restrict__ k_dst,
    unsigned short* __restrict__ v_dst,
    int batch, int seq, int heads,
    int q_batch_stride, int q_tok_stride,
    int k_batch_stride, int k_tok_stride,
    int v_batch_stride, int v_tok_stride,
    float eps,
    const unsigned short* __restrict__ qw,
    const unsigned short* __restrict__ kw,
    const void* __restrict__ cos_ptr,
    const void* __restrict__ sin_ptr,
    int cs_fp32, int cs_row_stride, int cs_pair_stride)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int gw = blockIdx.x * warps_per_block + warp;
    const int per_tensor = batch * seq * heads;
    if (gw >= 3 * per_tensor) return;

    const int mode = gw / per_tensor;      // 0=q, 1=k, 2=v
    const int local = gw - mode * per_tensor;
    const int b = local / (seq * heads);
    const int rem = local - b * seq * heads;
    const int tok = rem / heads;
    const int h = rem - tok * heads;

    const long src_off = ((long)b * seq * 3L + (long)tok * 3L + (long)mode) * (long)heads * 128L
                       + (long)h * 128L + lane * 4;
    Vec4 vec = *reinterpret_cast<const Vec4*>(qkv + src_off);

    unsigned short* dst = mode == 0 ? q_dst : (mode == 1 ? k_dst : v_dst);
    const int dst_bstride = mode == 0 ? q_batch_stride : (mode == 1 ? k_batch_stride : v_batch_stride);
    const int dst_tstride = mode == 0 ? q_tok_stride : (mode == 1 ? k_tok_stride : v_tok_stride);
    const long dst_off = (long)b * dst_bstride + (long)tok * dst_tstride + (long)h * 128L + lane * 4;
    if (mode == 2) {
        *reinterpret_cast<Vec4*>(dst + dst_off) = vec;
        return;
    }

    float e[4];
    float ss = 0.0f;
    e[0] = bf2f((unsigned short)(vec.a & 0xffffu));
    e[1] = bf2f((unsigned short)(vec.a >> 16));
    e[2] = bf2f((unsigned short)(vec.b & 0xffffu));
    e[3] = bf2f((unsigned short)(vec.b >> 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += e[i] * e[i];
    ss = warp_sum(ss);
    const float rms_rcp = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const int dim0 = lane * 4;
    const unsigned short* w = mode == 0 ? qw : kw;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        e[i] *= rms_rcp * bf2f(w[dim0 + i]);

    float r[4];
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const int pair = (dim0 + i) >> 1;
        const int cs_idx = tok * cs_row_stride + pair * cs_pair_stride;
        const float c = load_cs(cos_ptr, cs_fp32, cs_idx);
        const float s = load_cs(sin_ptr, cs_fp32, cs_idx);
        r[i] = e[i] * c - e[i + 1] * s;
        r[i + 1] = e[i] * s + e[i + 1] * c;
    }
    Vec4 o;
    o.a = (unsigned int)f2bf(r[0]) | ((unsigned int)f2bf(r[1]) << 16);
    o.b = (unsigned int)f2bf(r[2]) | ((unsigned int)f2bf(r[3]) << 16);
    *reinterpret_cast<Vec4*>(dst + dst_off) = o;
}

// Pure interleaved RoPE (no RMSNorm) on [B, L, H, 128] bf16, out-of-place.
extern "C" __global__ void rope_128(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    int batch, int seq, int heads,
    const void* __restrict__ cos_ptr,
    const void* __restrict__ sin_ptr,
    int cs_fp32, int cs_row_stride, int cs_pair_stride,
    int x_batch_stride, int x_tok_stride,
    int y_batch_stride, int y_tok_stride)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int gw = blockIdx.x * warps_per_block + warp;
    const int total = batch * seq * heads;
    if (gw >= total) return;

    const int b = gw / (seq * heads);
    const int rem = gw - b * seq * heads;
    const int tok = rem / heads;
    const int h = rem - tok * heads;

    const long off_x = (long)b * x_batch_stride + (long)tok * x_tok_stride + (long)h * 128 + lane * 4;
    const long off_y = (long)b * y_batch_stride + (long)tok * y_tok_stride + (long)h * 128 + lane * 4;
    Vec4 v = *reinterpret_cast<const Vec4*>(x + off_x);
    float e0 = bf2f((unsigned short)(v.a & 0xffffu));
    float e1 = bf2f((unsigned short)(v.a >> 16));
    float e2 = bf2f((unsigned short)(v.b & 0xffffu));
    float e3 = bf2f((unsigned short)(v.b >> 16));
    const int dim0 = lane * 4;
    const int pair0 = dim0 >> 1;
    const int cs_idx0 = tok * cs_row_stride + pair0 * cs_pair_stride;
    const int cs_idx1 = cs_idx0 + cs_pair_stride;
    const float c0 = load_cs(cos_ptr, cs_fp32, cs_idx0);
    const float s0 = load_cs(sin_ptr, cs_fp32, cs_idx0);
    const float c1 = load_cs(cos_ptr, cs_fp32, cs_idx1);
    const float s1 = load_cs(sin_ptr, cs_fp32, cs_idx1);
    Vec4 o;
    o.a = (unsigned int)f2bf(e0 * c0 - e1 * s0) | ((unsigned int)f2bf(e0 * s0 + e1 * c0) << 16);
    o.b = (unsigned int)f2bf(e2 * c1 - e3 * s1) | ((unsigned int)f2bf(e2 * s1 + e3 * c1) << 16);
    *reinterpret_cast<Vec4*>(y + off_y) = o;
}

// residual + x * gate, gate broadcast per batch [B, D], all [B, L, D] bf16.
extern "C" __global__ void add_gate_bf16(
    const unsigned short* __restrict__ res,
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ gate,
    unsigned short* __restrict__ y,
    int seq, int nvec, int total_vec)
{
    // nvec = D / 8 (one 16-byte Vec8 per thread per iteration)
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < (long)total_vec;
         idx += (long)gridDim.x * blockDim.x) {
        const long row = idx / nvec;
        const int col = (int)(idx - row * nvec);
        const int batch = (int)(row / seq);
        const Vec8 r = reinterpret_cast<const Vec8*>(res)[idx];
        const Vec8 v = reinterpret_cast<const Vec8*>(x)[idx];
        const Vec8 g = reinterpret_cast<const Vec8*>(gate)[(long)batch * nvec + col];
        Vec8 o;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a0 = bf2f((unsigned short)(r.w[k] & 0xffffu));
            float a1 = bf2f((unsigned short)(r.w[k] >> 16));
            float b0 = bf2f((unsigned short)(v.w[k] & 0xffffu));
            float b1 = bf2f((unsigned short)(v.w[k] >> 16));
            float g0 = bf2f((unsigned short)(g.w[k] & 0xffffu));
            float g1 = bf2f((unsigned short)(g.w[k] >> 16));
            o.w[k] = (unsigned int)f2bf(a0 + b0 * g0) | ((unsigned int)f2bf(a1 + b1 * g1) << 16);
        }
        reinterpret_cast<Vec8*>(y)[idx] = o;
    }
}

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short o;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(o) : "f"(f));
    return o;
}

// VAE channel-first RMSNorm (F.normalize over dim=1 * sqrt(C) * gamma + bias=0)
// optionally fused with swish, fp16 in/out, fp32 math.  One block (128 threads)
// per spatial position (t,h,w); each thread owns up to 8 channels kept in
// registers between the norm reduction and the write-back.  Generic strides so
// both channel-first and channels_last_3d tensors are handled in place.
extern "C" __global__ void vae_rmsnorm_swish_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ y,
    int C, int npix, int sc, int st, int sh, int sw, int W, int HW,
    float scale, float eps, int do_swish)
{
    const int p = blockIdx.x;
    if (p >= npix) return;
    const int t = p / HW;
    const int rem = p - t * HW;
    const int h = rem / W;
    const int w = rem - h * W;
    const int base = t * st + h * sh + w * sw;
    const int tid = threadIdx.x;
    float v[8];
    float ss = 0.0f;
    int n = 0;
    for (int c = tid; c < C; c += blockDim.x) {
        float f = h2f(x[base + c * sc]);
        v[n++] = f;
        ss += f * f;
    }
    __shared__ float red[8];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; ++i) tot += red[i];
        red[0] = tot;
    }
    __syncthreads();
    const float norm = sqrtf(red[0]);
    const float denom = norm > eps ? norm : eps;
    int k = 0;
    for (int c = tid; c < C; c += blockDim.x) {
        float yv = (v[k++] / denom) * scale;
        yv = yv * h2f(gamma[c]);
        if (do_swish) yv = yv / (1.0f + expf(-yv));
        y[base + c * sc] = f2h(yv);
    }
}
"""

_MOD: Optional[NvrtcModule] = None
_DISABLED = False


def _enabled() -> bool:
    return os.environ.get("JOYOMNI_NVRTC_KERNELS", "1").strip().lower() in {"1", "true", "yes", "on"}


def _module() -> Optional[NvrtcModule]:
    global _MOD, _DISABLED
    if _DISABLED or not _enabled():
        return None
    if _MOD is None:
        try:
            torch.cuda.init()
            _MOD = NvrtcModule(CUDA_SRC, arch="compute_121", opts=("--std=c++17", "--use_fast_math"))
        except Exception as exc:  # noqa: BLE001
            _DISABLED = True
            print(f"[compat] NVRTC fused kernels unavailable: {exc!r}", flush=True)
            return None
    return _MOD


def fused_ln_mod_bf16(
    x: torch.Tensor,
    shift: Optional[torch.Tensor],
    scale: Optional[torch.Tensor],
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> Optional[torch.Tensor]:
    """Single-pass LayerNorm(D=4096, no affine) + adaLN modulate.  None -> fallback."""
    mod = _module()
    if mod is None:
        return None
    if x.dim() != 3 or x.shape[-1] != 4096 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    B, L, D = x.shape
    if weight is not None and (weight.dtype != torch.bfloat16 or not weight.is_contiguous() or weight.numel() != D):
        return None
    if bias is not None and (bias.dtype != torch.bfloat16 or not bias.is_contiguous() or bias.numel() != D):
        return None
    for t in (shift, scale):
        if t is None:
            continue
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            return None
        if tuple(t.shape) == (B, D):
            continue
        if tuple(t.shape) != (B, D):
            return None
    out = torch.empty_like(x)
    grid = B * L
    try:
        mod.launch(
            "ln_mod_4096",
            grid=(grid, 1, 1),
            block=(256, 1, 1),
            args=[x, out, weight, bias, scale, shift, int(L), float(eps)],
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] ln_mod kernel launch failed: {exc!r}", flush=True)
        return None
    return out


def _rope_table_view(t: torch.Tensor, L: int, D: int):
    """Return (ptr_base, row_stride_elems, pair_stride, is_fp32) or None.

    Accepts contiguous tables of shape [..1.., L, D] (full width, even entries
    used) or [..1.., L, D/2] (half width), dtype float32/bf16.
    """
    if t.dtype not in (torch.float32, torch.bfloat16):
        return None
    while t.dim() > 2:
        if t.shape[0] == 1:
            t = t[0]
        elif t.shape[1] == 1:
            t = t.squeeze(1)
        else:
            return None
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2 or t.shape[0] != L:
        return None
    width = t.shape[1]
    if width not in (D, D // 2):
        return None
    if t.stride(1) != 1:
        return None
    row_stride = t.stride(0)
    if row_stride <= 0:
        return None
    pair_stride = 2 if width == D else 1
    return (int(t.data_ptr()), int(row_stride), pair_stride, 1 if t.dtype == torch.float32 else 0)


def fused_qk_norm_rope_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs_cis,
    eps: float,
) -> bool:
    """In-place fused QK RMSNorm + RoPE on [B, L, H, 128] bf16 views.

    Returns True when the kernel ran; False means caller should fall back.
    """
    mod = _module()
    if mod is None:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or q.shape != k.shape:
        return False
    if q.dim() != 4 or q.shape[-1] != 128:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if q.stride(-2) != 128 or k.stride(-2) != 128:
        return False
    if q_weight.dtype != torch.bfloat16 or k_weight.dtype != torch.bfloat16:
        return False
    if not (q_weight.is_contiguous() and k_weight.is_contiguous()):
        return False
    if q_weight.numel() != 128 or k_weight.numel() != 128:
        return False
    cos, sin = freqs_cis
    B, L, H, D = q.shape
    ct = _rope_table_view(cos, L, D)
    st = _rope_table_view(sin, L, D)
    if ct is None or st is None:
        return False
    c_base, c_row, c_ps, c_fp32 = ct
    s_base, s_row, s_ps, s_fp32 = st
    if c_ps != s_ps or c_fp32 != s_fp32:
        return False
    # engine passes pointers as ints: wrap into int64-capable arg? launch() maps
    # big ints to c_int64; pointer params need 8 bytes, so pass raw addresses via
    # a tiny ctypes-free trick below (torch tensor handles not available) --
    # use the module's pointer path by supporting ints > 2^31.
    total = 2 * B * L * H
    grid = (total + 7) // 8
    try:
        # We pass cos/sin via small zero-copy views so launch() writes a real
        # data_ptr() into the param buffer.
        args = [
            q, k, int(B), int(L), int(H), float(eps), q_weight, k_weight,
            _RawPtr(c_base), _RawPtr(s_base),
            int(c_fp32), int(c_row), int(c_ps),
            int(q.stride(0)), int(q.stride(1)),
            int(k.stride(0)), int(k.stride(1)),
        ]
        _launch_raw(mod, "qk_norm_rope_128", (grid, 1, 1), (256, 1, 1), args)
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] qk_norm_rope kernel launch failed: {exc!r}", flush=True)
        return False
    return True


def fused_qk_norm_rope_v_scatter_bf16(
    qkv: torch.Tensor,
    q_dst: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs_cis,
    eps: float,
) -> bool:
    """Single-pass QKV split + QK RMSNorm/RoPE into contiguous destination planes.

    ``qkv`` is the contiguous [B, L, 3, H, 128] output of img_attn_qkv.  The
    destinations are contiguous [B, L, H, 128] views into static graph buffers
    (or a graph-pool allocation).  Bit-identical to calling
    rmsnorm_qk_bf16 + fused_qk_norm_rope_3d + two K/V copies.
    """
    mod = _module()
    if mod is None:
        return False
    if qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return False
    if qkv.dim() != 5 or qkv.shape[2] != 3 or qkv.shape[4] != 128:
        return False
    B, L, _, H, D = qkv.shape
    for t in (q_dst, k_dst, v_dst):
        if t.dtype != torch.bfloat16 or t.shape != (B, L, H, D):
            return False
        if t.stride(-1) != 1 or t.stride(-2) != 128:
            return False
    if q_weight.dtype != torch.bfloat16 or k_weight.dtype != torch.bfloat16:
        return False
    if not (q_weight.is_contiguous() and k_weight.is_contiguous()):
        return False
    if q_weight.numel() != 128 or k_weight.numel() != 128:
        return False
    cos, sin = freqs_cis
    ct = _rope_table_view(cos, L, D)
    st = _rope_table_view(sin, L, D)
    if ct is None or st is None:
        return False
    c_base, c_row, c_ps, c_fp32 = ct
    s_base, s_row, s_ps, s_fp32 = st
    if c_ps != s_ps or c_fp32 != s_fp32:
        return False
    grid = ((3 * B * L * H) + 7) // 8
    args = [
        qkv, q_dst, k_dst, v_dst,
        int(B), int(L), int(H),
        int(q_dst.stride(0)), int(q_dst.stride(1)),
        int(k_dst.stride(0)), int(k_dst.stride(1)),
        int(v_dst.stride(0)), int(v_dst.stride(1)),
        float(eps), q_weight, k_weight,
        _RawPtr(c_base), _RawPtr(s_base),
        int(c_fp32), int(c_row), int(c_ps),
    ]
    try:
        _launch_raw(mod, "qk_norm_rope_v_scatter_128", (grid, 1, 1), (256, 1, 1), args)
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] qk_norm_rope_v_scatter kernel launch failed: {exc!r}", flush=True)
        return False
    return True


class _RawPtr:
    __slots__ = ("value",)

    def __init__(self, value: int):
        self.value = value


def fused_rotate_bf16(x: torch.Tensor, freqs_cis, out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Single-kernel interleaved RoPE for [B, L, H, 128] bf16 x (out-of-place)."""
    mod = _module()
    if mod is None:
        return None
    if x.dtype != torch.bfloat16 or x.dim() != 4 or x.shape[-1] != 128:
        return None
    if x.stride(-1) != 1 or x.stride(-2) != 128:
        return None
    cos, sin = freqs_cis
    B, L, H, D = x.shape
    ct = _rope_table_view(cos, L, D)
    st = _rope_table_view(sin, L, D)
    if ct is None or st is None:
        return None
    c_base, c_row, c_ps, c_fp32 = ct
    s_base, s_row, s_ps, s_fp32 = st
    if c_ps != s_ps or c_fp32 != s_fp32:
        return None
    if out is None:
        if not x.is_contiguous():
            return None
        out = torch.empty_like(x)
    elif not out.is_contiguous() or out.shape != x.shape or out.dtype != x.dtype:
        return None
    grid = ((B * L * H) + 7) // 8
    args = [
        x, out, int(B), int(L), int(H),
        _RawPtr(c_base), _RawPtr(s_base),
        int(c_fp32), int(c_row), int(c_ps),
        int(x.stride(0)), int(x.stride(1)),
        int(out.stride(0)), int(out.stride(1)),
    ]
    try:
        _launch_raw(mod, "rope_128", (grid, 1, 1), (256, 1, 1), args)
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] rope_128 kernel launch failed: {exc!r}", flush=True)
        return None
    return out


def fused_add_gate_bf16(residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor) -> Optional[torch.Tensor]:
    """Single-pass residual + x * gate (gate broadcast per batch)."""
    mod = _module()
    if mod is None:
        return None
    if (residual.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16
            or residual.dim() != 3 or x.shape != residual.shape or not residual.is_contiguous()
            or not x.is_contiguous() or not gate.is_contiguous()):
        return None
    B, L, D = residual.shape
    if D % 8 != 0:
        return None
    if tuple(gate.shape) != (B, D):
        return None
    out = torch.empty_like(residual)
    nvec = D // 8
    total_vec = B * L * nvec
    grid = min(max(1, (total_vec + 255) // 256), 65535)
    try:
        mod.launch(
            "add_gate_bf16", grid=(grid, 1, 1), block=(256, 1, 1),
            args=[residual, x, gate, out, int(L), int(nvec), int(total_vec)],
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] add_gate kernel launch failed: {exc!r}", flush=True)
        return None
    return out


def vae_fused_norm_enabled() -> bool:
    return os.environ.get("JOYOMNI_VAE_FUSED_NORM", "0").strip().lower() in {"1", "true", "yes", "on"}


def fused_vae_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, *, swish: bool, scale: float,
                      eps: float = 1e-12) -> Optional[torch.Tensor]:
    """Fused VAE channel-first RMSNorm (+swish) for fp16 [1, C, T, H, W].

    Upstream ``RMSNorm`` does ``F.normalize(x, dim=1) * scale * gamma + bias``;
    under fp16 autocast ``F.normalize`` promotes to fp32, so every residual
    block ran swish/adds in fp32 and re-cast to fp16 at the next conv (6+ extra
    memory passes per norm).  This single pass keeps fp32 math but fp16 I/O.
    Returns None when disabled / unsupported (caller keeps the original path).
    """
    if not vae_fused_norm_enabled():
        return None
    mod = _module()
    if mod is None:
        return None
    if x.dtype != torch.float16 or x.dim() != 5 or x.shape[0] != 1:
        return None
    C = int(x.shape[1])
    if C > 1024 or C % 1 != 0:
        return None
    if gamma.dtype != torch.float16 or gamma.numel() != C or not gamma.is_contiguous():
        return None
    B, _, T, H, W = x.shape
    npix = T * H * W
    sc, st, sh, sw = (int(s) for s in x.stride()[1:5])
    out = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
    try:
        mod.launch(
            "vae_rmsnorm_swish_f16",
            grid=(npix, 1, 1),
            block=(128, 1, 1),
            args=[x, gamma, out, C, npix, sc, st, sh, sw, int(W), int(H * W),
                  float(scale), float(eps), int(1 if swish else 0)],
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[compat] vae_rmsnorm_swish kernel launch failed: {exc!r}", flush=True)
        return None
    return out


def _launch_raw(mod: NvrtcModule, name: str, grid, block, args) -> None:
    """Like NvrtcModule.launch but accepts _RawPtr for arbitrary base addresses."""
    import ctypes

    holders = []
    ptrs = []
    for a in args:
        if isinstance(a, torch.Tensor):
            holders.append(ctypes.c_void_p(a.data_ptr()))
        elif isinstance(a, _RawPtr):
            holders.append(ctypes.c_void_p(a.value))
        elif a is None:
            holders.append(ctypes.c_void_p(0))
        elif isinstance(a, bool):
            holders.append(ctypes.c_int(int(a)))
        elif isinstance(a, int):
            holders.append(ctypes.c_int(a))
        elif isinstance(a, float):
            holders.append(ctypes.c_float(a))
        else:
            raise TypeError(type(a))
        ptrs.append(ctypes.addressof(holders[-1]))
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
    gx, gy, gz = grid
    bx, by, bz = block
    stream = torch.cuda.current_stream().cuda_stream
    rc = mod._driver.cuLaunchKernel(
        mod.func(name), gx, gy, gz, bx, by, bz, 0, ctypes.c_void_p(stream), arr, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
