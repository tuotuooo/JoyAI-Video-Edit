"""Validate + micro-benchmark hand-written NVRTC kernels vs ATen chains."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_NVRTC_KERNELS", "1")

import torch  # noqa: E402

import native_ops  # noqa: E402
import fused_kernels  # noqa: E402


def timeit(fn, it=300, warm=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True)
    e = torch.cuda.Event(True)
    s.record()
    for _ in range(it):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / it


def diff(a, b):
    af, bf = a.float(), b.float()
    maxabs = (af - bf).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()
    return maxabs, cos


def test_ln():
    B, L, D = 1, 390, 4096
    x = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.1
    scale = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.1
    eps = 1e-6
    for label, weight, bias in [("no-affine", None, None), ("affine", w, b)]:
        ref = native_ops.fused_layernorm_modulate(x, shift, scale, weight=weight, bias=bias, eps=eps)
        out = fused_kernels.fused_ln_mod_bf16(x, shift, scale, weight, bias, eps)
        assert out is not None, "kernel not applicable"
        md, cos = diff(out, ref)
        t_ref = timeit(lambda: native_ops.fused_layernorm_modulate(x, shift, scale, weight=weight, bias=bias, eps=eps))
        t_new = timeit(lambda: fused_kernels.fused_ln_mod_bf16(x, shift, scale, weight, bias, eps))
        print(f"[ln {label}] maxabs={md:.5f} cos={cos:.6f}  aten={t_ref:.4f}ms  kernel={t_new:.4f}ms  speedup={t_ref/t_new:.2f}x")

    # txt stream shape
    x2 = torch.randn(1, 359, D, device="cuda", dtype=torch.bfloat16)
    ref = native_ops.fused_layernorm_modulate(x2, shift, scale, weight=None, bias=None, eps=eps)
    out = fused_kernels.fused_ln_mod_bf16(x2, shift, scale, None, None, eps)
    md, cos = diff(out, ref)
    print(f"[ln txt] maxabs={md:.5f} cos={cos:.6f}")


def test_qk():
    B, L, H, D = 1, 390, 32, 128
    qkv = torch.randn(B, L, 3, H, D, device="cuda", dtype=torch.bfloat16)
    q = qkv[:, :, 0]
    k = qkv[:, :, 1]
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(L, D // 2, device="cuda", dtype=torch.float32)
    cos_half = freqs.cos()
    sin_half = freqs.sin()
    cos_full = cos_half.repeat_interleave(2, dim=1)  # [L, 128] like the real pipeline
    sin_full = sin_half.repeat_interleave(2, dim=1)
    eps = 1e-6
    for label, cos, sin in [
        ("half-bf16", cos_half, sin_half),
        ("full-fp32", cos_full.unsqueeze(0), sin_full.unsqueeze(0)),
    ]:
        q_ref = q.clone()
        k_ref = k.clone()
        rq, rk = native_ops.fused_qk_norm_rope_3d(q_ref, k_ref, qw, kw, (cos, sin), eps=eps)
        q_new = q.clone()
        k_new = k.clone()
        ok = fused_kernels.fused_qk_norm_rope_bf16(q_new, k_new, qw, kw, (cos, sin), eps)
        assert ok, "kernel failed"
        mdq, cq = diff(q_new, rq)
        mdk, ck = diff(k_new, rk)

        def ref_call():
            qc = q.clone(); kc = k.clone()
            native_ops.fused_qk_norm_rope_3d(qc, kc, qw, kw, (cos, sin), eps=eps)

        def new_call():
            fused_kernels.fused_qk_norm_rope_bf16(q_new, k_new, qw, kw, (cos, sin), eps)

        t_ref = timeit(ref_call, it=150)
        t_new = timeit(new_call, it=150)
        print(f"[qk {label}] q(maxabs={mdq:.5f},cos={cq:.6f}) k(maxabs={mdk:.5f},cos={ck:.6f}) "
              f"aten={t_ref:.4f}ms kernel={t_new:.4f}ms speedup={t_ref/t_new:.2f}x")

    # also plain contiguous q/k (B=1)
    qc = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    kc = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    rq, rk = native_ops.fused_qk_norm_rope_3d(qc.clone(), kc.clone(), qw, kw, (cos_half, sin_half), eps=eps)
    qn, kn = qc.clone(), kc.clone()
    ok = fused_kernels.fused_qk_norm_rope_bf16(qn, kn, qw, kw, (cos_half, sin_half), eps)
    print("[qk contiguous] ok=", ok, "maxabs q/k=", diff(qn, rq)[0], diff(kn, rk)[0])




def test_rope_and_gate():
    B, L, H, D = 1, 390, 32, 128
    x = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(L, D // 2, device="cuda", dtype=torch.float32)
    ch, sh = freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)
    for label, cos, sin, cos_t, sin_t in [
        ("half-bf16", ch, sh, ch.unsqueeze(1), sh.unsqueeze(1)),
        ("full-fp32", ch.repeat_interleave(2, 1).unsqueeze(0), sh.repeat_interleave(2, 1).unsqueeze(0),
         ch.unsqueeze(1), sh.unsqueeze(1)),
    ]:
        out = fused_kernels.fused_rotate_bf16(x, (cos, sin))
        assert out is not None
        ref = native_ops._rope_rotate(x, cos_t, sin_t)
        md, cs = diff(out, ref)
        t_new = timeit(lambda: fused_kernels.fused_rotate_bf16(x, (cos, sin)), it=150)
        print(f"[rope {label}] maxabs={md:.5f} cos={cs:.6f} kernel={t_new:.4f}ms")

    res = torch.randn(B, L, 4096, device="cuda", dtype=torch.bfloat16)
    dx = torch.randn(B, L, 4096, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(B, 4096, device="cuda", dtype=torch.bfloat16)
    out = fused_kernels.fused_add_gate_bf16(res, dx, gate)
    ref = torch.addcmul(res, dx, gate.unsqueeze(1))
    md, cs = diff(out, ref)
    t_ref = timeit(lambda: torch.addcmul(res, dx, gate.unsqueeze(1)), it=300)
    t_new = timeit(lambda: fused_kernels.fused_add_gate_bf16(res, dx, gate), it=300)
    print(f"[add_gate] maxabs={md:.5f} cos={cs:.6f} aten={t_ref:.4f}ms kernel={t_new:.4f}ms speedup={t_ref/t_new:.2f}x")


if __name__ == "__main__":
    torch.cuda.init()
    test_ln()
    test_qk()
    test_rope_and_gate()
