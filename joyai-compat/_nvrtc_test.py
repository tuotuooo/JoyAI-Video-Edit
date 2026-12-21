"""Feasibility smoke test for runtime CUDA kernel JIT (NVRTC + driver API)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from nvrtc_rt import NvrtcModule  # noqa: E402

SRC = r"""
extern "C" __global__ void bf16_scale(const unsigned short* __restrict__ x,
                                     unsigned short* __restrict__ y,
                                     int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f;
        asm("cvt.f32.bf16 %0, %1;" : "=f"(f) : "h"(x[i]));
        f *= s;
        unsigned short o;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(f));
        y[i] = o;
    }
}
"""


def main() -> None:
    torch.cuda.init()
    torch.empty(1, device="cuda")  # force primary context creation on this thread
    torch.cuda.synchronize()
    last = None
    for arch in ("compute_121", "compute_120", "compute_100"):
        try:
            mod = NvrtcModule(SRC, arch=arch)
            print(f"[nvrtc] compiled for {arch} in ... ok")
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"[nvrtc] {arch} failed: {str(exc)[:160]}")
    else:
        raise SystemExit(f"no arch compiled: {last}")

    n = 1 << 20
    x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    mod.launch("bf16_scale", grid=(n + 255) // 256, block=256, args=[x, y, n, 1.5])
    torch.cuda.synchronize()
    ref = (x.float() * 1.5).to(torch.bfloat16)
    print("[nvrtc] maxabs diff vs torch:", (y.float() - ref.float()).abs().max().item())

    def t(fn, it=200):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        for _ in range(it):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / it

    def torch_path():
        torch.mul(x, 1.5, out=y)

    print(f"[nvrtc] bf16_scale kernel={t(lambda: mod.launch('bf16_scale', (n + 255) // 256, 256, [x, y, n, 1.5])):.4f} ms  "
          f"torch.mul={t(torch_path):.4f} ms")


if __name__ == "__main__":
    main()
