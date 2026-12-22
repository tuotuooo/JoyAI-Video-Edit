"""VAE-only probe: fused RMSNorm(+swish) correctness + timing vs reference."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai

run_joyai.apply_compat_env()
os.environ["JOYOMNI_VAE_GRAPH"] = "0"
os.environ["JOYOMNI_CUDA_GRAPH"] = "0"

import torch  # noqa: E402

from xvideo.models.vae import vae as vae_mod  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    w, h = 576, 336
    t0 = time.time()
    vae = vae_mod.XVAEChunkCausal.from_pretrained(
        str(run_joyai.VAE_CKPT), torch_dtype=torch.float16, device="cuda:0"
    )
    vae.eval()
    vae.to("cuda:0")
    for m in vae.modules():
        if isinstance(m, torch.nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    print(f"[vaeprobe] load {time.time() - t0:.1f}s dtype={next(vae.parameters()).dtype}", flush=True)

    lh, lw = h // 24, w // 24
    z2 = torch.randn(1, 64, 2, lh, lw, device="cuda:0", dtype=torch.float32).to(memory_format=torch.channels_last_3d)
    x9 = torch.randn(1, 3, 9, h, w, device="cuda:0", dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d)
    x1 = torch.randn(1, 3, 1, h, w, device="cuda:0", dtype=torch.float16).to(memory_format=torch.channels_last_3d)

    def run(fn, *a):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            return fn(*a)

    dec = lambda z: vae.decode(z, return_dict=False)[0]
    cases = (("decode_t2", dec, z2), ("encode_t9", vae._encode, x9), ("pseudo_t1", vae._encode, x1))
    outs = {}
    for tag, flag in (("ref", "0"), ("fused", "1")):
        os.environ["JOYOMNI_VAE_FUSED_NORM"] = flag
        for _ in range(2):
            for _, fn, arg in cases:
                run(fn, arg)
        torch.cuda.synchronize()
        for name, fn, arg in cases:
            st = torch.cuda.Event(True); en = torch.cuda.Event(True)
            st.record()
            for _ in range(5):
                out = run(fn, arg)
            en.record(); torch.cuda.synchronize()
            outs[(tag, name)] = out.float().clone()
            print(f"[vaeprobe] {tag:5s} {name:10s}: {st.elapsed_time(en) / 5:6.1f} ms", flush=True)

    for name in ("decode_t2", "encode_t9", "pseudo_t1"):
        a = outs[("ref", name)]
        b = outs[("fused", name)]
        d = (a - b).abs()
        rel = d.max().item() / max(a.abs().max().item(), 1e-6)
        psnr = 20 * torch.log10(a.abs().max() / d.max().clamp_min(1e-9)).item()
        print(f"[vaeprobe] {name}: maxdiff={d.max().item():.3e} meandiff={d.mean().item():.3e} "
              f"relmax={rel:.2e} ref_absmax={a.abs().max().item():.3f}", flush=True)


if __name__ == "__main__":
    main()
