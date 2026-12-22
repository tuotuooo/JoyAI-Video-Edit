"""VAE precision A/B: decode/encode in bf16 vs fp16 vs fp32 on a real latent.

Loads the image VAE three times from the same checkpoint (no DiT/text encoder),
encodes one real frame with the fp32 VAE, then decodes the same latent with each
precision and reports pixel-space PSNR / abs diff vs fp32 + per-call latency.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import torch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from xvideo.config import ExpConfig  # noqa: E402
from xvideo.models.models import build_vae  # noqa: E402

W, H = 432, 240
PRECS = ["fp32", "fp16", "bf16"]
DEV = torch.device("cuda:0")


def load_frame() -> torch.Tensor:
    p = HERE / "qe8" / "c432_s3_first" / "c03_f4.jpg"
    if not p.is_file():
        raise SystemExit(f"missing test frame {p}")
    im = Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(DEV)
    return t.to(memory_format=torch.channels_last_3d)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = float(np.mean((a - b) ** 2))
    return 99.0 if m < 1e-12 else float(10.0 * np.log10(255.0 * 255.0 / m))


def to_np(x: torch.Tensor) -> np.ndarray:
    f = (x.float() / 2 + 0.5).clamp(0, 1).mul(255.0).round().clamp(0, 255).to(torch.uint8)[0]
    return f.permute(1, 2, 3, 0).cpu().numpy()


@torch.no_grad()
def time_call(fn, iters: int = 8, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


@torch.no_grad()
def main() -> None:
    vaes = {}
    for prec in PRECS:
        cfg = ExpConfig()
        cfg.vae_arch_config["pretrained"] = str(run_joyai.VAE_CKPT)
        cfg.vae_precision = prec
        t0 = time.time()
        vae = build_vae(cfg, DEV)
        vae.to(DEV)
        vae.requires_grad_(False)
        vae.eval()
        vaes[prec] = vae
        print(f"[vae-prec] loaded {prec}: dtype={next(vae.parameters()).dtype} dev={next(vae.parameters()).device} in {time.time() - t0:.1f}s", flush=True)

    x = load_frame()

    def enc(vae, prec, x):
        dt = next(vae.parameters()).dtype
        with torch.autocast(device_type="cuda", dtype=dt, enabled=(dt != torch.float32)):
            return vae.encode(x.to(dt)).latent_dist.mode()

    z_fp32 = enc(vaes["fp32"], "fp32", x)
    print(f"[vae-prec] latent shape={tuple(z_fp32.shape)} absmean={z_fp32.abs().mean().item():.3f} std={z_fp32.std().item():.3f}", flush=True)

    lat = {}
    for prec in PRECS:
        t0 = time.perf_counter()
        if prec == "fp32":
            z = z_fp32
        else:
            z = torch.cat([z_fp32, z_fp32], dim=2)  # t=2 window like chunk>0
            z = z.to(next(vaes[prec].parameters()).dtype)
        lat[prec] = z
    # make all latents same shape (t=2) for decode comparison
    z2_fp32 = torch.cat([z_fp32, z_fp32], dim=2)
    lat = {"fp32": z2_fp32, "fp16": z2_fp32.to(torch.float16), "bf16": z2_fp32.to(torch.bfloat16)}

    outs = {}
    for prec in PRECS:
        vae = vaes[prec]
        dt = next(vae.parameters()).dtype
        z = lat[prec]

        def dec():
            with torch.autocast(device_type="cuda", dtype=dt, enabled=(dt != torch.float32)):
                return vae.decode(z, return_dict=False)[0]

        try:
            out = dec()
            torch.cuda.synchronize()
            outs[prec] = to_np(out)
            ms = time_call(dec) * 1e3
            ref = outs["fp32"]
            o = outs[prec]
            d = np.abs(o.astype(np.float32) - ref.astype(np.float32))
            print(f"[vae-prec] decode {prec}: {ms:.1f}ms  vs fp32: psnr={psnr(o.astype(np.float32), ref.astype(np.float32)):.2f}dB "
                  f"mean_abs={d.mean():.3f} max_abs={d.max():.0f} (0..255)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[vae-prec] decode {prec} FAILED: {exc!r}", flush=True)

    # encode precision: latent diff vs fp32 latent, and latency at t=1
    for prec in PRECS:
        vae = vaes[prec]
        dt = next(vae.parameters()).dtype
        try:
            z = enc(vae, prec, x)
            ms = time_call(lambda: enc(vae, prec, x)) * 1e3
            if prec == "fp32":
                print(f"[vae-prec] encode {prec}: {ms:.1f}ms", flush=True)
            else:
                d = (z.float() - z_fp32.float()).abs()
                print(f"[vae-prec] encode {prec}: {ms:.1f}ms  latent vs fp32: mean_abs={d.mean().item():.5f} max={d.max().item():.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[vae-prec] encode {prec} FAILED: {exc!r}", flush=True)

    # save fp32 / bf16 / fp16 decode frames for visual diff
    outdir = HERE / "qe10raw"
    outdir.mkdir(parents=True, exist_ok=True)
    for prec, arr in outs.items():
        Image.fromarray(arr[0] if arr.ndim == 4 else arr).save(outdir / f"vae_{prec}.png")
    print("[vae-prec] done", flush=True)


if __name__ == "__main__":
    main()
