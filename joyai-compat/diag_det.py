"""Determinism diagnostic: run chunk0 several times in one process and report
per-run tensor checksums so we can find where run-to-run variance enters."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
if os.environ.get("JOYOMNI_DET", "1") == "1":
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
from PIL import Image  # noqa: E402

import quality_eval as qe  # noqa: E402
from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402

REF_IP = "032fa073-cff1-4f80-8871-2638d24e01d5"
SRC_IP = "0d0ce291-a7e3-4a13-9849-7dc8f179008b"
PROMPT = "将我替换为参考图片中的角色"


def hsum(t):
    if t is None:
        return "None"
    a = t.detach().float().reshape(-1)
    idx = torch.linspace(0, a.numel() - 1, min(4096, a.numel()), device=a.device).long()
    v = a[idx].cpu().numpy().tobytes()
    return f"shape={tuple(t.shape)} sum={float(a.sum().item()):.4f} md5={hashlib.md5(v).hexdigest()[:10]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=576)
    ap.add_argument("--h", type=int, default=336)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tag", default="x")
    args = ap.parse_args()

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    from xvideo.models.vae.vae import DiagonalGaussianDistribution as _DGD
    _DGD.sample = lambda self, generator=None: self.mean

    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=args.h, warmup_width=args.w,
    )
    print(f"[diag] load_s={time.time() - t0:.1f}", flush=True)
    ref_image = Image.open(qe.resolve_ref(REF_IP)).convert("RGB")
    src_frames = qe.make_motion_frames(qe.resolve_ref(SRC_IP))
    frames = [f.resize((args.w, args.h), Image.LANCZOS) for f in src_frames]
    settings = StreamingSettings(height=args.h, width=args.w, num_inference_steps=args.steps, seed=42,
                                 max_temporal_ids=8, profile_timings=True)

    outs = []
    for ri in range(args.runs):
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        print(f"\n==== run {ri} ====", flush=True)
        session = runtime.create_v2v_session(prompt=PROMPT, settings=settings, ref_image=ref_image)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        try:
            session.push_frame(frames[0], frame_meta={"seq": 1}, drain_results=False)
            time.sleep(0.5)
            for name in ("ref_image_latent", "ref_image_kv_prefilled", "streaming_cond_embeds"):
                if hasattr(session, name):
                    val = getattr(session, name)
                    print(f"[diag] {name}: {val if isinstance(val, bool) else hsum(val)}", flush=True)
            print(f"[diag] gen_state: {hsum(session.generator.get_state())}", flush=True)
            deadline = time.time() + 240
            r = None
            while time.time() < deadline:
                r = session.wait_async_result(timeout=2.0)
                if r is not None:
                    break
            if r is None:
                print("[diag] timeout", flush=True)
                break
            imgs = []
            for j, data in enumerate(r.jpegs or []):
                if isinstance(data, np.ndarray):
                    arr = data
                else:
                    arr = np.asarray(Image.open(__import__("io").BytesIO(data)))
                imgs.append(arr.copy())
                Image.fromarray(arr).save(HERE / f"_diag_{args.tag}_r{ri}_f{j}.png")
            print(f"[diag] jpegs={len(imgs)}", flush=True)
            if imgs:
                arr = imgs[0].astype(np.float32)
                print(f"[diag] out0 shape={arr.shape} hash={hashlib.md5(arr.tobytes()).hexdigest()[:10]} mean={arr.mean():.3f}", flush=True)
                outs.append(arr)
        finally:
            session.close(timeout=30)
        torch.cuda.empty_cache()
    if len(outs) >= 2:
        d = outs[0] - outs[1]
        mse = float((d * d).mean())
        print(f"[diag] run0 vs run1: psnr={20*np.log10(255/max(1e-6, mse**0.5)):.2f}dB mean_abs={np.abs(d).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
