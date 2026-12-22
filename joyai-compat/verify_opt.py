"""Deterministic A/B verifier for the compat-layer optimisations.

Same session setup as quality_eval RV2V mode, but the global torch RNG is
pinned *before* session creation too (the reference-image latent and the
source-window posterior sampling use the global RNG), so two processes with
different env flags produce comparable frame sequences.

Usage: verify_opt.py --out qeA [--chunks 5]
Then compare dirs frame-by-frame (see compare_dirs in this file: --compare).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()
# Cross-process determinism: cudnn.benchmark autotuning picks different VAE
# conv algorithms in different processes (ref latent diff ~1e-4 -> FP8 DiT
# amplifies it), so pin deterministic cuDNN/cuBLAS algorithms for the A/B.
torch_backends_note = None
import torch as _torch  # noqa: E402
_torch.backends.cudnn.benchmark = False
_torch.backends.cudnn.deterministic = True
_torch.use_deterministic_algorithms(True, warn_only=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import quality_eval as qe  # noqa: E402
from xvideo.serving.joyomni_streaming import JoyOmniRuntime, StreamingSettings  # noqa: E402

REF_IP = "032fa073-cff1-4f80-8871-2638d24e01d5"
SRC_IP = "0d0ce291-a7e3-4a13-9849-7dc8f179008b"
PROMPT = "将我替换为参考图片中的角色"


def compare_dirs(a_dir: Path, b_dir: Path) -> None:
    ps, md = [], []
    for fa in sorted(a_dir.glob("*.png")):
        fb = b_dir / fa.name
        if not fb.is_file():
            continue
        x = np.asarray(Image.open(fa).convert("RGB"), dtype=np.float32)
        y = np.asarray(Image.open(fb).convert("RGB"), dtype=np.float32)
        d = x - y
        mse = float(np.mean(d * d))
        ps.append(20 * np.log10(255.0 / max(1e-6, mse ** 0.5)))
        md.append(float(np.mean(np.abs(d))))
    if ps:
        print(f"[cmp] n={len(ps)} mean_psnr={statistics.mean(ps):.2f}dB min_psnr={min(ps):.2f}dB "
              f"mean_abs={statistics.mean(md):.3f} max_abs={max(md):.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--w", type=int, default=576)
    ap.add_argument("--h", type=int, default=336)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--quality", type=int, default=60,
                    help="JPEG output quality (runtime default is 60); use 92/95 to match the live preset")
    args = ap.parse_args()
    if args.compare:
        compare_dirs(Path(args.compare[0]), Path(args.compare[1]))
        return

    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=args.h, warmup_width=args.w,
    )
    print(f"[vfy] load_s={time.time() - t0:.1f}", flush=True)
    runtime.output_quality = args.quality
    ref_image = Image.open(qe.resolve_ref(REF_IP)).convert("RGB")
    src_frames = qe.make_motion_frames(qe.resolve_ref(SRC_IP))
    frames = [f.resize((args.w, args.h), Image.LANCZOS) for f in src_frames]
    settings = StreamingSettings(height=args.h, width=args.w, num_inference_steps=args.steps, seed=42,
                                 max_temporal_ids=8, profile_timings=True)

    def seed_all():
        torch.manual_seed(1234)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1234)

    seed_all()
    # The VAE posterior samples (reference image, per-chunk source window and
    # the async pseudo-latent worker) all draw from the *global* RNG, and the
    # two worker threads race for it, so their draw order is not reproducible
    # across runs (or across configs with different timings).  For a strict
    # A/B use the posterior mean (deterministic) at those three sites.
    from xvideo.models.vae.vae import DiagonalGaussianDistribution as _DGD
    _DGD.sample = lambda self, generator=None: self.mean
    session = runtime.create_v2v_session(prompt=PROMPT, settings=settings, ref_image=ref_image)
    seed_all()
    next_frame = 0
    rows = []

    def push(n: int) -> None:
        nonlocal next_frame
        for _ in range(n):
            session.push_frame(frames[next_frame % len(frames)],
                               frame_meta={"seq": next_frame + 1}, drain_results=False)
            next_frame += 1

    def wait_result(timeout: float = 240.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = session.wait_async_result(timeout=2.0)
            if r is not None:
                return r
        return None

    try:
        push(1)
        for ci in range(args.chunks):
            if ci > 0:
                push(int(getattr(session, "ffactor_t", 8)))
            r = wait_result()
            if r is None:
                print(f"[vfy] timeout at chunk {ci}", flush=True)
                break
            for j, data in enumerate(r.jpegs or []):
                try:
                    if isinstance(data, np.ndarray):
                        Image.fromarray(data).save(out_dir / f"c{ci:02d}_f{j}.png")
                    else:
                        Image.open(__import__("io").BytesIO(data)).save(out_dir / f"c{ci:02d}_f{j}.png")
                except Exception as exc:  # occasional empty JPEG frame from nvJPEG
                    print(f"[vfy] skip c{ci:02d}_f{j}: {exc}", flush=True)
            prof = r.profile
            row = {k: round(float(prof[k]), 4) for k in
                   ("dit_denoise_s", "kv_store_s", "vae_decode_s", "vae_encode_s") if k in prof}
            rows.append(row)
            print(f"[vfy] chunk={ci} {json.dumps(row)}", flush=True)
    finally:
        session.close(timeout=30)
    steady = rows[2:] or rows
    med = {k: round(statistics.median([r.get(k, 0.0) for r in steady]), 3) for k in ("dit_denoise_s", "kv_store_s", "vae_decode_s", "vae_encode_s")}
    print("[vfy] MEDIAN " + json.dumps(med), flush=True)


if __name__ == "__main__":
    main()
