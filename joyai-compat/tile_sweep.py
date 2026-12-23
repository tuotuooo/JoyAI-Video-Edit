"""Single-load deterministic A/B sweep for the block-adaptive post-process gain.

verify_opt.py reloads the 16B DiT per config (~7 min each); this script loads the
runtime once and creates one deterministic session per config, exporting frames
so JOYOMNI_POST_TILE_* / output-quality parameters can be tuned quickly.

Usage:
  python tile_sweep.py --out tile_ab --configs '<json list>'
  python tile_sweep.py --out tile_ab            # built-in parameter grid

Each config: {"name": "...", "tile_hi": 2.4, "tile_lo": 0,
              "tile_blocks": 12, "quality": 60}
Use --base <dir> with frame_metrics.py afterwards to compare.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

import run_joyai  # noqa: E402

run_joyai.apply_compat_env()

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
W, H, STEPS, CHUNKS = 360, 192, 2, 5

DEFAULT_CONFIGS = [
    {"name": "base", "tile_hi": 0, "quality": 60},
    {"name": "q95", "tile_hi": 0, "quality": 95},
    {"name": "t24b12", "tile_hi": 2.4, "tile_lo": 0, "tile_blocks": 12, "quality": 60},
    {"name": "t24b8", "tile_hi": 2.4, "tile_lo": 0, "tile_blocks": 8, "quality": 60},
    {"name": "t32b12", "tile_hi": 3.2, "tile_lo": 0, "tile_blocks": 12, "quality": 60},
    {"name": "t24b12lo03", "tile_hi": 2.4, "tile_lo": 0.3, "tile_blocks": 12, "quality": 60},
    {"name": "t24b12q95", "tile_hi": 2.4, "tile_lo": 0, "tile_blocks": 12, "quality": 95},
    {"name": "t32b8", "tile_hi": 3.2, "tile_lo": 0, "tile_blocks": 8, "quality": 60},
]


def seed_all() -> None:
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tile_ab")
    ap.add_argument("--configs", default="")
    ap.add_argument("--chunks", type=int, default=CHUNKS)
    ap.add_argument("--source-ip", default="", help="override source image (path or reference ID)")
    ap.add_argument("--ref-ip", default="", help="override reference image (path or reference ID)")
    args = ap.parse_args()
    configs = json.loads(args.configs) if args.configs else DEFAULT_CONFIGS
    out_root = HERE / args.out
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    runtime = JoyOmniRuntime.load(
        str(run_joyai.DIT_CKPT), vae_ckpt=str(run_joyai.VAE_CKPT),
        text_encoder_ckpt=str(run_joyai.TEXT_CKPT), device="cuda:0",
        vae_encode_device="cuda:0", vae_decode_device="cuda:0", vae_pseudo_device="cuda:0",
        warmup_height=H, warmup_width=W,
    )
    print(f"[tile] load_s={time.time() - t0:.1f}", flush=True)

    ref_image = Image.open(qe.resolve_ref(args.ref_ip or REF_IP)).convert("RGB")
    src_frames = qe.make_motion_frames(qe.resolve_ref(args.source_ip or SRC_IP))
    from xvideo.models.vae.vae import DiagonalGaussianDistribution as _DGD
    _DGD.sample = lambda self, generator=None: self.mean

    for cfg in configs:
        name = cfg["name"]
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        cw, ch = int(cfg.get("w", W)), int(cfg.get("h", H))
        cs = int(cfg.get("steps", STEPS))
        frames = [f.resize((cw, ch), Image.LANCZOS) for f in src_frames]
        settings = StreamingSettings(height=ch, width=cw, num_inference_steps=cs, seed=42,
                                     max_temporal_ids=8, profile_timings=True)
        for k in ("JOYOMNI_POST_TILE_HI", "JOYOMNI_POST_TILE_LO", "JOYOMNI_POST_TILE_BLOCKS",
                  "JOYOMNI_POST_CAS", "JOYOMNI_POST_CAS_K"):
            os.environ.pop(k, None)
        hi = float(cfg.get("tile_hi", 0))
        if hi > 0:
            os.environ["JOYOMNI_POST_TILE_HI"] = str(hi)
            os.environ["JOYOMNI_POST_TILE_LO"] = str(cfg.get("tile_lo", 0))
            os.environ["JOYOMNI_POST_TILE_BLOCKS"] = str(cfg.get("tile_blocks", 12))
        if float(cfg.get("cas_k", 0)) > 0:
            os.environ["JOYOMNI_POST_CAS"] = "1"
            os.environ["JOYOMNI_POST_CAS_K"] = str(float(cfg["cas_k"]))
        runtime.output_quality = int(cfg.get("quality", 60))
        seed_all()
        ts = time.time()
        try:
            session = runtime.create_v2v_session(prompt=PROMPT, settings=settings, ref_image=ref_image)
            seed_all()
            next_frame = 0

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

            saved = 0
            push(1)
            for ci in range(args.chunks):
                if ci > 0:
                    push(int(getattr(session, "ffactor_t", 8)))
                r = wait_result()
                if r is None:
                    print(f"[tile] {name} timeout at chunk {ci}", flush=True)
                    break
                for j, data in enumerate(r.jpegs or []):
                    try:
                        if isinstance(data, np.ndarray):
                            Image.fromarray(data).save(out_dir / f"c{ci:02d}_f{j}.png")
                        else:
                            Image.open(__import__("io").BytesIO(data)).save(out_dir / f"c{ci:02d}_f{j}.png")
                        saved += 1
                    except Exception as exc:
                        print(f"[tile] {name} skip c{ci:02d}_f{j}: {exc}", flush=True)
            session.close(timeout=30)
            print(f"[tile] {name} hi={hi} q={runtime.output_quality} "
                  f"saved={saved} elapsed={time.time() - ts:.1f}s", flush=True)
        except BaseException as exc:
            import traceback
            traceback.print_exc()
            print(f"[tile] {name} FAILED: {exc!r}", flush=True)
    print("[tile] DONE", flush=True)


if __name__ == "__main__":
    main()
