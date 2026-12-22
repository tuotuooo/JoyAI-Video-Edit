"""Single-load deterministic A/B: 3-step approximate KV store vs 2-step exact.

Also exports a post-process-disabled "raw_s2" directory for offline tuning of
path-2 (local contrast / frequency-adaptive enhancement) recipes.

Usage:
  python path_ab.py --out path_ab --chunks 5
  python path_ab.py --out path_ab --configs '<json list>'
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
W, H = 360, 192

DEFAULT_CONFIGS = [
    # export raw unsharpened frames first for offline path-2 tuning
    {"name": "raw_s2", "steps": 2, "approx": 0, "raw": True, "quality": 95},
    # current production baseline (q60 to align with all historical deterministic A/B)
    {"name": "s2_exact", "steps": 2, "approx": 0, "quality": 60},
    # path 1 candidate: same 3 DiT forwards as baseline, one extra denoise step
    {"name": "s3_approx", "steps": 3, "approx": 1, "quality": 60},
    # quality ceiling reference (4 DiT forwards, expected ~20 fps live)
    {"name": "s3_exact", "steps": 3, "approx": 0, "quality": 60},
]

POST_KEYS = (
    "JOYOMNI_POST_SCALE", "JOYOMNI_POST_USM", "JOYOMNI_POST_USM2",
    "JOYOMNI_POST_TILE_HI", "JOYOMNI_POST_TILE_LO", "JOYOMNI_POST_TILE_BLOCKS",
    "JOYOMNI_POST_CAS", "JOYOMNI_POST_CAS_K",
    "JOYOMNI_KVSTORE_APPROX", "JOYOMNI_KVSTORE_APPROX_1STEP", "JOYOMNI_FUSED_KV",
)


def seed_all() -> None:
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)


def apply_cfg(cfg: dict) -> None:
    for k in POST_KEYS:
        os.environ.pop(k, None)
    if cfg.get("raw"):
        os.environ["JOYOMNI_POST_SCALE"] = "1"
    else:
        os.environ["JOYOMNI_POST_SCALE"] = str(cfg.get("post_scale", 2))
        os.environ["JOYOMNI_POST_USM"] = str(cfg.get("post_usm", 70))
        os.environ["JOYOMNI_POST_USM2"] = str(cfg.get("post_usm2", 35))
        os.environ["JOYOMNI_POST_TILE_HI"] = str(cfg.get("tile_hi", 3.2))
        os.environ["JOYOMNI_POST_TILE_LO"] = str(cfg.get("tile_lo", 0))
        os.environ["JOYOMNI_POST_TILE_BLOCKS"] = str(cfg.get("tile_blocks", 12))
        if cfg.get("cas"):
            os.environ["JOYOMNI_POST_CAS"] = "1"
            os.environ["JOYOMNI_POST_CAS_K"] = str(cfg.get("cas_k", 6.0))
    os.environ["JOYOMNI_KVSTORE_APPROX"] = str(int(bool(cfg.get("approx", 0))))
    os.environ["JOYOMNI_FUSED_KV"] = str(int(bool(cfg.get("fused_kv", 1))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="path_ab")
    ap.add_argument("--configs", default="")
    ap.add_argument("--chunks", type=int, default=5)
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
    print(f"[path] load_s={time.time() - t0:.1f}", flush=True)

    ref_image = Image.open(qe.resolve_ref(REF_IP)).convert("RGB")
    src_frames = qe.make_motion_frames(qe.resolve_ref(SRC_IP))
    frames = [f.resize((W, H), Image.LANCZOS) for f in src_frames]
    from xvideo.models.vae.vae import DiagonalGaussianDistribution as _DGD
    _DGD.sample = lambda self, generator=None: self.mean

    for cfg in configs:
        name = cfg["name"]
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        apply_cfg(cfg)
        runtime.output_quality = int(cfg.get("quality", 60))
        steps = int(cfg.get("steps", 2))
        settings = StreamingSettings(height=H, width=W, num_inference_steps=steps, seed=42,
                                     max_temporal_ids=8, profile_timings=True)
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

            def wait_result(timeout: float = 300.0):
                deadline = time.time() + timeout
                while time.time() < deadline:
                    r = session.wait_async_result(timeout=2.0)
                    if r is not None:
                        return r
                return None

            saved = 0
            chunk_times = []
            push(1)
            for ci in range(args.chunks):
                if ci > 0:
                    push(int(getattr(session, "ffactor_t", 8)))
                tc = time.time()
                r = wait_result()
                if r is None:
                    print(f"[path] {name} timeout at chunk {ci}", flush=True)
                    break
                chunk_times.append(time.time() - tc)
                for j, data in enumerate(r.jpegs or []):
                    try:
                        if isinstance(data, np.ndarray):
                            Image.fromarray(data).save(out_dir / f"c{ci:02d}_f{j}.png")
                        else:
                            Image.open(__import__("io").BytesIO(data)).save(out_dir / f"c{ci:02d}_f{j}.png")
                        saved += 1
                    except Exception as exc:
                        print(f"[path] {name} skip c{ci:02d}_f{j}: {exc}", flush=True)
            session.close(timeout=30)
            prof = getattr(r, "profile", None) if r is not None else None
            prof_str = ""
            if isinstance(prof, dict):
                keys = [k for k in prof if any(s in k for s in ("dit", "vae", "jpeg", "post"))]
                parts = []
                for k in keys[:8]:
                    try:
                        parts.append(f"{k}={float(prof[k]):.4f}")
                    except (TypeError, ValueError):
                        continue
                prof_str = " ".join(parts)
            ct = np.mean(chunk_times[1:]) if len(chunk_times) > 1 else np.mean(chunk_times or [0])
            print(f"[path] {name} steps={steps} approx={cfg.get('approx',0)} raw={int(bool(cfg.get('raw')))} "
                  f"saved={saved} chunk_s={ct:.3f} elapsed={time.time() - ts:.1f}s {prof_str}",
                  flush=True)
        except BaseException as exc:
            import traceback
            traceback.print_exc()
            print(f"[path] {name} FAILED: {exc!r}", flush=True)
    print("[path] DONE", flush=True)


if __name__ == "__main__":
    main()
